/*!
 * Copyright (c) 2016 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Mixture-of-Experts GBDT extension for regime-switching models.
 */
#include "../mixture_gbdt.h"

#include <LightGBM/utils/log.h>
#include <LightGBM/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace LightGBM {

void MixtureGBDT::MStepGate() {
  // Soft cross-entropy against the full responsibility distribution r_ik.
  //
  // The gate produces raw logits z_ik. At routing time those are combined
  // with `expert_bias_` (load-balancing nudge) and `gate_temperature_`
  // (annealing) before softmax: routing_prob = softmax((z + b) / T).
  //
  // Design choices in the gradient below:
  //
  //  (a) Gradient is computed against `softmax(z / T)` *without* bias. We
  //      want the gate's own logits to fit r directly; if bias enters the
  //      training target, the gate would spend capacity each iter undoing
  //      the bias the load-balancer just added (DeepSeek "Auxiliary-Loss-Free
  //      Load Balancing" applies bias only to the routing decision, never
  //      to the gate's training target).
  //
  //  (b) Chain rule through the temperature: with logit `u = z / T` and
  //      `p = softmax(u)`, the cross-entropy loss against target r has
  //          dL/dz = (1/T)(p − r),    d²L/dz² = (1/T²) p(1 − p).
  //      Earlier code used `p − r` and `p(1 − p)` directly, mis-scaling the
  //      Newton step by T at non-unit temperatures.
  //
  //  (c) Friedman's K/(K-1) factor on the Hessian (matches standard
  //      LightGBM `MulticlassSoftmax::GetGradients` in
  //      multiclass_objective.hpp). Corrects for the (K-1) effective degrees
  //      of freedom in K softmax logits — without it, Newton leaf values are
  //      a factor (K-1)/K of standard (e.g. 2/3 at K=3, 9/10 at K=10).
  //
  //  (d) Grad/hess are recomputed inside the `gate_iters_per_round` loop.
  //      Each `gate_->TrainOneIter` adds K trees (one per class), so z and
  //      hence p change between iterations. Reusing the iter-1 grad/hess on
  //      iter 2+ would degrade Newton's method to constant-gradient
  //      subgradient descent. Default `gate_iters_per_round=1` made this a
  //      latent issue; the recompute is cheap so we always do it.
  //
  // Earlier versions of this code collapsed r_i to a one-hot via argmax
  // before computing CE, which discarded the soft routing signal: that fix
  // landed in PR #23 (Jordan-Jacobs soft EM) — kept here.
  const size_t nk = static_cast<size_t>(num_data_) * num_experts_;
  if (gate_grad_scratch_.size() != nk) {
    gate_grad_scratch_.resize(nk);
    gate_hess_scratch_.resize(nk);
  }
  score_t* gate_grad = gate_grad_scratch_.data();
  score_t* gate_hess = gate_hess_scratch_.data();
  // Live pointer into the gate's training scores (class-major; the gate's
  // null objective made GetPredictAt a verbatim copy). The buffer is fixed
  // for the fit, and TrainOneIter updates it in place — so the (d) per-iter
  // refresh below is automatic through the pointer.
  int64_t gate_raw_len;
  const double* gate_raw_no_bias = gate_->GetTrainingScore(&gate_raw_len);

  const double T = std::max(gate_temperature_, kMixtureEpsilon);
  const double inv_T = 1.0 / T;
  const double inv_T2 = inv_T * inv_T;
  // Friedman's K/(K-1) factor — see (c) above. Guarded for K=1 to avoid
  // division by zero, though K=1 makes MoE itself meaningless.
  const double friedman_factor = (num_experts_ > 1)
      ? static_cast<double>(num_experts_) / (num_experts_ - 1.0)
      : 1.0;

  // Keep CE during warmup. Afterward add half squared error of the
  // actual mixture, normalized by the previous round's training MSE.
  // Freeze this scale across inner steps. Expert score pointers are live
  // (post MStepExperts), whereas yhat_ is the pre-update snapshot.
  const auto* labels = train_data_->metadata().label();
  const auto* weights = train_data_->metadata().weights();
  const bool predictive = config_->mixture_gate_mse_weight > 0 &&
                          iter_ >= config_->mixture_warmup_iters;
  double scale = 0;
  if (predictive) {
    double sse = 0, mass = 0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double w = weights ? weights[i] : 1.0;
      const double error = yhat_[i] - labels[i];
      sse += w * error * error;
      mass += w;
    }
    if (sse > 0) scale = config_->mixture_gate_mse_weight * mass / sse;
  }

  for (int g = 0; g < config_->mixture_gate_iters_per_round; ++g) {
    if (predictive) {
      // Unlike CE this term includes the latest balancing bias.
      RouteBatch(gate_raw_no_bias, num_data_, gate_proba_.data(), nullptr);
    }
    // (d) holds via the live pointer: the previous TrainOneIter mutated the
    // score buffer gate_raw_no_bias points into.
    const bool reuse_forward_prob = (g == 0 && !use_markov_);
    #pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
      double scores_buf[64];
      double p_buf[64];
      std::vector<double> heap_buf;
      double* scores = scores_buf;
      double* p_scratch = p_buf;
      if (num_experts_ > 64) {
        heap_buf.resize(2 * static_cast<size_t>(num_experts_));
        scores = heap_buf.data();
        p_scratch = heap_buf.data() + num_experts_;
      }
      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double* p;
        if (reuse_forward_prob) {
          // Forward() already computed softmax(z/T), and neither expert
          // training nor the E-step mutates gate logits. Markov mode cannot
          // reuse it because that buffer was subsequently time-smoothed.
          p = gate_proba_no_bias_.data()
              + static_cast<size_t>(i) * num_experts_;
        } else {
          for (int k = 0; k < num_experts_; ++k) {
            scores[k] = gate_raw_no_bias[k * num_data_ + i] * inv_T;
          }
          Softmax(scores, num_experts_, p_scratch);
          p = p_scratch;
        }

        const double* q = gate_proba_.data() + static_cast<size_t>(i) * num_experts_;
        double mean = 0;
        if (predictive) {
          for (int k = 0; k < num_experts_; ++k) mean += q[k] * expert_score_ptrs_[k][i];
        }
        for (int k = 0; k < num_experts_; ++k) {
          const size_t idx = static_cast<size_t>(i)
                             + static_cast<size_t>(k) * num_data_;
          const double r = responsibilities_[
              static_cast<size_t>(i) * num_experts_ + k];
          double grad = (p[k] - r) * inv_T;
          double hess = friedman_factor * p[k] * (1.0 - p[k]) * inv_T2;
          if (predictive) {
            // d mean / d logit_k. Use positive Gauss-Newton curvature
            // because the exact Hessian of squared error can be negative.
            const double jac = q[k] * (expert_score_ptrs_[k][i] - mean) * inv_T;
            grad += scale * (mean - labels[i]) * jac;
            hess += friedman_factor * scale * jac * jac;
          }
          const double weight = weights ? weights[i] : 1.0;
          gate_grad[idx] = static_cast<score_t>(weight * grad);
          gate_hess[idx] = static_cast<score_t>(weight * std::max(hess, kMixtureEpsilon));
        }
      }
    }

    gate_->TrainOneIter(gate_grad, gate_hess);
  }

}

}  // namespace LightGBM
