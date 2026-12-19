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
  // The gate learns the full posteriors, including on rare regimes.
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
  // Earlier versions of this code collapsed r_i to a one-hot via argmax
  // before computing CE, which discarded the soft routing signal: that fix
  // landed in PR #23 (Jordan-Jacobs soft EM) — kept here.
  // For K=2, the second gradient is the negative of the first with
  // identical curvature. Retain the original Newton scale for z.
  const int outputs = GateOutputs();
  const size_t nk = static_cast<size_t>(num_data_) * outputs;
  if (gate_grad_scratch_.size() != nk) {
    gate_grad_scratch_.resize(nk);
    gate_hess_scratch_.resize(nk);
  }
  score_t* gate_grad = gate_grad_scratch_.data();
  score_t* gate_hess = gate_hess_scratch_.data();
  int64_t gate_raw_len;
  const double* gate_raw = gate_->GetTrainingScore(&gate_raw_len);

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
  // Expert score pointers are live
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

  const bool reuse_forward_prob = !use_markov_;
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
    std::vector<double> scratch(use_markov_ ? num_experts_ : 0);
    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double* p;
      if (reuse_forward_prob) {
        // Forward() already computed softmax(z/T), and neither expert
        // training nor the E-step mutates gate logits. Markov mode cannot
        // reuse it because that buffer was subsequently time-smoothed.
        p = gate_proba_.data()
            + static_cast<size_t>(i) * num_experts_;
      } else {
        ComputeGateProbForInference(gate_raw + i, scratch.data(), num_data_);
        p = scratch.data();
      }

      const double* q = gate_proba_.data() + static_cast<size_t>(i) * num_experts_;
      double mean = 0;
      if (predictive) {
        for (int k = 0; k < num_experts_; ++k) mean += q[k] * expert_score_ptrs_[k][i];
      }
      for (int k = 0; k < outputs; ++k) {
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

  // The first E-step uses this gate as its prior. In binary squared-error
  // regression, give the fixed warmup targets a larger step before the
  // posteriors start moving. An explicit gate rate always takes precedence.
  double rate = gate_config_->learning_rate;
  if (binary_gate_ && config_->objective == "regression" &&
      config_->mixture_gate_learning_rate == 0.0 &&
      iter_ < config_->mixture_warmup_iters && rate < 1.0) {
    rate = std::sqrt(rate);
  }
  gate_->SetGateLearningRate(rate);
  gate_->TrainOneIter(gate_grad, gate_hess);
}

}  // namespace LightGBM
