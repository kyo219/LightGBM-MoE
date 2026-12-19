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
#include <unordered_map>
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

  // Dirichlet-shrinkage regularizer (kept under the legacy
  // `mixture_gate_entropy_lambda` parameter name for back-compat — see the
  // audit note in the header for why the gradient `λ(p − 1/K)` corresponds
  // to a Dirichlet shrinkage toward uniform, not the entropy gradient
  // d(−H)/dz which would vanish near simplex corners and so be a weak
  // anti-collapse signal). Same /T chain rule as the base gradient.
  const double dirichlet_lambda = config_->mixture_gate_entropy_lambda;
  const double uniform_prob = 1.0 / num_experts_;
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
          const double base_grad = (p[k] - r) * inv_T;
          const double reg_grad =
              dirichlet_lambda * (p[k] - uniform_prob) * inv_T;
          double grad = base_grad + reg_grad;
          double hess = (friedman_factor * p[k] * (1.0 - p[k]) + dirichlet_lambda) * inv_T2;
          if (predictive) {
            // d mean / d logit_k. Use positive Gauss-Newton curvature
            // because the exact Hessian of squared error can be negative.
            const double jac = q[k] * (expert_score_ptrs_[k][i] - mean) * inv_T;
            grad += scale * (mean - labels[i]) * jac;
            hess += friedman_factor * scale * jac * jac;
          }
          const double weight = config_->mixture_gate_mse_weight > 0 && weights ? weights[i] : 1.0;
          gate_grad[idx] = static_cast<score_t>(weight * grad);
          gate_hess[idx] = static_cast<score_t>(weight * std::max(hess, kMixtureEpsilon));
        }
      }
    }

    gate_->TrainOneIter(gate_grad, gate_hess);
  }

  // Log Dirichlet-shrinkage effect (occasionally). Reads gate_proba_ which
  // includes bias — that's intentional, this metric describes the actual
  // routing distribution's entropy, not the bias-free gate output.
  if (dirichlet_lambda > 0.0 && iter_ % 10 == 0) {
    double total_entropy = 0.0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      double sample_entropy = 0.0;
      for (int k = 0; k < num_experts_; ++k) {
        double p = gate_proba_[i * num_experts_ + k];
        if (p > kMixtureEpsilon) {
          sample_entropy -= p * std::log(p);
        }
      }
      total_entropy += sample_entropy;
    }
    double avg_entropy = total_entropy / num_data_;
    double max_entropy = std::log(static_cast<double>(num_experts_));
    double normalized_entropy = avg_entropy / max_entropy;
    Log::Debug("MixtureGBDT: Gate Dirichlet-shrinkage active (lambda=%.3f), "
               "avg normalized routing entropy=%.3f",
               dirichlet_lambda, normalized_entropy);
  }
}

void MixtureGBDT::MStepGateLeafReuse() {
  // Derive gate probabilities from expert tree leaf statistics.
  // Uses bin data directly — no raw features or extra memory needed.
  //
  // Algorithm:
  // 1. Traverse expert 0's latest tree using bin values from Dataset
  //    to get each sample's leaf index
  // 2. For each leaf, aggregate responsibility distribution across experts
  // 3. Fit the gate to these soft targets on every round.

  const Tree* routing_tree = experts_[0]->GetLatestTree();
  if (routing_tree == nullptr || routing_tree->num_leaves() <= 1) {
    MStepGate();
    return;
  }

  const int num_leaves = routing_tree->num_leaves();
  const int num_internal = num_leaves - 1;  // number of split nodes
  const int num_features = train_data_->num_features();

  // Build a flat lookup table BinIterator* indexed by inner_feat. Replaces a
  // per-thread std::unordered_map lookup that previously fired on every node
  // traversal — at 300 trials × 5 CV × 100 rounds × 2000 samples × tree depth
  // the hash lookup dominated runtime (issue #16 follow-up).
  //
  // BinIterator::RawGet is a stateless read of bin_data_, so a single iterator
  // per feature is shared safely across OMP threads. Iterators are also held
  // as a class member (leaf_reuse_iters_) so they are allocated once per
  // tree-shape change instead of per call.
  if (static_cast<int>(leaf_reuse_iters_.size()) != num_features) {
    for (BinIterator* p : leaf_reuse_iters_) {
      delete p;
    }
    leaf_reuse_iters_.assign(num_features, nullptr);
    leaf_reuse_iter_features_.clear();
  }

  // Track which features have iterators allocated, so only those are torn down
  // when the tree shape changes. We rebuild on each call — cheap because the
  // set of split features is small (≤ num_internal).
  for (int inner_feat : leaf_reuse_iter_features_) {
    delete leaf_reuse_iters_[inner_feat];
    leaf_reuse_iters_[inner_feat] = nullptr;
  }
  leaf_reuse_iter_features_.clear();
  for (int node = 0; node < num_internal; ++node) {
    const int inner_feat = routing_tree->split_feature_inner(node);
    if (leaf_reuse_iters_[inner_feat] == nullptr) {
      leaf_reuse_iters_[inner_feat] = train_data_->FeatureIterator(inner_feat);
      leaf_reuse_iter_features_.push_back(inner_feat);
    }
  }

  // Step 1: Get leaf index for each sample via bin-based tree traversal.
  // Pre-cache split metadata in flat arrays so the inner loop touches only
  // raw int reads (no virtual calls per node, no unordered_map lookups).
  std::vector<BinIterator*> node_iter(num_internal);
  std::vector<uint32_t> node_threshold(num_internal);
  std::vector<int> node_left(num_internal);
  std::vector<int> node_right(num_internal);
  for (int node = 0; node < num_internal; ++node) {
    node_iter[node] = leaf_reuse_iters_[routing_tree->split_feature_inner(node)];
    node_threshold[node] = routing_tree->threshold_in_bin(node);
    node_left[node] = routing_tree->left_child(node);
    node_right[node] = routing_tree->right_child(node);
  }

  if (static_cast<data_size_t>(sample_leaf_buf_.size()) != num_data_) {
    sample_leaf_buf_.resize(num_data_);
  }
  int* sample_leaf = sample_leaf_buf_.data();

  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data_; ++i) {
    int node = 0;
    while (node >= 0) {
      const uint32_t bin_val = node_iter[node]->RawGet(i);
      node = (bin_val <= node_threshold[node])
                 ? node_left[node]
                 : node_right[node];
    }
    sample_leaf[i] = ~node;  // leaf index
  }

  // Step 2: Aggregate responsibility distribution per leaf using a flat
  // [num_leaves * num_experts_] buffer (member-owned to avoid per-call allocs).
  const size_t leaf_buf_sz = static_cast<size_t>(num_leaves) * num_experts_;
  if (leaf_expert_sum_buf_.size() < leaf_buf_sz) {
    leaf_expert_sum_buf_.resize(leaf_buf_sz);
  }
  if (static_cast<int>(leaf_count_buf_.size()) < num_leaves) {
    leaf_count_buf_.resize(num_leaves);
  }
  std::fill(leaf_expert_sum_buf_.begin(),
            leaf_expert_sum_buf_.begin() + leaf_buf_sz, 0.0);
  std::fill(leaf_count_buf_.begin(),
            leaf_count_buf_.begin() + num_leaves, 0);

  for (data_size_t i = 0; i < num_data_; ++i) {
    const int leaf = sample_leaf[i];
    if (leaf >= 0 && leaf < num_leaves) {
      ++leaf_count_buf_[leaf];
      const size_t leaf_off = static_cast<size_t>(leaf) * num_experts_;
      const size_t resp_off = static_cast<size_t>(i) * num_experts_;
      for (int k = 0; k < num_experts_; ++k) {
        leaf_expert_sum_buf_[leaf_off + k] += responsibilities_[resp_off + k];
      }
    }
  }

  // Normalize to per-leaf routing probabilities (in-place into the same buf).
  const double uniform = 1.0 / num_experts_;
  for (int l = 0; l < num_leaves; ++l) {
    const size_t off = static_cast<size_t>(l) * num_experts_;
    double sum = 0.0;
    if (leaf_count_buf_[l] > 0) {
      for (int k = 0; k < num_experts_; ++k) sum += leaf_expert_sum_buf_[off + k];
    }
    if (sum > 0.0) {
      const double inv = 1.0 / sum;
      for (int k = 0; k < num_experts_; ++k) {
        leaf_expert_sum_buf_[off + k] *= inv;
      }
    } else {
      for (int k = 0; k < num_experts_; ++k) {
        leaf_expert_sum_buf_[off + k] = uniform;
      }
    }
  }

  // Train directly from the per-leaf target distributions.
  const size_t nk_lr = static_cast<size_t>(num_data_) * num_experts_;
  if (gate_grad_scratch_.size() != nk_lr) {
    gate_grad_scratch_.resize(nk_lr);
    gate_hess_scratch_.resize(nk_lr);
  }
  score_t* gate_grad_lr = gate_grad_scratch_.data();
  score_t* gate_hess_lr = gate_hess_scratch_.data();
  // Live pointer into the gate's training scores — see MStepGate.
  int64_t gate_raw_lr_len;
  const double* gate_raw_lr = gate_->GetTrainingScore(&gate_raw_lr_len);

  // Gate audit fixes mirroring MStepGate (gbdt path):
  //  (a) train against bias-free softmax — bias is for routing, not for the
  //      gate's training target (DeepSeek loss-free LB);
  //  (b) chain-rule scale gradient by 1/T and Hessian by 1/T²;
  //  (c) Friedman K/(K-1) factor on Hessian (matches standard multiclass);
  //  (d) refresh grad/hess inside the iter loop — see MStepGate for details.
  const double dirichlet_lambda_lr = config_->mixture_gate_entropy_lambda;
  const double uniform_prob_lr = 1.0 / num_experts_;
  const double T_lr = std::max(gate_temperature_, kMixtureEpsilon);
  const double inv_T_lr = 1.0 / T_lr;
  const double inv_T2_lr = inv_T_lr * inv_T_lr;
  const double friedman_factor_lr = (num_experts_ > 1)
      ? static_cast<double>(num_experts_) / (num_experts_ - 1.0)
      : 1.0;

  for (int g = 0; g < config_->mixture_gate_iters_per_round; ++g) {
    // Raw-logit refresh between gate iters is automatic via the live pointer.
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      // Bias-free softmax q_k = softmax(z_k / T) for the gradient target.
      // Stack buffers for K ≤ 64 (same pattern as MStepGate) — this loop
      // runs every iteration in leaf_reuse mode and was allocating three
      // heap vectors per sample.
      double scores_buf[64];
      double q_buf[64];
      std::vector<double> heap_buf;
      double* scores;
      double* q;
      if (num_experts_ <= 64) {
        scores = scores_buf;
        q = q_buf;
      } else {
        heap_buf.resize(2 * num_experts_);
        scores = heap_buf.data();
        q = heap_buf.data() + num_experts_;
      }
      for (int k = 0; k < num_experts_; ++k) {
        scores[k] = gate_raw_lr[k * num_data_ + i] * inv_T_lr;
      }
      Softmax(scores, num_experts_, q);

      // Resolve target distribution from the leaf assignment. Out-of-range
      // leaves (shouldn't happen) fall back to a uniform target, handled
      // inline below via a null target pointer.
      const int leaf = sample_leaf[i];
      const double* target = (leaf >= 0 && leaf < num_leaves)
          ? leaf_expert_sum_buf_.data() + static_cast<size_t>(leaf) * num_experts_
          : nullptr;

      for (int k = 0; k < num_experts_; ++k) {
        const size_t idx = i + static_cast<size_t>(k) * num_data_;
        const double target_k = (target != nullptr) ? target[k] : uniform_prob_lr;
        const double base_grad = (q[k] - target_k) * inv_T_lr;
        const double reg_grad =
            dirichlet_lambda_lr * (q[k] - uniform_prob_lr) * inv_T_lr;
        gate_grad_lr[idx] = static_cast<score_t>(base_grad + reg_grad);
        gate_hess_lr[idx] = static_cast<score_t>(
            std::max((friedman_factor_lr * q[k] * (1.0 - q[k])
                          + dirichlet_lambda_lr) * inv_T2_lr,
                     kMixtureEpsilon));
      }
    }

    gate_->TrainOneIter(gate_grad_lr, gate_hess_lr);
  }
}

}  // namespace LightGBM
