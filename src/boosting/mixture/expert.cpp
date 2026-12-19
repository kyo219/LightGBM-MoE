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
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace LightGBM {

void MixtureGBDT::MStepExperts() {
  const label_t* labels = train_data_->metadata().label();

  // Each expert should optimize its OWN prediction toward the label
  // Gradient for expert k: r_ik * d_L(y_i, f_k(x_i)) / d_f_k(x_i)
  // This ensures experts specialize on different parts of the data

  // Expert Dropout: randomly skip some experts to prevent collapse
  // Supports curriculum scheduling: low dropout early, higher late
  double dropout_rate = config_->mixture_expert_dropout_rate;
  if (config_->mixture_dropout_schedule != "constant" && config_->num_iterations > 0) {
    const int moe_iter = iter_;
    const int total_moe = config_->num_iterations;
    const double progress = std::min(1.0, std::max(0.0,
        static_cast<double>(moe_iter) / std::max(1, total_moe)));
    const double lo = config_->mixture_dropout_rate_min;
    const double hi = config_->mixture_dropout_rate_max;
    if (config_->mixture_dropout_schedule == "linear") {
      dropout_rate = lo + (hi - lo) * progress;
    } else if (config_->mixture_dropout_schedule == "cosine") {
      dropout_rate = lo + (hi - lo) * 0.5 * (1.0 - std::cos(progress * M_PI));
    }
  }

  std::vector<bool> expert_active(num_experts_, true);
  int num_active = num_experts_;

  if (dropout_rate > 0.0) {
    // Determine which experts to drop
    for (int k = 0; k < num_experts_; ++k) {
      if (dropout_dist_(dropout_rng_) < dropout_rate) {
        expert_active[k] = false;
        --num_active;
      }
    }

    // Ensure at least one expert is active
    // If all would be dropped, randomly select one to keep
    if (num_active == 0) {
      std::uniform_int_distribution<int> expert_dist(0, num_experts_ - 1);
      int keep_expert = expert_dist(dropout_rng_);
      expert_active[keep_expert] = true;
      num_active = 1;
    }

    // Log dropout info occasionally
    if (iter_ % 10 == 0) {
      std::string active_str = "";
      for (int k = 0; k < num_experts_; ++k) {
        active_str += (expert_active[k] ? "1" : "0");
        if (k < num_experts_ - 1) active_str += ",";
      }
      Log::Debug("MixtureGBDT: Expert dropout active (rate=%.2f), "
                 "active experts=[%s] (%d/%d)",
                 dropout_rate, active_str.c_str(), num_active, num_experts_);
    }
  }

  // Precompute argmax assignment for hard M-step
  const bool hard_m_step = config_->mixture_hard_m_step;
  const double diversity_lambda = config_->mixture_diversity_lambda;
  // Member scratch: only the hard M-step reads it, and that branch fully
  // overwrites every element, so no per-iteration zero-fill is needed.
  std::vector<int>& best_expert = best_expert_scratch_;
  if (hard_m_step &&
      static_cast<data_size_t>(best_expert.size()) != num_data_) {
    best_expert.resize(num_data_);
  }

  // Per-expert sample index lists for sparse activation. Stored as a member
  // (expert_sample_indices_) so the buffer outlives the MStepExperts call —
  // the pointer passed to SetBaggingData is held by data_partition_ and may
  // be re-read on the next BeforeTrain() if no fresh SetBaggingData is made.
  if (static_cast<int>(expert_sample_indices_.size()) != num_experts_) {
    expert_sample_indices_.assign(num_experts_, std::vector<data_size_t>());
  }
  for (int k = 0; k < num_experts_; ++k) {
    expert_sample_indices_[k].clear();
  }

  if (hard_m_step) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      double max_r = -1.0;
      for (int k = 0; k < num_experts_; ++k) {
        double r_ik = responsibilities_[i * num_experts_ + k];
        if (r_ik > max_r) {
          max_r = r_ik;
          best_expert[i] = k;
        }
      }
    }

    // Build per-expert sample index lists for sparse histogram construction
    for (int k = 0; k < num_experts_; ++k) {
      expert_sample_indices_[k].reserve(num_data_ / num_experts_);
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      expert_sample_indices_[best_expert[i]].push_back(i);
    }
  }

  // Gradients are computed lazily, immediately before each expert's
  // TrainOneIter call, into the member scratch buffers gradients_ /
  // hessians_ (N each).
  // Everything the gradients depend on — expert_pred_, expert_pred_sm_,
  // responsibilities_, labels — is frozen while experts train, so lazy
  // per-expert computation matches the former precompute-all-experts
  // "Phase 1" exactly, without reallocating K×N×2 gradient buffers every
  // boosting iteration. The former defensive copy of the expert's
  // predictions is also gone: GetGradients takes its input as const.
  if (static_cast<data_size_t>(gradients_.size()) < num_data_) {
    gradients_.resize(num_data_);
    hessians_.resize(num_data_);
  }
  score_t* grads = gradients_.data();
  score_t* hesss = hessians_.data();

  auto compute_expert_gradients = [&](int k) {
    if (!expert_active[k]) {
      // Dropped experts get zero gradients (trivial no-split tree)
      std::fill_n(grads, num_data_, static_cast<score_t>(0.0));
      std::fill_n(hesss, num_data_, static_cast<score_t>(kMixtureEpsilon));
      return;
    }

    // Expert k has not trained yet when its gradients are computed (experts
    // train sequentially, gradients built immediately before TrainOneIter),
    // so the live pointer equals the Forward()-time snapshot for f_k. The
    // diversity term below reads OTHER experts' f_j from expert_pred_sm_,
    // which is the frozen snapshot — required, since experts 0..k-1 have
    // already trained by now.
    const double* expert_k_pred = expert_score_ptrs_[k];

    if (objective_function_ != nullptr) {
      objective_function_->GetGradients(expert_k_pred, grads, hesss);

      // Gradient weighting is always soft (r_ik). The hard_m_step flag now
      // only restricts which samples each expert sees via SetBaggingData
      // (sparse subset of argmax winners) — see the bagging branch below.
      // Earlier behavior zeroed gradients for non-winners outright, which
      // produced expert collapse whenever bagging fell back to the full
      // dataset (assigned < min_safe): losers got no gradient signal at all
      // for those samples, so the gate could not learn to route to them.
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double r_ik = responsibilities_[i * num_experts_ + k];
        grads[i] = static_cast<score_t>(r_ik * grads[i]);
        const double hess_val = r_ik * static_cast<double>(hesss[i]);
        hesss[i] = static_cast<score_t>(std::max(hess_val, kMixtureEpsilon));

        if (diversity_lambda > 0.0) {
          // Diversity regularizer — encourages f_k to differ from f_j on
          // samples j owns (high r_ij). Earlier code added
          //     +λ Σ_{j≠k} r_ij (f_k − f_j)
          // to the gradient — that is the gradient of *aligning* f_k with
          // the other experts, not diversifying them. Verified empirically:
          // at λ=0.05 with K=3 the old sign drove pairwise expert distance
          // down to 22% of the λ=0 baseline.
          //
          // Sign-flipping alone is unstable (the natural diversity reward
          // R_k = -½ λ Σ r_ij (f_k − f_j)² is unbounded below; predictions
          // run off to ±∞ at any non-trivial λ — λ=0.001 was empirically
          // shown to inflate peak |pred| 25× in 30 iters). Huber-style
          // saturation: clip (f_k − f_j) to ±δ before summing so the per-
          // pair contribution is bounded by ±λ·δ·r_ij. Inside the clip
          // region the reward is quadratic; outside it is linear. Hessian
          // damping +λ·Σ r_ij keeps the leaf-value Newton step
          // well-conditioned (the un-saturated true Hessian of a diversity
          // reward is negative, which destabilizes Newton).
          constexpr double kDiversityClip = 1.0;
          double div_grad = 0.0;
          double div_hess = 0.0;
          for (int j = 0; j < num_experts_; ++j) {
            if (j == k) continue;
            const double r_ij = responsibilities_[i * num_experts_ + j];
            const double f_k = expert_k_pred[i];
            const double f_j = expert_pred_sm_[i * num_experts_ + j];
            const double diff = f_k - f_j;
            const double clipped = std::max(-kDiversityClip,
                                            std::min(kDiversityClip, diff));
            div_grad += r_ij * clipped;
            div_hess += r_ij;
          }
          const double inv_pairs = 1.0 / (num_experts_ - 1);
          grads[i] -= static_cast<score_t>(diversity_lambda * div_grad * inv_pairs);
          hesss[i] += static_cast<score_t>(diversity_lambda * div_hess * inv_pairs);
        }
      }
    } else {
      // L2 fallback path: same soft-gradient policy as above.
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double diff = expert_k_pred[i] - labels[i];
        double r_ik = responsibilities_[i * num_experts_ + k];
        grads[i] = static_cast<score_t>(r_ik * 2.0 * diff);
        hesss[i] = static_cast<score_t>(
            std::max(r_ik * 2.0, kMixtureEpsilon));

        if (diversity_lambda > 0.0) {
          // Same Huber-saturated diversity regularizer as the
          // objective_function_ branch above. See that branch for the
          // sign / clip / Hessian damping rationale.
          constexpr double kDiversityClip = 1.0;
          double div_grad = 0.0;
          double div_hess = 0.0;
          for (int j = 0; j < num_experts_; ++j) {
            if (j == k) continue;
            const double r_ij = responsibilities_[i * num_experts_ + j];
            const double f_k = expert_k_pred[i];
            const double f_j = expert_pred_sm_[i * num_experts_ + j];
            const double dd = f_k - f_j;
            const double clipped = std::max(-kDiversityClip,
                                            std::min(kDiversityClip, dd));
            div_grad += r_ij * clipped;
            div_hess += r_ij;
          }
          const double inv_pairs = 1.0 / (num_experts_ - 1);
          grads[i] -= static_cast<score_t>(diversity_lambda * div_grad * inv_pairs);
          hesss[i] += static_cast<score_t>(diversity_lambda * div_hess * inv_pairs);
        }
      }
    }
  };

  // Lazily build the [0..num_data_-1] identity index buffer used as the
  // "no sparse restriction" fallback for SetBaggingData. Holding it on the
  // class keeps the pointer stable across iterations (data_partition_ caches
  // the pointer until SetBaggingData is called again).
  if (static_cast<data_size_t>(all_data_indices_.size()) != num_data_) {
    all_data_indices_.resize(num_data_);
    std::iota(all_data_indices_.begin(), all_data_indices_.end(),
              static_cast<data_size_t>(0));
  }

  // Train experts sequentially, computing each expert's gradients into the
  // shared scratch buffers just before its TrainOneIter call.
  //
  // Earlier versions trained experts concurrently via std::thread (#9), but
  // running OpenMP parallel regions from multiple non-OMP host threads
  // simultaneously crashes inside libgomp on certain Optuna parameter
  // combinations (see issue #16 — segfault in LeafSplits::Init's OMP fn,
  // plus the spurious "num_threads changed during training" warnings caused
  // by mutating LGBM_DEFAULT_NUM_THREADS, a process global, from the host
  // thread). Each expert's tree learner uses its own OpenMP team internally,
  // so sequential training keeps the inner parallelism while avoiding the
  // unsafe nested host-thread + OMP interaction.
  for (int k = 0; k < num_experts_; ++k) {
    compute_expert_gradients(k);

    // Always call SetBaggingData with a member-owned buffer. data_partition_
    // stores the raw pointer and re-reads it on every BeforeTrain(). Passing
    // a stack pointer (the original #10 implementation) left a dangling
    // reference once MStepExperts returned, leading to the segfault in #16.
    //
    // Sparse activation: restrict to assigned samples only when there's
    // enough data — SerialTreeLearner can otherwise pick a "best" split with
    // one side empty, tripping CHECK_GT(*_count, 0) at
    // serial_tree_learner.cpp:859/869. Falling back to the full dataset
    // (with zero gradients on non-assigned rows) is the pre-#10 behavior
    // and is safe for tiny experts.
    const int min_data = expert_configs_[k]->min_data_in_leaf;
    const int min_safe = std::max(2 * min_data, 16);
    const data_size_t assigned =
        static_cast<data_size_t>(expert_sample_indices_[k].size());
    if (hard_m_step && assigned >= static_cast<data_size_t>(min_safe)) {
      experts_[k]->SetBaggingData(expert_sample_indices_[k].data(), assigned);
    } else {
      experts_[k]->SetBaggingData(all_data_indices_.data(), num_data_);
    }
    experts_[k]->TrainOneIter(grads, hesss);
  }
}

}  // namespace LightGBM
