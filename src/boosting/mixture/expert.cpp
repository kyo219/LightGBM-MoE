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

  // Precompute argmax assignment for hard M-step
  const bool hard_m_step = config_->mixture_hard_m_step;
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
