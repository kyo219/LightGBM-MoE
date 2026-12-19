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

void MixtureGBDT::PrepareExpertRows() {
  if (!config_->mixture_hard_m_step) return;
  const auto* weights = train_data_->metadata().weights();
  max_responsibility_.resize(num_data_);
  expert_sample_indices_.resize(num_experts_);
  for (auto& rows : expert_sample_indices_) rows.clear();
  for (data_size_t i = 0; i < num_data_; ++i) {
    const double* row = responsibilities_.data() + static_cast<size_t>(i) * num_experts_;
    max_responsibility_[i] = *std::max_element(row, row + num_experts_);
    if (weights && weights[i] <= 0) continue;
    for (int k = 0; k < num_experts_; ++k) {
      if (row[k] == max_responsibility_[i]) expert_sample_indices_[k].push_back(i);
    }
  }
  // Reduce the contribution of non-winners continuously as support grows.
  // The same weights are used when replaying existing trees during refit.
  nonwinner_weight_.resize(num_experts_);
  for (int k = 0; k < num_experts_; ++k) {
    const double need = std::max(16.0, 2.0 * expert_configs_[k]->min_data_in_leaf);
    nonwinner_weight_[k] = std::max(0.0, 1.0 - expert_sample_indices_[k].size() / need);
  }
}

void MixtureGBDT::MStepExperts() {
  const label_t* labels = train_data_->metadata().label();
  const bool hard_m_step = config_->mixture_hard_m_step;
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

      // The assigned rows retain their original posterior weights.
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double r_ik = ExpertWeight(i, k);
        grads[i] = static_cast<score_t>(r_ik * grads[i]);
        const double hess_val = r_ik * static_cast<double>(hesss[i]);
        hesss[i] = static_cast<score_t>(std::max(hess_val, kMixtureEpsilon));
      }
    } else {
      // L2 fallback path: same soft-gradient policy as above.
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double diff = expert_k_pred[i] - labels[i];
        const double r_ik = ExpertWeight(i, k);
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
    if (hard_m_step && nonwinner_weight_[k] == 0.0) {
      const auto& rows = expert_sample_indices_[k];
      experts_[k]->SetBaggingData(rows.data(), static_cast<data_size_t>(rows.size()));
    } else {
      experts_[k]->SetBaggingData(all_data_indices_.data(), num_data_);
    }
    experts_[k]->TrainOneIter(grads, hesss);
  }
}

}  // namespace LightGBM
