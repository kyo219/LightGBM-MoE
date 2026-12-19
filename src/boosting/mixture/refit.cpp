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
#include <string>
#include <utility>
#include <vector>

namespace LightGBM {

void MixtureGBDT::RefitExpertsAndGate() {
  if (num_data_ <= 0) return;
  const double l2_reg = 1e-3;
  const double decay = 0.0;
  using GradHessCb = std::function<void(score_t*, score_t*)>;

  auto make_expert_callback = [this](int k) -> GradHessCb {
    if (objective_function_ == nullptr) {
      // L2 fallback: gradients computed inline from labels.
      auto labels = train_data_->metadata().label();
      return [this, k, labels](score_t* g, score_t* h) {
        // Live pointer read — experts have a null objective, so the old
        // GetPredictAt(0, ...) was a verbatim copy of this buffer. The
        // callback fires once per tree-iteration of the refit replay, so
        // the O(N) alloc + copy here multiplied into O(T) churn per fire.
        int64_t out_len;
        const double* f_or_backbone = experts_[k]->GetTrainingScore(&out_len);
        for (data_size_t i = 0; i < num_data_; ++i) {
          const double r_ik = responsibilities_[i * num_experts_ + k];
          const double diff = f_or_backbone[i] - static_cast<double>(labels[i]);
          g[i] = static_cast<score_t>(r_ik * 2.0 * diff);
          h[i] = static_cast<score_t>(std::max(r_ik * 2.0, kMixtureEpsilon));
        }
      };
    }
    return [this, k](score_t* g, score_t* h) {
      // Live pointer read (see the L2-fallback callback above). The
      // objective writes unweighted (g, h) directly into the output
      // buffers, then the r_ik weighting is applied in place — the two
      // O(N) intermediate vectors the old code allocated per invocation
      // carried no extra information.
      int64_t out_len;
      const double* f_or_backbone = experts_[k]->GetTrainingScore(&out_len);
      objective_function_->GetGradients(f_or_backbone, g, h);
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double r_ik = responsibilities_[i * num_experts_ + k];
        g[i] = static_cast<score_t>(r_ik * static_cast<double>(g[i]));
        const double hv = r_ik * static_cast<double>(h[i]);
        h[i] = static_cast<score_t>(std::max(hv, kMixtureEpsilon));
      }
    };
  };

  auto make_gate_callback = [this]() -> GradHessCb {
    // Same body shape as MStepGate (mixture_gbdt.cpp:~2720). Bias-free
    // softmax target: the gate's trees fit logits z directly; the
    // load-balancing bias is a routing-only nudge applied at inference.
    const auto* weights = train_data_->metadata().weights();
    const double T_local = std::max(gate_temperature_, kMixtureEpsilon);
    const double inv_T = 1.0 / T_local;
    const double inv_T2 = inv_T * inv_T;
    const double friedman_factor = (num_experts_ > 1)
        ? static_cast<double>(num_experts_) / (num_experts_ - 1.0)
        : 1.0;
    return [this, weights, inv_T, inv_T2, friedman_factor]
           (score_t* g, score_t* h) {
      // Layout: gate_raw[k * num_data_ + i] (class-major). Live pointer —
      // the gate's null objective made the old GetPredictAt(0, ...) a
      // verbatim N*K copy per callback invocation.
      int64_t out_len;
      const double* gate_raw = gate_->GetTrainingScore(&out_len);

      #pragma omp parallel num_threads(OMP_NUM_THREADS())
      {
        double scores_buf[64];
        double p_buf[64];
        std::vector<double> heap_buf;
        double* scores = scores_buf;
        double* p = p_buf;
        if (num_experts_ > 64) {
          heap_buf.resize(2 * static_cast<size_t>(num_experts_));
          scores = heap_buf.data();
          p = heap_buf.data() + num_experts_;
        }
        #pragma omp for schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          for (int k = 0; k < num_experts_; ++k) {
            scores[k] = gate_raw[k * num_data_ + i] * inv_T;
          }
          Softmax(scores, num_experts_, p);
          for (int k = 0; k < num_experts_; ++k) {
            const size_t idx = static_cast<size_t>(i)
                               + static_cast<size_t>(k) * num_data_;
            const double r = responsibilities_[
                static_cast<size_t>(i) * num_experts_ + k];
            const double weight = weights ? weights[i] : 1.0;
            g[idx] = static_cast<score_t>(weight * (p[k] - r) * inv_T);
            h[idx] = static_cast<score_t>(weight * std::max(
                friedman_factor * p[k] * (1.0 - p[k]) * inv_T2, kMixtureEpsilon));
          }
        }
      }
    };
  };

  for (int k = 0; k < num_experts_; ++k) {
    if (experts_[k]->NumberOfTotalModel() == 0) continue;
    auto cb = make_expert_callback(k);
    experts_[k]->RefitLeavesByGradients(cb, l2_reg, decay);
  }

  if (config_->mixture_gate_type == "gbdt" && gate_->NumberOfTotalModel() > 0) {
    auto cb = make_gate_callback();
    gate_->RefitLeavesByGradients(cb, l2_reg, decay);
  }
}

}  // namespace LightGBM
