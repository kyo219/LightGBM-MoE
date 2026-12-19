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

bool MixtureGBDT::ShouldRefit() const {
  if (!config_->mixture_refit_leaves) return false;
  // Refit is only meaningful past warmup — before warmup, the E-step has not
  // run yet (responsibilities are still r_init), so refit would just rewrite
  // leaves to the same fixed point they were just trained against.
  const int moe_iter = iter_;
  if (moe_iter < config_->mixture_warmup_iters) return false;

  const std::string& trigger = config_->mixture_refit_trigger;
  if (trigger == "always") {
    return true;
  } else if (trigger == "elbo") {
    // v0.8: sliding-window drop OR plateau detection. The v0.7 single-scalar
    // 5%-drop trigger fired 0/6 datasets in the v0.7 acceptance bench because
    // Optuna-tuned configs do not drop ELBO — they plateau at a sub-optimal
    // local fixed point (E-step output stops moving → M-step contributions
    // vanish → ELBO flatlines without dropping). We detect both modes:
    //   • drop    — fast change against the back of the window
    //   • plateau — small spread across the entire window (basin lock-in)
    // Both signals require mixture_estimate_variance=true (otherwise no ELBO
    // is computed and elbo_history_ stays empty → trigger never fires).
    if (elbo_history_.size() < 2) return false;
    const int W = std::max(2, config_->mixture_elbo_window);

    // Cooldown: after a fire, stay quiet for W iters. A normally-converged
    // run plateaus its ELBO permanently; without this the plateau detector
    // fires every remaining iteration and each fire replays every tree —
    // the tail of training degenerates to O(T²) for no benefit. W iters
    // also lets the window refill with post-refit ELBO values, so the next
    // decision is made on data that reflects the refit's effect.
    if (moe_iter - last_refit_moe_iter_ < W) return false;

    // Drop detection — usable as soon as we have ≥2 samples; references the
    // window's earliest (t-W) and latest (t) values.
    const double elbo_t = elbo_history_.back();
    const double elbo_w = elbo_history_.front();
    const double rel_drop = std::max(std::fabs(elbo_w), 1.0);
    if ((elbo_t - elbo_w) / rel_drop < -config_->mixture_elbo_drop_threshold) {
      return true;
    }

    // Plateau detection — requires the window to be full (otherwise "haven't
    // seen W iters yet" looks identical to "no improvement over W iters") and
    // gated by min_iter_for_plateau to skip the warmup-adjacent transient
    // where ELBO is still equilibrating.
    const double plateau_th = config_->mixture_elbo_plateau_threshold;
    if (plateau_th > 0.0
        && static_cast<int>(elbo_history_.size()) >= W
        && moe_iter > config_->mixture_warmup_iters
                      + config_->mixture_elbo_min_iter_for_plateau) {
      double emin = elbo_history_.front();
      double emax = elbo_history_.front();
      for (double v : elbo_history_) {
        if (v < emin) emin = v;
        if (v > emax) emax = v;
      }
      const double rel_plat = std::max(std::fabs(emax), 1.0);
      if ((emax - emin) / rel_plat < plateau_th) {
        return true;
      }
    }
    return false;
  } else if (trigger == "every_n") {
    const int n = std::max(1, config_->mixture_refit_every_n);
    return (moe_iter % n) == 0;
  } else {
    if (!refit_trigger_warned_) {
      Log::Warning("MixtureGBDT: unknown mixture_refit_trigger '%s' — "
                   "treating as 'always'. Valid: always, elbo, every_n.",
                   trigger.c_str());
      refit_trigger_warned_ = true;
    }
    return true;
  }
}

void MixtureGBDT::RefitExpertsAndGate() {
  // v0.7 leaf-refit (issue #37) + v0.8 partition re-grow (issue #41).
  //
  // Phase 1 (v0.8, opt-in via mixture_regrow_oldest_trees): rebuild the
  // oldest M trees of each expert (and gate, when gate_type='gbdt') by
  // discarding their split structures and letting the tree learner pick
  // fresh splits against the current r-weighted gradients. Block coordinate
  // ascent on the (split, leaf) pair — see docs/v0.8/partition_regrow_design.md.
  //
  // Phase 2 (v0.7): rewrite leaf VALUES of every existing tree against the
  // current responsibilities r_ik with split structures held fixed. After
  // Phase 1 has rebuilt trees [0..M-1], Phase 2 retrofits trees [M..T-1]'s
  // leaf values to the new state (their old leaves were computed assuming
  // the old tree-0..M-1 structures, which no longer exist).
  //
  // Both phases share the same r-weighted-gradient callbacks because their
  // gradient definition is identical — what differs is whether we keep the
  // partition (Phase 2) or pick a new one (Phase 1). The callback reads
  // GetPredictAt(0, ...) which returns the *current* cumulative score; the
  // GBDT-side machinery (RegrowTreeAt or RefitLeavesByGradients) arranges
  // for that score to equal the relevant backbone at callback time.
  if (num_data_ <= 0) return;

  const double l2_reg = config_->mixture_refit_l2_reg;
  const double decay  = config_->mixture_refit_decay_rate;

  // ===== Helpers: callback factories shared between Phase 1 and Phase 2 =====
  //
  // Both factories return a `std::function<void(score_t*, score_t*)>` that
  // computes r_ik-weighted (g, h) against the current cumulative score
  // (= backbone in Phase 1 / Phase 2's per-iter loop). Capture-by-value of
  // numerical constants keeps the lambdas safe to copy across phases.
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
    const double dirichlet_lambda = config_->mixture_gate_entropy_lambda;
    const double uniform_prob = 1.0 / num_experts_;
    const double T_local = std::max(gate_temperature_, kMixtureEpsilon);
    const double inv_T = 1.0 / T_local;
    const double inv_T2 = inv_T * inv_T;
    const double friedman_factor = (num_experts_ > 1)
        ? static_cast<double>(num_experts_) / (num_experts_ - 1.0)
        : 1.0;
    return [this, dirichlet_lambda, uniform_prob, inv_T, inv_T2, friedman_factor]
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
            const double base_grad = (p[k] - r) * inv_T;
            const double reg_grad =
                dirichlet_lambda * (p[k] - uniform_prob) * inv_T;
            g[idx] = static_cast<score_t>(base_grad + reg_grad);
            h[idx] = static_cast<score_t>(
                std::max((friedman_factor * p[k] * (1.0 - p[k])
                              + dirichlet_lambda) * inv_T2,
                         kMixtureEpsilon));
          }
        }
      }
    };
  };

  // ===== Phase 1: v0.8 partition re-grow (opt-in) =====
  if (config_->mixture_regrow_oldest_trees) {
    const int M_per_fire = config_->mixture_regrow_per_fire;
    const int min_rem    = config_->mixture_regrow_min_remaining;
    const std::string& mode = config_->mixture_regrow_mode;
    const bool use_delete = (mode == "delete");

    // --- expert regrow ---
    for (int k = 0; k < num_experts_; ++k) {
      const int T_k = experts_[k]->NumberOfTotalModel();
      if (T_k <= min_rem) continue;
      const int M_k = std::min(M_per_fire, T_k - min_rem);
      if (M_k <= 0) continue;

      // Build callback once per expert; reused across the M_k regrow steps.
      // The callback is stateless w.r.t. which slot is being rebuilt because
      // GetPredictAt always returns the current backbone (RegrowTreeAt
      // / DeleteTreeAt arranges for the score to be at f^{(slot-1)}).
      // "delete" mode never invokes it, so skip constructing it there.
      GradHessCb cb;
      if (!use_delete) cb = make_expert_callback(k);
      for (int s_step = 0; s_step < M_k; ++s_step) {
        // For "delete", subsequent trees shift down so the oldest is always
        // slot 0. For "replace", we walk slot 0, 1, ..., M_k-1 in order.
        const int target_slot = use_delete ? 0 : s_step;
        if (use_delete) {
          experts_[k]->DeleteTreeAt(target_slot);
        } else {
          experts_[k]->RegrowTreeAt(target_slot, cb, l2_reg);
        }
      }
    }

    // --- gate regrow (gbdt gate only; leaf_reuse is auto-disabled at Init) ---
    if (config_->mixture_gate_type == "gbdt") {
      // num_tree_per_iteration_ is K for the multiclass gate, so total trees
      // / K = number of iters of K-tree blocks.
      const int total_gate_trees = gate_->NumberOfTotalModel();
      const int T_g = (num_experts_ > 0) ? (total_gate_trees / num_experts_) : 0;
      if (T_g > min_rem) {
        const int M_g = std::min(M_per_fire, T_g - min_rem);
        if (M_g > 0) {
          GradHessCb cb;
          if (!use_delete) cb = make_gate_callback();
          for (int s_step = 0; s_step < M_g; ++s_step) {
            const int target_slot = use_delete ? 0 : s_step;
            if (use_delete) {
              gate_->DeleteTreeAt(target_slot);
            } else {
              gate_->RegrowTreeAt(target_slot, cb, l2_reg);
            }
          }
        }
      }
    }
  }

  // ===== Phase 2: v0.7 leaf refit (always runs when refit_leaves=true) =====
  // Rewrites leaf values across all surviving trees — including the trees
  // just-regrown by Phase 1 (which is harmless because their freshly-built
  // leaves already use a Newton step on the new partition; refit will land
  // on essentially the same leaf values, modulo the decay rate). The main
  // value here is fixing trees [M..T-1] whose leaf values became stale when
  // Phase 1 modified the trees they cumulatively built on top of.
  for (int k = 0; k < num_experts_; ++k) {
    if (experts_[k]->NumberOfTotalModel() == 0) continue;
    auto cb = make_expert_callback(k);
    experts_[k]->RefitLeavesByGradients(cb, l2_reg, decay);
  }

  // Only the GBDT-backed gate has trees to refit. "leaf_reuse" derives gate
  // probabilities from expert leaf statistics so its gate trees are
  // structurally tied to the experts; refitting them here would undo Step 4
  // of MStepGateLeafReuse on the next round. "none" trains no gate at all.
  if (config_->mixture_gate_type == "gbdt" && gate_->NumberOfTotalModel() > 0) {
    auto cb = make_gate_callback();
    gate_->RefitLeavesByGradients(cb, l2_reg, decay);
  }
}

}  // namespace LightGBM
