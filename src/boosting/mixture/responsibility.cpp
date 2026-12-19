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
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace LightGBM {

double MixtureGBDT::ComputePointwiseLoss(double y, double pred) const {
  double diff = y - pred;
  if (e_step_loss_type_ == "l2") {
    return diff * diff;
  } else if (e_step_loss_type_ == "l1") {
    return std::fabs(diff);
  } else if (e_step_loss_type_ == "quantile") {
    // Pull the quantile level τ from config (same field LightGBM's quantile
    // objective uses). Earlier this was hardcoded to 0.5 with a TODO, so
    // E-step responsibilities were computed against the median even when the
    // user trained for τ=0.9 — silently inconsistent with the objective.
    const double tau = config_->alpha;
    if (diff >= 0) {
      return tau * diff;
    } else {
      return (tau - 1.0) * diff;
    }
  }
  // Default to L2
  return diff * diff;
}

void MixtureGBDT::EStep() {
  // NOTE: Token Choice routing is prone to Expert Collapse without load balancing.
  // Use mixture_load_balance_alpha > 0 to enable auxiliary load balancing loss.
  // Alternatively, use Expert Choice routing (mixture_routing_mode="expert_choice").
  const label_t* labels = train_data_->metadata().label();
  const double alpha = config_->mixture_e_step_alpha;
  const double lb_alpha = config_->mixture_load_balance_alpha;
  const bool estimate_var = config_->mixture_estimate_variance;
  // When gate_type="none", force loss_only mode (no gate probabilities available)
  const std::string mode = (config_->mixture_gate_type == "none")
      ? "loss_only" : config_->mixture_e_step_mode;

  // Precompute load balance penalty for each expert
  // penalty_k = lb_alpha * log(load_k * K)
  // When load_k > 1/K (overloaded): penalty > 0, score decreases
  // When load_k < 1/K (underloaded): penalty < 0, score increases
  std::vector<double> load_penalty(num_experts_, 0.0);
  if (lb_alpha > 0.0) {
    for (int k = 0; k < num_experts_; ++k) {
      // Add small epsilon to avoid log(0)
      double adjusted_load = std::max(expert_load_[k], 1e-10) * num_experts_;
      load_penalty[k] = lb_alpha * std::log(adjusted_load);
    }
  }

  // Precompute the per-expert log-density normalizer that does NOT depend on i.
  //   Gaussian (l2): log p(y|x,f,σ²) = -0.5 log(2πσ²) - (y-f)²/(2σ²)
  //                  → norm_k = -0.5 log(2π σ_k²)         and  scale_k = 1/(2σ_k²)
  //   Laplace (l1):  log p(y|x,f,b)  = -log(2b) - |y-f|/b
  //                  → norm_k = -log(2 b_k)                and  scale_k = 1/b_k
  //   quantile/other: no proper density. Treat the loss as a pseudo-energy
  //                   using a single scale, no normalizer (cancels in softmax).
  std::vector<double> log_norm(num_experts_, 0.0);
  std::vector<double> inv_scale(num_experts_, alpha);
  if (estimate_var) {
    for (int k = 0; k < num_experts_; ++k) {
      const double s = std::max(expert_variance_[k], kMixtureEpsilon);
      if (e_step_loss_type_ == "l1") {
        // s holds Laplace b_k.
        log_norm[k]  = -std::log(2.0 * s);
        inv_scale[k] = 1.0 / s;
      } else if (e_step_loss_type_ == "l2") {
        // s holds variance σ_k². Constant 0.5*log(2π) is sample-independent
        // and cancels under softmax across k *only if* it doesn't depend on
        // k — which it doesn't, so we drop it for cleanliness. The
        // -0.5*log(σ_k²) term DOES depend on k and is essential.
        log_norm[k]  = -0.5 * std::log(s);
        inv_scale[k] = 1.0 / (2.0 * s);
      } else {
        // quantile / other: 1/scale acts as alpha; no normalizer.
        log_norm[k]  = 0.0;
        inv_scale[k] = 1.0 / s;
      }
    }
  }

  // Integer mode dispatch hoisted out of the hot loop (string compares per
  // (i, k) pair are measurable at N·K per iteration).
  const int mode_kind = (mode == "gate_only") ? 1 : (mode == "loss_only") ? 2 : 0;

  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
    double scores_buf[64];
    std::vector<double> scores_heap;
    double* scores;
    if (num_experts_ <= 64) {
      scores = scores_buf;
    } else {
      scores_heap.resize(num_experts_);
      scores = scores_heap.data();
    }

    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      for (int k = 0; k < num_experts_; ++k) {
        double score = 0.0;

        if (mode_kind == 1) {
        // Prior π_k(x) = bias-free softmax of gate logits. The load-balance
        // bias is a routing nudge (DeepSeek), not a probabilistic prior;
        // mixing it into the responsibility softmax forces the gate to
        // learn to undo bias each iter — defeats the point.
        const double gate_prob = gate_proba_no_bias_[i * num_experts_ + k];
        score = std::log(gate_prob + kMixtureEpsilon);
        } else if (mode_kind == 2) {
        const double expert_p = expert_pred_sm_[i * num_experts_ + k];
        const double loss = ComputePointwiseLoss(labels[i], expert_p);
        if (estimate_var) {
          score = log_norm[k] - inv_scale[k] * loss;
        } else {
          score = -alpha * loss;
        }
        } else {
        // em mode: log π_k(x) + log p(y | x, f_k, scale_k); π_k is bias-free
        // (see gate_only branch above for rationale).
        const double gate_prob = gate_proba_no_bias_[i * num_experts_ + k];
        const double expert_p = expert_pred_sm_[i * num_experts_ + k];
        const double loss = ComputePointwiseLoss(labels[i], expert_p);
        if (estimate_var) {
          score = std::log(gate_prob + kMixtureEpsilon)
                + log_norm[k] - inv_scale[k] * loss;
        } else {
          score = std::log(gate_prob + kMixtureEpsilon) - alpha * loss;
        }
        }

        scores[k] = score - load_penalty[k];
      }

      Softmax(scores, num_experts_,
              responsibilities_.data() + i * num_experts_);
    }
  }
}

void MixtureGBDT::UpdateExpertVariances() {
  if (!config_->mixture_estimate_variance) return;

  const label_t* labels = train_data_->metadata().label();
  // Standard MoE M-step for the noise scale (per Jordan-Jacobs):
  //   σ_k² = Σ_i r_ik (y_i - f_k(x_i))² / Σ_i r_ik
  //   b_k  = Σ_i r_ik |y_i - f_k(x_i)| / Σ_i r_ik       (Laplace)
  // Sample-major reduction with per-thread accumulators (avoids false
  // sharing on small num_experts_), merged serially at the end. Runs every
  // iteration, so the O(N·K) pass is worth parallelizing.
  const int loss_kind = (e_step_loss_type_ == "l1") ? 1
                        : (e_step_loss_type_ == "quantile") ? 2 : 0;
  const int num_threads = OMP_NUM_THREADS();
  const size_t one_plane = static_cast<size_t>(num_threads) * num_experts_;
  if (expert_variance_thread_scratch_.size() != 2 * one_plane) {
    expert_variance_thread_scratch_.resize(2 * one_plane);
  }
  std::fill(expert_variance_thread_scratch_.begin(),
            expert_variance_thread_scratch_.end(), 0.0);

  #pragma omp parallel num_threads(num_threads)
  {
    const int tid = omp_get_thread_num();
    double* num_acc_t = expert_variance_thread_scratch_.data()
                        + static_cast<size_t>(tid) * num_experts_;
    double* den_acc_t = expert_variance_thread_scratch_.data() + one_plane
                        + static_cast<size_t>(tid) * num_experts_;
    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double y = static_cast<double>(labels[i]);
      for (int k = 0; k < num_experts_; ++k) {
        const double r = responsibilities_[i * num_experts_ + k];
        const double f = expert_pred_sm_[i * num_experts_ + k];
        const double diff = y - f;
        // Per loss type, accumulate the residual term whose units match the
        // "scale" the E-step then divides by — i.e. the unitless ratio
        //   loss / scale  must equal the log-density exponent.
        //   l2:        scale = σ² = E[diff²],            E-step uses diff²/(2σ²)
        //   l1:        scale = b  = E[|diff|],           E-step uses |diff|/b
        //   quantile:  scale = E[pinball],               E-step uses pinball/scale
        // The earlier code fell into (diff*diff) for *anything other than l1*,
        // so quantile users got `pinball / E[diff²]` — dimensionally O(1/diff)
        // and silently temperature-coupled to the y-scale.
        double residual_term;
        if (loss_kind == 1) {
          residual_term = std::fabs(diff);
        } else if (loss_kind == 2) {
          residual_term = ComputePointwiseLoss(y, f);  // pinball loss
        } else {
          residual_term = diff * diff;
        }
        num_acc_t[k] += r * residual_term;
        den_acc_t[k] += r;
      }
    }
  }

  for (int k = 0; k < num_experts_; ++k) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (int t = 0; t < num_threads; ++t) {
      numerator += expert_variance_thread_scratch_[
          static_cast<size_t>(t) * num_experts_ + k];
      denominator += expert_variance_thread_scratch_[
          one_plane + static_cast<size_t>(t) * num_experts_ + k];
    }
    if (denominator > kMixtureEpsilon) {
      expert_variance_[k] = std::max(
          numerator / denominator, kMixtureEpsilon);
    }
    // else: keep previous estimate; den ~ 0 means no samples are routed to k
  }

  if (iter_ % 10 == 0) {
    std::string buf;
    for (int k = 0; k < num_experts_; ++k) {
      buf += std::to_string(expert_variance_[k]).substr(0, 6) + " ";
    }
    Log::Debug("MixtureGBDT: per-expert noise scale = [%s]", buf.c_str());
  }
}

double MixtureGBDT::ComputeMarginalLogLikelihood() const {
  // Σ_i log Σ_k π_k(x_i) p(y_i | x_i, f_k, scale_k)
  // computed via logsumexp for numerical stability.
  if (num_data_ == 0) {
    return -std::numeric_limits<double>::infinity();
  }
  const label_t* labels = train_data_->metadata().label();
  const bool estimate_var = config_->mixture_estimate_variance;

  std::vector<double> log_norm(num_experts_, 0.0);
  std::vector<double> inv_scale(num_experts_, config_->mixture_e_step_alpha);
  if (estimate_var) {
    for (int k = 0; k < num_experts_; ++k) {
      const double s = std::max(expert_variance_[k], kMixtureEpsilon);
      if (e_step_loss_type_ == "l1") {
        log_norm[k]  = -std::log(2.0 * s);
        inv_scale[k] = 1.0 / s;
      } else if (e_step_loss_type_ == "l2") {
        log_norm[k]  = -0.5 * (std::log(2.0 * M_PI) + std::log(s));
        inv_scale[k] = 1.0 / (2.0 * s);
      } else {
        log_norm[k]  = 0.0;
        inv_scale[k] = 1.0 / s;
      }
    }
  }

  double total = 0.0;
  #pragma omp parallel num_threads(OMP_NUM_THREADS()) reduction(+:total)
  {
    double terms_buf[64];
    std::vector<double> terms_heap;
    double* terms;
    if (num_experts_ <= 64) {
      terms = terms_buf;
    } else {
      terms_heap.resize(num_experts_);
      terms = terms_heap.data();
    }
    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      double max_term = -std::numeric_limits<double>::infinity();
      for (int k = 0; k < num_experts_; ++k) {
      // Prior π_k(x) is bias-free, matching the E-step. ELBO is the model
      // log-likelihood; the routing-side bias is not part of the model.
      const double pi  = gate_proba_no_bias_[i * num_experts_ + k];
      const double f   = expert_pred_sm_[i * num_experts_ + k];
      const double y   = static_cast<double>(labels[i]);
      double loss;
      if (e_step_loss_type_ == "l1") {
        loss = std::fabs(y - f);
      } else if (e_step_loss_type_ == "quantile") {
        // Quantile has no proper density. We treat the asymmetric pinball
        // loss as a Laplace-style log-density exponent (matches the E-step
        // and UpdateExpertVariances). Without this branch the ELBO used
        // squared residuals while EStep used pinball — different "models"
        // in two diagnostics meant the logged number was uninterpretable.
        loss = ComputePointwiseLoss(y, f);
      } else {
        loss = (y - f) * (y - f);
      }
      const double t = std::log(pi + kMixtureEpsilon)
                     + log_norm[k] - inv_scale[k] * loss;
      terms[k] = t;
      if (t > max_term) max_term = t;
      }
      double sum_exp = 0.0;
      for (int k = 0; k < num_experts_; ++k) {
        sum_exp += std::exp(terms[k] - max_term);
      }
      total += max_term + std::log(sum_exp + kMixtureEpsilon);
    }
  }
  return total;
}

void MixtureGBDT::UpdateExpertLoad() {
  // Compute current load per expert (mean responsibility)
  const int num_threads = OMP_NUM_THREADS();
  const size_t scratch_size = static_cast<size_t>(num_threads) * num_experts_;
  if (expert_load_thread_scratch_.size() != scratch_size) {
    expert_load_thread_scratch_.resize(scratch_size);
  }
  std::fill(expert_load_thread_scratch_.begin(),
            expert_load_thread_scratch_.end(), 0.0);

  #pragma omp parallel num_threads(num_threads)
  {
    double* local = expert_load_thread_scratch_.data()
                    + static_cast<size_t>(omp_get_thread_num()) * num_experts_;
    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      for (int k = 0; k < num_experts_; ++k) {
        local[k] += responsibilities_[i * num_experts_ + k];
      }
    }
  }

  for (int k = 0; k < num_experts_; ++k) {
    double total = 0.0;
    for (int t = 0; t < num_threads; ++t) {
      total += expert_load_thread_scratch_[static_cast<size_t>(t) * num_experts_ + k];
    }
    expert_load_[k] = total / num_data_;  // Normalize to [0, 1], sums to 1
  }

  // Log for debugging
  if (iter_ % 10 == 0 && config_->mixture_load_balance_alpha > 0.0) {
    std::string load_str = "";
    for (int k = 0; k < num_experts_; ++k) {
      load_str += std::to_string(expert_load_[k]).substr(0, 5) + " ";
    }
    Log::Debug("MixtureGBDT: Expert loads (aux) = [%s]", load_str.c_str());
  }
}

void MixtureGBDT::EStepExpertChoice() {
  // Step 1: Compute affinity scores
  ComputeAffinityScores();

  // Step 2: Each expert selects top-C samples
  SelectTopSamplesPerExpert();

  // Step 3: Convert selection to soft responsibilities
  ConvertSelectionToResponsibilities();
}

void MixtureGBDT::ComputeAffinityScores() {
  const label_t* labels = train_data_->metadata().label();
  const double alpha = config_->mixture_e_step_alpha;
  const std::string& score_type = config_->mixture_expert_choice_score;
  const bool estimate_var = config_->mixture_estimate_variance;

  // Same per-expert log-density terms as EStep. Before this, Expert-Choice
  // silently ignored mixture_estimate_variance (default true) and always
  // used the legacy fixed-alpha energy — so the y-scale-dependent alpha
  // problem PR #24 fixed for Token-Choice persisted here, and the σ_k² that
  // UpdateExpertVariances kept estimating fed the ELBO diagnostic but not
  // the actual routing objective. Affinity now uses
  // log π_k + log p(y | f_k, σ_k²), consistent with the E-step posterior.
  std::vector<double> log_norm(num_experts_, 0.0);
  std::vector<double> inv_scale(num_experts_, alpha);
  if (estimate_var) {
    for (int k = 0; k < num_experts_; ++k) {
      const double s = std::max(expert_variance_[k], kMixtureEpsilon);
      if (e_step_loss_type_ == "l1") {
        log_norm[k]  = -std::log(2.0 * s);
        inv_scale[k] = 1.0 / s;
      } else if (e_step_loss_type_ == "l2") {
        log_norm[k]  = -0.5 * std::log(s);
        inv_scale[k] = 1.0 / (2.0 * s);
      } else {
        log_norm[k]  = 0.0;
        inv_scale[k] = 1.0 / s;
      }
    }
  }

  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data_; ++i) {
    for (int k = 0; k < num_experts_; ++k) {
      double score = 0.0;

      if (score_type == "gate" || score_type == "combined") {
        // Affinity = log π_k − α·loss is the same "score" form as the E-step:
        // bias does not enter the prior, only routing. Reading the bias-free
        // prior keeps Expert-Choice's affinity consistent with Token-Choice.
        double gate_prob = gate_proba_no_bias_[i * num_experts_ + k];
        score += std::log(gate_prob + kMixtureEpsilon);
      }

      if (score_type == "loss" || score_type == "combined") {
        double expert_p = expert_pred_sm_[i * num_experts_ + k];
        double loss = ComputePointwiseLoss(labels[i], expert_p);
        if (estimate_var) {
          score += log_norm[k] - inv_scale[k] * loss;
        } else {
          score -= alpha * loss;
        }
      }

      // Note: expert_bias_ is already applied in Forward() via gate softmax.
      // Do NOT add it here to avoid double application.

      affinity_scores_[i * num_experts_ + k] = score;
    }
  }
}

void MixtureGBDT::SelectTopSamplesPerExpert() {
  std::fill(expert_selection_mask_.begin(),
            expert_selection_mask_.end(), 0);

  // Compute score statistics to set appropriate noise scale
  double score_std = 0.0;
  {
    double sum = 0.0, sum_sq = 0.0;
    size_t count = static_cast<size_t>(num_data_) * num_experts_;
    for (size_t i = 0; i < count; ++i) {
      sum += affinity_scores_[i];
      sum_sq += affinity_scores_[i] * affinity_scores_[i];
    }
    double mean = sum / count;
    double variance = sum_sq / count - mean * mean;
    score_std = std::sqrt(std::max(variance, 1e-10));
  }

  // Adaptive noise scale based on score variance
  // Early iterations: higher noise (when scores are similar)
  // Later iterations: lower noise (when scores are more distinct)
  const int warmup_iters = config_->mixture_warmup_iters;
  double noise_scale;
  if (iter_ < warmup_iters) {
    // During warmup: noise proportional to score std, with minimum
    // This ensures differentiation even when scores are nearly identical
    noise_scale = std::max(score_std * 0.5, 0.1);
  } else {
    // After warmup: small noise for tie-breaking only
    noise_scale = score_std * 0.01 + 1e-6;
  }

  // Member scratch, fully overwritten per expert — the old per-expert local
  // was K allocations of N x 16 bytes every expert-choice iteration.
  std::vector<std::pair<double, data_size_t>>& scores_idx =
      expert_choice_rank_scratch_;
  if (static_cast<data_size_t>(scores_idx.size()) != num_data_) {
    scores_idx.resize(num_data_);
  }

  for (int k = 0; k < num_experts_; ++k) {
    // Use expert-specific seed for noise (different each iteration and expert)
    std::mt19937 rng(config_->seed + k * 10000 + iter_ * 100);
    std::normal_distribution<double> noise_dist(0.0, noise_scale);

    for (data_size_t i = 0; i < num_data_; ++i) {
      double score = affinity_scores_[i * num_experts_ + k];
      // Add noise to break ties and force differentiation
      score += noise_dist(rng);
      scores_idx[i] = {score, i};
    }

    // Partial sort for top-C (O(N) average)
    int C = std::min(expert_capacity_, static_cast<int>(num_data_));
    std::nth_element(
        scores_idx.begin(),
        scores_idx.begin() + C,
        scores_idx.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    // Mark selected samples
    for (int c = 0; c < C; ++c) {
      data_size_t idx = scores_idx[c].second;
      expert_selection_mask_[idx * num_experts_ + k] = 1;
    }
  }
}

void MixtureGBDT::ConvertSelectionToResponsibilities() {
  const double boost = config_->mixture_expert_choice_boost;
  const bool hard_routing = config_->mixture_expert_choice_hard;
  const double min_r = hard_routing ? 0.0 : (1.0 / (num_experts_ * boost));

  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data_; ++i) {
    double sum = 0.0;
    int num_selected = 0;

    // Assign based on selection
    for (int k = 0; k < num_experts_; ++k) {
      size_t idx = i * num_experts_ + k;
      if (expert_selection_mask_[idx] == 1) {
        // Selected: high responsibility
        if (hard_routing) {
          // Hard routing: use affinity score directly (will be normalized)
          responsibilities_[idx] = std::exp(affinity_scores_[idx]);
        } else {
          // Soft routing: boost selected samples
          responsibilities_[idx] = std::exp(affinity_scores_[idx]) * boost;
        }
        num_selected++;
      } else {
        // Not selected: zero (hard) or minimum (soft)
        responsibilities_[idx] = min_r;
      }
      sum += responsibilities_[idx];
    }

    // Handle edge case: sample not selected by any expert (hard routing)
    if (hard_routing && num_selected == 0) {
      // Uniform distribution as fallback
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] = 1.0 / num_experts_;
      }
    } else {
      // Normalize (sum = 1). Epsilon floor is defensive: in practice sum > 0
      // because soft routing guarantees min_r > 0 for non-selected experts and
      // hard routing's num_selected == 0 path is handled above. Underflow is
      // only possible if every selected expert has affinity ≪ -700 (exp → 0)
      // — vanishingly unlikely given gate logits are bounded — but the cost
      // of floor()ing is zero and it forecloses one NaN-propagation route.
      const double inv_sum = 1.0 / std::max(sum, kMixtureEpsilon);
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] *= inv_sum;
      }
    }
  }
}

void MixtureGBDT::SmoothResponsibilities() {
  const double lambda = config_->mixture_smoothing_lambda;
  if (lambda <= 0.0) {
    return;
  }

  if (config_->mixture_r_smoothing == "ema") {
    // Apply EMA in row order (assumed to be time order)
    // r[i] = (1-lambda)*r[i] + lambda*r[i-1]
    for (data_size_t i = 1; i < num_data_; ++i) {
      double sum = 0.0;
      for (int k = 0; k < num_experts_; ++k) {
        size_t idx = i * num_experts_ + k;
        size_t prev_idx = (i - 1) * num_experts_ + k;
        responsibilities_[idx] = (1.0 - lambda) * responsibilities_[idx] +
                                 lambda * responsibilities_[prev_idx];
        sum += responsibilities_[idx];
      }
      // Renormalize. Mathematically sum ≡ 1 here (convex combination of two
      // already-normalized rows), so the epsilon floor is purely defensive
      // against floating-point pathologies — but it matches the momentum
      // branch below, which has carried the same guard for a while.
      const double inv_sum = 1.0 / std::max(sum, kMixtureEpsilon);
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] *= inv_sum;
      }
    }
  } else if (config_->mixture_r_smoothing == "momentum") {
    // Momentum smoothing: EMA with trend (direction of change)
    // extrapolated[i] = r[i-1] + lambda * (r[i-1] - r[i-2])
    // r_smooth[i] = (1-lambda)*r[i] + lambda*extrapolated[i]
    // This captures "inertia" - if regime is trending in a direction, continue that trend

    for (data_size_t i = 1; i < num_data_; ++i) {
      double sum = 0.0;
      for (int k = 0; k < num_experts_; ++k) {
        size_t idx = i * num_experts_ + k;
        size_t prev_idx = (i - 1) * num_experts_ + k;

        double extrapolated;
        if (i >= 2) {
          // Use trend from previous samples
          size_t prev2_idx = (i - 2) * num_experts_ + k;
          double trend = responsibilities_[prev_idx] - responsibilities_[prev2_idx];
          extrapolated = responsibilities_[prev_idx] + lambda * trend;
        } else {
          // Not enough history, just use previous value
          extrapolated = responsibilities_[prev_idx];
        }

        // Blend current with extrapolated
        responsibilities_[idx] = (1.0 - lambda) * responsibilities_[idx] +
                                 lambda * extrapolated;
        // Clip to valid range
        if (responsibilities_[idx] < 0.0) responsibilities_[idx] = 0.0;
        if (responsibilities_[idx] > 1.0) responsibilities_[idx] = 1.0;
        sum += responsibilities_[idx];
      }
      // Renormalize
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] /= (sum + kMixtureEpsilon);
      }
    }
  }
}

void MixtureGBDT::UpdateExpertBias() {
  // Loss-Free Load Balancing: adjust expert bias when usage falls below threshold
  // Reference: "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (2024)
  //
  // Modified for regime-switching: only intervene when an expert's usage
  // falls below the minimum threshold, allowing natural imbalanced distributions.
  // This is critical for regime-switching data where regimes may be genuinely
  // imbalanced (e.g., 70:30). Bidirectional balancing would fight against
  // the correct solution.
  //
  // min_usage = 1 / (balance_factor * K)
  // e.g., factor=10, K=2 -> min_usage = 5%, allows 95:5 imbalance

  const double min_usage = 1.0 / (config_->mixture_balance_factor * num_experts_);
  const double bias_update_rate = 0.1;
  // Decay rate for healthy experts. Bias is a *corrective* force — once an
  // expert is no longer underloaded, its bias should drift back to zero so
  // the gate's own signal can take over. Without decay, bias accumulated
  // monotonically across iterations and eventually dominated the gate
  // softmax, making the gate's learning effectively a no-op late in training.
  const double bias_decay_rate = 0.02;

  // Bidirectional update with decay:
  //   - underloaded (load < min_usage): push bias up to recover
  //   - healthy (load >= min_usage): exponentially decay bias toward 0
  // Natural regime imbalance (e.g. 70:30) still survives because as long as
  // both experts are above min_usage, neither bias is forced anywhere — they
  // simply decay back to whatever the gate's own logits naturally produce.
  for (int k = 0; k < num_experts_; ++k) {
    if (expert_load_[k] < min_usage) {
      const double load_diff = min_usage - expert_load_[k];
      expert_bias_[k] += bias_update_rate * load_diff;
    } else {
      expert_bias_[k] *= (1.0 - bias_decay_rate);
    }
  }

  // Log for debugging (only occasionally to avoid spam)
  if (iter_ % 10 == 0) {
    std::string load_str = "";
    std::string bias_str = "";
    for (int k = 0; k < num_experts_; ++k) {
      load_str += std::to_string(expert_load_[k]).substr(0, 5) + " ";
      bias_str += std::to_string(expert_bias_[k]).substr(0, 6) + " ";
    }
    Log::Debug("MixtureGBDT: Expert loads = [%s], bias = [%s]",
               load_str.c_str(), bias_str.c_str());
  }
}

}  // namespace LightGBM
