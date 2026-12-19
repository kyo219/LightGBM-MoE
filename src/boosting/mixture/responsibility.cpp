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

void MixtureGBDT::ComputeDensityTerms(std::vector<double>* log_norm,
                                      std::vector<double>* inv_scale,
                                      bool include_constant) const {
  for (int k = 0; k < num_experts_; ++k) {
    const double s = std::max(expert_variance_[k], kMixtureEpsilon);
    if (e_step_loss_type_ == "l2") {
      // The Gaussian constant cancels in routing but matters for likelihood.
      (*log_norm)[k] = -0.5 * (std::log(s) + (include_constant ? std::log(2.0 * M_PI) : 0.0));
      (*inv_scale)[k] = 0.5 / s;
    } else {
      (*log_norm)[k] = e_step_loss_type_ == "l1" ? -std::log(2.0 * s) : 0.0;
      (*inv_scale)[k] = 1.0 / s;
    }
  }
}

void MixtureGBDT::EStep() {
  const auto* labels = train_data_->metadata().label();
  const auto* weights = train_data_->metadata().weights();
  const double lb_alpha = config_->mixture_load_balance_alpha;
  const bool use_prior = config_->mixture_gate_type != "none" && config_->mixture_e_step_mode != "loss_only";
  const bool use_loss = config_->mixture_e_step_mode != "gate_only";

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

  std::vector<double> log_norm(num_experts_), inv_scale(num_experts_);
  ComputeDensityTerms(&log_norm, &inv_scale);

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
      const size_t off = static_cast<size_t>(i) * num_experts_;
      double* row = use_expert_choice_ ? affinity_scores_.data() + off : scores;
      const bool active = !weights || weights[i] > 0;
      for (int k = 0; k < num_experts_; ++k) {
        // Both routing strategies start from the same bias-free log scores.
        double score = use_prior ? std::log(gate_proba_no_bias_[off + k] + kMixtureEpsilon) : 0.0;
        if (use_loss && active) {
          score += log_norm[k];
          score -= inv_scale[k] * ComputePointwiseLoss(labels[i], expert_pred_sm_[off + k]);
        }
        row[k] = score - load_penalty[k];
      }
      if (!use_expert_choice_) Softmax(row, num_experts_, responsibilities_.data() + off);
    }
  }
  if (use_expert_choice_) {
    SelectTopSamplesPerExpert();
    ConvertSelectionToResponsibilities();
  }
}

void MixtureGBDT::UpdateExpertVariances() {
  const label_t* labels = train_data_->metadata().label();
  const auto* weights = train_data_->metadata().weights();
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
        const double mass = weights ? weights[i] * r : r;
        num_acc_t[k] += mass * residual_term;
        den_acc_t[k] += mass;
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
  const auto* weights = train_data_->metadata().weights();
  std::vector<double> log_norm(num_experts_), inv_scale(num_experts_);
  ComputeDensityTerms(&log_norm, &inv_scale, true);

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
        const size_t idx = static_cast<size_t>(i) * num_experts_ + k;
        const double loss = ComputePointwiseLoss(labels[i], expert_pred_sm_[idx]);
        terms[k] = std::log(gate_proba_no_bias_[idx] + kMixtureEpsilon)
                   + log_norm[k] - inv_scale[k] * loss;
        max_term = std::max(max_term, terms[k]);
      }
      double sum_exp = 0.0;
      for (int k = 0; k < num_experts_; ++k) {
        sum_exp += std::exp(terms[k] - max_term);
      }
      total += (weights ? weights[i] : 1.0) * (max_term + std::log(sum_exp + kMixtureEpsilon));
    }
  }
  return total;
}

void MixtureGBDT::UpdateExpertLoad() {
  const auto* weights = train_data_->metadata().weights();
  const double mass = weights ? std::accumulate(weights, weights + num_data_, 0.0) : num_data_;
  if (mass <= 0) Log::Fatal("Mixture training requires positive total row weight");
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
        local[k] += (weights ? weights[i] : 1.0) * responsibilities_[i * num_experts_ + k];
      }
    }
  }

  for (int k = 0; k < num_experts_; ++k) {
    double total = 0.0;
    for (int t = 0; t < num_threads; ++t) {
      total += expert_load_thread_scratch_[static_cast<size_t>(t) * num_experts_ + k];
    }
    expert_load_[k] = total / mass;  // Normalize to [0, 1], sums to 1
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

void MixtureGBDT::SelectTopSamplesPerExpert() {
  std::fill(expert_selection_mask_.begin(),
            expert_selection_mask_.end(), 0);

  const auto* weights = train_data_->metadata().weights();
  auto& ranked = expert_choice_rank_scratch_;
  ranked.reserve(num_data_);
  for (int k = 0; k < num_experts_; ++k) {
    ranked.clear();
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (weights && weights[i] == 0) continue;
      ranked.emplace_back(affinity_scores_[static_cast<size_t>(i) * num_experts_ + k], i);
    }
    const size_t count = std::min<size_t>(expert_capacity_, ranked.size());
    if (count < ranked.size()) {
      std::nth_element(ranked.begin(), ranked.begin() + count, ranked.end(),
                       [](const auto& a, const auto& b) { return a > b; });
    }
    for (size_t j = 0; j < count; ++j) {
      expert_selection_mask_[static_cast<size_t>(ranked[j].second) * num_experts_ + k] = 1;
    }
  }
}

void MixtureGBDT::ConvertSelectionToResponsibilities() {
  // Soft selection multiplies the odds of selected experts by K. Apply the
  // bonus in log space so a change of label units cannot shift the odds.
  const bool hard = config_->mixture_expert_choice_hard;
  const double bonus = std::log(static_cast<double>(num_experts_));
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data_; ++i) {
    const auto off = static_cast<size_t>(i) * num_experts_;
    auto* scores = affinity_scores_.data() + off;
    const auto* selected = expert_selection_mask_.data() + off;
    const bool covered = std::any_of(selected, selected + num_experts_, [](int v) { return v != 0; });
    for (int k = 0; k < num_experts_; ++k) {
      if (hard && covered && !selected[k]) scores[k] = -std::numeric_limits<double>::infinity();
      if (!hard && selected[k]) scores[k] += bonus;
    }
    Softmax(scores, num_experts_, responsibilities_.data() + off);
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
      const double inv_sum = 1.0 / std::max(sum, kMixtureEpsilon);
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] *= inv_sum;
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
  // Intervene below a tenth of equal usage (5% for two experts).
  const double min_usage = 0.1 / num_experts_;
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
