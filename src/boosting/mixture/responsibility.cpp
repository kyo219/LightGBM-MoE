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
      // The asymmetric Laplace density for pinball loss is
      // tau * (1 - tau) / s * exp(-pinball / s). Only tau is shared.
      if (e_step_loss_type_ == "quantile") {
        const double tau = config_->alpha;
        (*log_norm)[k] = -std::log(s) + (include_constant ? std::log(tau * (1.0 - tau)) : 0.0);
      } else {
        (*log_norm)[k] = -std::log(2.0 * s);
      }
      (*inv_scale)[k] = 1.0 / s;
    }
  }
}

void MixtureGBDT::EStep() {
  const auto* labels = train_data_->metadata().label();
  const auto* weights = train_data_->metadata().weights();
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
      const bool active = !weights || weights[i] > 0;
      for (int k = 0; k < num_experts_; ++k) {
        scores[k] = std::log(gate_proba_[off + k] + kMixtureEpsilon);
        if (active) {
          scores[k] += log_norm[k];
          scores[k] -= inv_scale[k] * ComputePointwiseLoss(labels[i], expert_pred_sm_[off + k]);
        }
      }
      Softmax(scores, num_experts_, responsibilities_.data() + off);
    }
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
        terms[k] = std::log(gate_proba_[idx] + kMixtureEpsilon)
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

}  // namespace LightGBM
