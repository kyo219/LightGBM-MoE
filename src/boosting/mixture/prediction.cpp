/*!
 * Copyright (c) 2016 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Mixture-of-Experts GBDT extension for regime-switching models.
 */
#include "../mixture_gbdt.h"

#include <LightGBM/utils/openmp_wrapper.h>
#include <LightGBM/prediction_early_stop.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace LightGBM {

namespace {
/*! \brief Shared no-op early-stop instance for the per-row predict paths.
 * Constructing one per Predict* call showed up as per-row overhead when the
 * C API loops these functions over full matrices (the instance is stateless
 * for "none", so a single shared const object is thread-safe). */
const PredictionEarlyStopInstance& NoEarlyStopInstance() {
  static const PredictionEarlyStopInstance kNoEarlyStop =
      CreatePredictionEarlyStopInstance("none", PredictionEarlyStopConfig());
  return kNoEarlyStop;
}

}  // namespace

void MixtureGBDT::ComputeGateProbForInference(const double* gate_raw,
                                              double* gate_prob) const {
  // Mirror Forward()/ForwardValid(): apply per-expert bias and temperature
  // before softmax. Without this, models trained with non-default
  // `mixture_balance_factor` (which drives expert_bias_) or temperature
  // annealing produce a routing at inference that does not match the routing
  // used during training — silently degrading test metrics.
  double scores_buf[64];
  double* scores;
  if (num_experts_ <= 64) {
    scores = scores_buf;
  } else {
    // Inference calls this once per row. Keep one capacity per prediction
    // worker instead of crossing a sharp malloc/free cliff at K=65.
    static thread_local std::vector<double> scores_heap;
    if (scores_heap.size() < static_cast<size_t>(num_experts_)) {
      scores_heap.resize(num_experts_);
    }
    scores = scores_heap.data();
  }
  const double inv_T = 1.0 / std::max(gate_temperature_, kMixtureEpsilon);
  for (int k = 0; k < num_experts_; ++k) {
    scores[k] = (gate_raw[k] + expert_bias_[k]) * inv_T;
  }
  Softmax(scores, num_experts_, gate_prob);
}

void MixtureGBDT::Softmax(const double* scores, int n, double* probs) const {
  // Find max for numerical stability
  double max_score = scores[0];
  for (int i = 1; i < n; ++i) {
    if (scores[i] > max_score) max_score = scores[i];
  }

  // Compute exp and sum
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    probs[i] = std::exp(scores[i] - max_score);
    sum += probs[i];
  }

  // Normalize
  for (int i = 0; i < n; ++i) {
    probs[i] /= sum;
  }
}

// Both score updaters use class-major buffers. Only the E-step needs an
// additional bias-free prior. Leaf statistics are targets, never predictions.
void MixtureGBDT::RouteBatch(const double* raw, data_size_t rows,
                             double* probabilities, double* prior) const {
  const bool biased = std::any_of(expert_bias_.begin(), expert_bias_.end(),
                                  [](double b) { return b != 0.0; });
  const double inv_t = 1.0 / std::max(gate_temperature_, kMixtureEpsilon);
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
    std::vector<double> scores(num_experts_);
    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < rows; ++i) {
      const size_t offset = static_cast<size_t>(i) * num_experts_;
      for (int k = 0; k < num_experts_; ++k) {
        scores[k] = raw[static_cast<size_t>(k) * rows + i];
      }
      ComputeGateProbForInference(scores.data(), probabilities + offset);
      if (prior && biased) {
        for (double& score : scores) score *= inv_t;
        Softmax(scores.data(), num_experts_, prior + offset);
      } else if (prior) {
        std::copy_n(probabilities + offset, num_experts_, prior + offset);
      }
    }
  }
  ApplyMarkovSmoothing(rows, probabilities);
  if (prior) ApplyMarkovSmoothing(rows, prior);
}

void MixtureGBDT::Forward() {
  // Borrow each expert's training-score pointer (cumulative prediction f_k).
  // Experts have a null objective, so the old GetPredictAt(0, ...) here was a
  // verbatim N-double copy of exactly this buffer, K times per Forward call.
  // The buffers never reallocate during a fit; snapshot semantics for the
  // M-step are provided by expert_pred_sm_ (filled below).
  if (static_cast<int>(expert_score_ptrs_.size()) != num_experts_) {
    expert_score_ptrs_.assign(num_experts_, nullptr);
  }
  for (int k = 0; k < num_experts_; ++k) {
    int64_t out_len;
    expert_score_ptrs_[k] = experts_[k]->GetTrainingScore(&out_len);
  }

  int64_t gate_raw_len;
  const double* gate_raw = gate_->GetTrainingScore(&gate_raw_len);
  RouteBatch(gate_raw, num_data_, gate_proba_.data(), gate_proba_no_bias_.data());

  // Snapshot expert predictions and compute yhat in one pass. Keeping these
  // as separate loops reread the full N x K snapshot immediately after
  // writing it, adding a pure memory-bandwidth pass to every Forward().
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_data_; ++i) {
    double sum = 0.0;
    for (int k = 0; k < num_experts_; ++k) {
      const size_t idx = static_cast<size_t>(i) * num_experts_ + k;
      const double pred = expert_score_ptrs_[k][i];
      expert_pred_sm_[idx] = pred;
      sum += gate_proba_[idx] * pred;
    }
    yhat_[i] = sum;
  }
}

void MixtureGBDT::ForwardValid(int valid_idx) {
  CHECK(valid_idx >= 0 && valid_idx < static_cast<int>(valid_datas_.size()));

  const Dataset* valid_data = valid_datas_[valid_idx];
  data_size_t num_valid = valid_data->num_data();
  int data_idx = valid_idx + 1;  // data_idx 0 is training data

  std::vector<double>& expert_pred = expert_pred_valid_[valid_idx];
  std::vector<double>& gate_proba = gate_proba_valid_[valid_idx];
  std::vector<double>& yhat = yhat_valid_[valid_idx];

  // Get gate raw predictions on validation data (class-major order).
  // Persistent per-valid-set scratch — no zero-copy accessor exists for
  // valid scores, but at least the N_valid x K allocation is hoisted.
  std::vector<double>& gate_raw = gate_raw_valid_[valid_idx];
  int64_t out_len;
  gate_->GetPredictAt(data_idx, gate_raw.data(), &out_len);

  RouteBatch(gate_raw.data(), num_valid, gate_proba.data(), nullptr);

  // Only one N-sized expert scratch is needed: validation metrics consume
  // yhat, never the full N x K expert matrix. Fetch one expert at a time and
  // accumulate it directly into yhat.
  std::fill(yhat.begin(), yhat.end(), 0.0);
  for (int k = 0; k < num_experts_; ++k) {
    int64_t expert_out_len;
    experts_[k]->GetPredictAt(data_idx, expert_pred.data(), &expert_out_len);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_valid; ++i) {
      yhat[i] += gate_proba[static_cast<size_t>(i) * num_experts_ + k]
                 * expert_pred[i];
    }
  }
}

int MixtureGBDT::NumPredictOneRow(int start_iteration, int num_iteration,
                                   bool is_pred_leaf, bool is_pred_contrib) const {
  (void)start_iteration;
  (void)num_iteration;
  (void)is_pred_leaf;
  (void)is_pred_contrib;
  // Return 1 for the combined prediction
  return 1;
}

void MixtureGBDT::Predict(const double* features, double* output,
                          const PredictionEarlyStopInstance* earlyStop) const {
  const PredictionEarlyStopInstance* early_stop_ptr =
      earlyStop ? earlyStop : &NoEarlyStopInstance();

  // Stack buffers for K ≤ 64: this function runs once per row inside the
  // C API's parallel predict loop, so per-call heap allocations are pure
  // per-row overhead.
  double stack_buf[3 * 64];
  double* expert_preds;
  double* gate_raw;
  double* gate_prob;
  if (num_experts_ <= 64) {
    expert_preds = stack_buf;
    gate_raw = stack_buf + num_experts_;
    gate_prob = stack_buf + 2 * num_experts_;
  } else {
    static thread_local std::vector<double> heap_buf;
    const size_t required = 3 * static_cast<size_t>(num_experts_);
    if (heap_buf.size() < required) heap_buf.resize(required);
    expert_preds = heap_buf.data();
    gate_raw = heap_buf.data() + num_experts_;
    gate_prob = heap_buf.data() + 2 * num_experts_;
  }

  for (int k = 0; k < num_experts_; ++k) {
    experts_[k]->Predict(features, &expert_preds[k], early_stop_ptr);
  }
  gate_->PredictRaw(features, gate_raw, early_stop_ptr);
  ComputeGateProbForInference(gate_raw, gate_prob);

  double sum = 0.0;
  for (int k = 0; k < num_experts_; ++k) {
    sum += gate_prob[k] * expert_preds[k];
  }
  *output = sum;
}

void MixtureGBDT::PredictRaw(const double* features, double* output,
                             const PredictionEarlyStopInstance* earlyStop) const {
  Predict(features, output, earlyStop);
}

void MixtureGBDT::PredictByMap(const std::unordered_map<int, double>& features, double* output,
                               const PredictionEarlyStopInstance* early_stop) const {
  const PredictionEarlyStopInstance* early_stop_ptr =
      early_stop ? early_stop : &NoEarlyStopInstance();

  // Stack buffers for K ≤ 64 — same per-row rationale as Predict() above;
  // this is the per-row path for map-based (sparse single-row) prediction.
  double stack_buf[3 * 64];
  double* expert_preds;
  double* gate_raw;
  double* gate_prob;
  if (num_experts_ <= 64) {
    expert_preds = stack_buf;
    gate_raw = stack_buf + num_experts_;
    gate_prob = stack_buf + 2 * num_experts_;
  } else {
    static thread_local std::vector<double> heap_buf;
    const size_t required = 3 * static_cast<size_t>(num_experts_);
    if (heap_buf.size() < required) heap_buf.resize(required);
    expert_preds = heap_buf.data();
    gate_raw = heap_buf.data() + num_experts_;
    gate_prob = heap_buf.data() + 2 * num_experts_;
  }

  for (int k = 0; k < num_experts_; ++k) {
    experts_[k]->PredictByMap(features, &expert_preds[k], early_stop_ptr);
  }

  gate_->PredictRawByMap(features, gate_raw, early_stop_ptr);

  ComputeGateProbForInference(gate_raw, gate_prob);

  double sum = 0.0;
  for (int k = 0; k < num_experts_; ++k) {
    sum += gate_prob[k] * expert_preds[k];
  }
  *output = sum;
}

void MixtureGBDT::PredictRawByMap(const std::unordered_map<int, double>& features, double* output,
                                  const PredictionEarlyStopInstance* early_stop) const {
  PredictByMap(features, output, early_stop);
}

void MixtureGBDT::PredictRegime(const double* features, int* output) const {
  // argmax(softmax((z+b)/T)) == argmax(z+b) for positive T. Avoid K exp()
  // calls, normalization, and a second K-sized buffer on every row.
  double stack_buf[64];
  double* gate_raw;
  if (num_experts_ <= 64) {
    gate_raw = stack_buf;
  } else {
    static thread_local std::vector<double> heap_buf;
    if (heap_buf.size() < static_cast<size_t>(num_experts_)) {
      heap_buf.resize(num_experts_);
    }
    gate_raw = heap_buf.data();
  }
  gate_->PredictRaw(features, gate_raw, &NoEarlyStopInstance());

  int best_k = 0;
  double best_score = gate_raw[0] + expert_bias_[0];
  for (int k = 1; k < num_experts_; ++k) {
    const double score = gate_raw[k] + expert_bias_[k];
    if (score > best_score) {
      best_score = score;
      best_k = k;
    }
  }
  *output = best_k;
}

void MixtureGBDT::PredictRegimeProba(const double* features, double* output) const {
  double gate_raw_buf[64];
  double* gate_raw;
  if (num_experts_ <= 64) {
    gate_raw = gate_raw_buf;
  } else {
    static thread_local std::vector<double> heap_buf;
    if (heap_buf.size() < static_cast<size_t>(num_experts_)) {
      heap_buf.resize(num_experts_);
    }
    gate_raw = heap_buf.data();
  }
  gate_->PredictRaw(features, gate_raw, &NoEarlyStopInstance());
  ComputeGateProbForInference(gate_raw, output);
}

void MixtureGBDT::PredictExpertPred(const double* features, double* output) const {
  for (int k = 0; k < num_experts_; ++k) {
    experts_[k]->Predict(features, &output[k], &NoEarlyStopInstance());
  }
}

void MixtureGBDT::PredictWithGateProba(const double* features,
                                       const double* gate_proba,
                                       double* output) const {
  double sum = 0.0;
  for (int k = 0; k < num_experts_; ++k) {
    double expert_pred;
    experts_[k]->Predict(features, &expert_pred, &NoEarlyStopInstance());
    sum += gate_proba[k] * expert_pred;
  }
  *output = sum;
}

void MixtureGBDT::ApplyMarkovSmoothing(int32_t num_rows,
                                        double* probabilities) const {
  if (!use_markov_ || num_rows <= 1) return;
  const double lambda = config_->mixture_smoothing_lambda;
  if (lambda <= 0.0) return;

  // Work backwards so row i-1 is still the unsmoothed gate output when row i
  // consumes it. This exactly matches Forward()'s one-step prior and needs no
  // second N x K buffer.
  for (int32_t i = num_rows - 1; i >= 1; --i) {
    double sum = 0.0;
    const size_t cur_off = static_cast<size_t>(i) * num_experts_;
    const size_t prev_off = static_cast<size_t>(i - 1) * num_experts_;
    for (int k = 0; k < num_experts_; ++k) {
      probabilities[cur_off + k] =
          (1.0 - lambda) * probabilities[cur_off + k]
          + lambda * probabilities[prev_off + k];
      sum += probabilities[cur_off + k];
    }
    const double inv_sum = 1.0 / std::max(sum, kMixtureEpsilon);
    for (int k = 0; k < num_experts_; ++k) {
      probabilities[cur_off + k] *= inv_sum;
    }
  }
}

void MixtureGBDT::PredictWithPrevProba(const double* features, const double* prev_proba,
                                        double* output) const {
  const PredictionEarlyStopInstance* early_stop_ptr = &NoEarlyStopInstance();

  // One per-thread allocation for this legacy single-row entry point.
  static thread_local std::vector<double> buffers;
  const size_t required = 3 * static_cast<size_t>(num_experts_);
  if (buffers.size() < required) buffers.resize(required);
  double* expert_preds = buffers.data();
  double* gate_raw = expert_preds + num_experts_;
  double* gate_prob = gate_raw + num_experts_;

  for (int k = 0; k < num_experts_; ++k) {
    experts_[k]->Predict(features, &expert_preds[k], early_stop_ptr);
  }

  // Get current gate probabilities
  gate_->PredictRaw(features, gate_raw, early_stop_ptr);
  ComputeGateProbForInference(gate_raw, gate_prob);

  // Blend with prev_proba if provided and in Markov mode
  if (use_markov_ && prev_proba != nullptr) {
    const double lambda = config_->mixture_smoothing_lambda;
    if (lambda > 0.0) {
      double sum = 0.0;
      for (int k = 0; k < num_experts_; ++k) {
        gate_prob[k] = (1.0 - lambda) * gate_prob[k] + lambda * prev_proba[k];
        sum += gate_prob[k];
      }
      // Renormalize
      for (int k = 0; k < num_experts_; ++k) {
        gate_prob[k] /= sum;
      }
    }
  }

  // Compute weighted sum
  double sum = 0.0;
  for (int k = 0; k < num_experts_; ++k) {
    sum += gate_prob[k] * expert_preds[k];
  }
  *output = sum;
}

void MixtureGBDT::PredictRegimeProbaWithPrevProba(const double* features, const double* prev_proba,
                                                   double* output) const {
  // Get current gate probabilities
  double stack_buf[64];
  double* gate_raw = stack_buf;
  if (num_experts_ > 64) {
    static thread_local std::vector<double> heap_buf;
    if (heap_buf.size() < static_cast<size_t>(num_experts_)) {
      heap_buf.resize(num_experts_);
    }
    gate_raw = heap_buf.data();
  }
  gate_->PredictRaw(features, gate_raw, &NoEarlyStopInstance());
  ComputeGateProbForInference(gate_raw, output);

  // Blend with prev_proba if provided and in Markov mode
  if (use_markov_ && prev_proba != nullptr) {
    const double lambda = config_->mixture_smoothing_lambda;
    if (lambda > 0.0) {
      double sum = 0.0;
      for (int k = 0; k < num_experts_; ++k) {
        output[k] = (1.0 - lambda) * output[k] + lambda * prev_proba[k];
        sum += output[k];
      }
      // Renormalize
      for (int k = 0; k < num_experts_; ++k) {
        output[k] /= sum;
      }
    }
  }
}

}  // namespace LightGBM
