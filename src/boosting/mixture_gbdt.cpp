/*!
 * Copyright (c) 2016 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Mixture-of-Experts GBDT extension for regime-switching models.
 */
#include "mixture_gbdt.h"

#include <LightGBM/metric.h>
#include <LightGBM/objective_function.h>
#include <LightGBM/prediction_early_stop.h>
#include <LightGBM/utils/common.h>
#include <LightGBM/utils/log.h>
#include <LightGBM/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace LightGBM {

namespace {

void ValidateMixtureConfig(const Config& config) {
  const auto& obj = config.objective;
  if (config.num_class != 1 || config.reg_sqrt ||
      (obj != "regression" && obj != "regression_l1" && obj != "quantile" &&
       obj != "huber" && obj != "fair" && obj != "mape")) {
    Log::Fatal("MixtureGBDT requires a single-output regression objective "
               "(regression, regression_l1, quantile, huber, fair or mape) "
               "without reg_sqrt. Got objective='%s'.", obj.c_str());
  }
  if (config.mixture_gate_mse_weight > 0 &&
      (obj != "regression" || config.mixture_gate_type != "gbdt" ||
       config.mixture_r_smoothing == "markov" || config.mixture_refit_leaves)) {
    Log::Fatal("mixture_gate_mse_weight requires regression with a gbdt gate, "
               "without Markov smoothing or leaf refit");
  }
  {
    auto check_enum = [](const char* name, const std::string& value,
                         std::initializer_list<const char*> valid) {
      for (const char* v : valid) {
        if (value == v) return;
      }
      std::string valid_str;
      for (const char* v : valid) {
        if (!valid_str.empty()) valid_str += ", ";
        valid_str += v;
      }
      Log::Fatal("MixtureGBDT: unknown %s '%s'. Valid values: %s.",
                   name, value.c_str(), valid_str.c_str());
    };
    check_enum("mixture_init", config.mixture_init,
               {"uniform", "interaction", "projected_interaction", "quantile", "random", "balanced_kmeans",
                "kmeans_features", "gmm", "gmm_features", "tree_hierarchical"});
    check_enum("mixture_gate_type", config.mixture_gate_type,
               {"gbdt", "none", "leaf_reuse"});
    check_enum("mixture_r_smoothing", config.mixture_r_smoothing,
               {"none", "ema", "markov", "momentum"});
    check_enum("mixture_e_step_mode", config.mixture_e_step_mode,
               {"em", "gate_only", "loss_only"});
    check_enum("mixture_e_step_loss", config.mixture_e_step_loss,
               {"auto", "l2", "l1", "quantile"});
    check_enum("mixture_routing_mode", config.mixture_routing_mode,
               {"token_choice", "expert_choice"});
    check_enum("mixture_expert_choice_score", config.mixture_expert_choice_score,
               {"gate", "loss", "combined"});
    check_enum("mixture_dropout_schedule", config.mixture_dropout_schedule,
               {"constant", "linear", "cosine"});
    check_enum("mixture_refit_trigger", config.mixture_refit_trigger,
               {"always", "elbo", "every_n"});
    check_enum("mixture_regrow_mode", config.mixture_regrow_mode,
               {"replace", "delete"});
  }
}

}  // anonymous namespace

MixtureGBDT::MixtureGBDT()
    : num_experts_(4),
      train_data_(nullptr),
      objective_function_(nullptr),
      num_data_(0),
      iter_(0),
      max_feature_idx_(0),
      label_idx_(0),
      use_markov_(false),
      use_momentum_(false),
      gate_temperature_(1.0),
      early_stopping_round_(0),
      early_stopping_min_delta_(0.0),
      es_first_metric_only_(false) {
}

MixtureGBDT::~MixtureGBDT() {
  for (BinIterator* p : leaf_reuse_iters_) {
    delete p;
  }
}

void MixtureGBDT::Init(const Config* config, const Dataset* train_data,
                       const ObjectiveFunction* objective_function,
                       const std::vector<const Metric*>& training_metrics) {
  CHECK_NOTNULL(train_data);
  train_data_ = train_data;
  objective_function_ = objective_function;
  training_metrics_ = training_metrics;
  num_data_ = train_data_->num_data();

  // leaf_reuse gate uses bin data directly (no raw features needed)
  iter_ = 0;

  // Store original config
  config_ = std::unique_ptr<Config>(new Config(*config));
  num_experts_ = config_->mixture_num_experts;
  gate_iters_per_round_ = std::max(1, config_->mixture_gate_iters_per_round);

  ValidateMixtureConfig(*config_);
  checkpoints_.clear();
  if (train_data->metadata().init_score()) {
    Log::Fatal("MixtureGBDT does not support init_score");
  }
  // v0.7 leaf-refit incompatibility guard: leaf_reuse gate derives routing
  // from expert-tree leaf statistics, but RefitExpertsAndGate only refits the
  // gate when gate_type=gbdt — refitting expert leaves while leaving the
  // gate's accumulated GBDT trees frozen produces an asymmetric update that
  // empirically degrades vix by +7% under uniform init (see
  // bench_results/bench_v07_per_config_uniform.md). Force refit off in this
  // combination and warn once at Init.
  if (config_->mixture_refit_leaves && config_->mixture_gate_type == "leaf_reuse") {
    Log::Warning(
        "MixtureGBDT: mixture_refit_leaves=true is not supported with "
        "mixture_gate_type='leaf_reuse'. Refit only rewrites expert leaves "
        "(and gbdt-mode gate leaves); leaf_reuse's gate GBDT would stay frozen, "
        "causing routing inconsistency. Forcing mixture_refit_leaves=false. "
        "Either set gate_type='gbdt' to enable refit, or accept the v0.6 "
        "append-only behavior with leaf_reuse.");
    config_->mixture_refit_leaves = false;
  }

  // v0.8 partition re-grow incompatibility guard. Same root cause as the
  // v0.7 guard above — RefitExpertsAndGate (which is what fires regrow)
  // only operates on expert trees and the gbdt-mode gate. With leaf_reuse
  // the gate's GBDT trees would stay structurally frozen while the expert
  // partitions are being rewritten under them, producing the same kind of
  // asymmetric update that hurt v0.7 (+7% RMSE on vix in the v0.7 acceptance
  // bench). Force regrow off and warn once.
  if (config_->mixture_regrow_oldest_trees &&
      config_->mixture_gate_type == "leaf_reuse") {
    Log::Warning(
        "MixtureGBDT: mixture_regrow_oldest_trees=true is not supported with "
        "mixture_gate_type='leaf_reuse'. Partition re-grow rewrites expert "
        "tree splits but leaf_reuse's gate GBDT would stay frozen, producing "
        "an asymmetric update. Forcing mixture_regrow_oldest_trees=false. "
        "Use gate_type='gbdt' to enable regrow.");
    config_->mixture_regrow_oldest_trees = false;
  }

  // Get feature info
  max_feature_idx_ = train_data_->num_total_features() - 1;
  label_idx_ = train_data_->label_idx();
  feature_names_ = train_data_->feature_names();

  // Determine E-step loss type
  if (config_->mixture_e_step_loss == "auto") {
    // Infer from objective
    if (config_->objective == "regression_l1" || config_->objective == "l1" ||
        config_->objective == "mean_absolute_error" || config_->objective == "mae") {
      e_step_loss_type_ = "l1";
    } else if (config_->objective == "quantile") {
      e_step_loss_type_ = "quantile";
    } else {
      e_step_loss_type_ = "l2";  // default fallback
    }
  } else {
    e_step_loss_type_ = config_->mixture_e_step_loss;
  }

  Log::Info("MixtureGBDT: Initializing with %d experts, E-step loss type: %s",
            num_experts_, e_step_loss_type_.c_str());

  // Create expert config (same as original but for regression)
  expert_config_ = std::unique_ptr<Config>(new Config(*config));
  // Experts use the same objective as the mixture
  //
  // Disable per-expert bagging. With hard M-step sparse activation (#10) we
  // already restrict each expert to its assigned samples via SetBaggingData
  // from MStepExperts; if the user also sets bagging_fraction<1.0 / bagging_freq>0
  // then GBDT::TrainOneIter's internal Bagging() overwrites our restriction
  // with a random bag of the *full* dataset. Combined with the sparse-gradient
  // vector we hand the expert (zero grad for unassigned samples), this produces
  // degenerate per-bin histograms where the "best" split has one side empty —
  // the LightGBM split finder then trips CHECK_GT(left_count/right_count, 0)
  // (issue #16; doesn't reproduce on standard GBDT because every sample carries
  // a real gradient there). Sparse activation is MoE's equivalent of bagging.
  expert_config_->bagging_fraction = 1.0;
  expert_config_->bagging_freq = 0;
  expert_config_->pos_bagging_fraction = 1.0;
  expert_config_->neg_bagging_fraction = 1.0;

  // Force leaf-output renewal whenever experts run with quantized gradients.
  // Sparse activation (hard M-step) gives unassigned samples hess≈1e-12 — the
  // quantized leaf-value path then derives leaf outputs from int histogram
  // sums × grad/hess scales computed over the full vector, which produces
  // systematically biased outputs (RMSE blows up by ~3-20x in the bench).
  // Renewing leaf outputs from the original float gradients restores accuracy
  // while keeping the quantized split-finding speedup.
  if (expert_config_->use_quantized_grad) {
    expert_config_->quant_train_renew_leaf = true;
    Log::Info("MixtureGBDT: use_quantized_grad=true, forcing quant_train_renew_leaf=true "
              "on experts (mitigates RMSE regression with hard M-step sparse activation)");
  }

  // Create gate config (multiclass classification)
  gate_config_ = std::unique_ptr<Config>(new Config(*config));
  gate_config_->objective = "multiclass";
  gate_config_->num_class = num_experts_;
  gate_config_->max_depth = config_->mixture_gate_max_depth;
  gate_config_->num_leaves = config_->mixture_gate_num_leaves;
  gate_config_->learning_rate = config_->mixture_gate_learning_rate;
  gate_config_->lambda_l2 = config_->mixture_gate_lambda_l2;
  if (gate_config_->use_quantized_grad) {
    gate_config_->quant_train_renew_leaf = true;
  }

  // Gate temperature annealing
  gate_temperature_ = config_->mixture_gate_temperature_init;

  // Initialize experts
  // Note: We pass nullptr for objective_function because we use custom gradients
  // (responsibility-weighted) in MStepExperts. The main objective is stored in
  // objective_function_ and used to compute gradients on yhat.
  // Each expert gets a different seed to break symmetry when using uniform initialization.
  // Per-expert hyperparameters (max_depth, num_leaves, min_data_in_leaf, min_gain_to_split) can be specified.
  Log::Debug("MixtureGBDT::Init - creating %d experts", num_experts_);

  // Validate per-expert hyperparameters if provided
  const bool use_per_expert_max_depth = !config_->mixture_expert_max_depths.empty();
  const bool use_per_expert_num_leaves = !config_->mixture_expert_num_leaves.empty();
  const bool use_per_expert_min_data_in_leaf = !config_->mixture_expert_min_data_in_leaf.empty();
  const bool use_per_expert_min_gain_to_split = !config_->mixture_expert_min_gain_to_split.empty();
  const bool use_per_expert_extra_trees = !config_->mixture_expert_extra_trees.empty();

  if (use_per_expert_max_depth &&
      static_cast<int>(config_->mixture_expert_max_depths.size()) != num_experts_) {
    Log::Fatal("mixture_expert_max_depths must have exactly %d values (one per expert), got %d",
               num_experts_, static_cast<int>(config_->mixture_expert_max_depths.size()));
  }
  if (use_per_expert_num_leaves &&
      static_cast<int>(config_->mixture_expert_num_leaves.size()) != num_experts_) {
    Log::Fatal("mixture_expert_num_leaves must have exactly %d values (one per expert), got %d",
               num_experts_, static_cast<int>(config_->mixture_expert_num_leaves.size()));
  }
  if (use_per_expert_min_data_in_leaf &&
      static_cast<int>(config_->mixture_expert_min_data_in_leaf.size()) != num_experts_) {
    Log::Fatal("mixture_expert_min_data_in_leaf must have exactly %d values (one per expert), got %d",
               num_experts_, static_cast<int>(config_->mixture_expert_min_data_in_leaf.size()));
  }
  if (use_per_expert_min_gain_to_split &&
      static_cast<int>(config_->mixture_expert_min_gain_to_split.size()) != num_experts_) {
    Log::Fatal("mixture_expert_min_gain_to_split must have exactly %d values (one per expert), got %d",
               num_experts_, static_cast<int>(config_->mixture_expert_min_gain_to_split.size()));
  }
  if (use_per_expert_extra_trees &&
      static_cast<int>(config_->mixture_expert_extra_trees.size()) != num_experts_) {
    Log::Fatal("mixture_expert_extra_trees must have exactly %d values (one per expert), got %d",
               num_experts_, static_cast<int>(config_->mixture_expert_extra_trees.size()));
  }

  experts_.clear();
  experts_.reserve(num_experts_);
  expert_configs_.clear();
  expert_configs_.reserve(num_experts_);
  for (int k = 0; k < num_experts_; ++k) {
    Log::Debug("MixtureGBDT::Init - creating expert %d", k);
    // Create per-expert config with different seed for symmetry breaking
    expert_configs_.emplace_back(new Config(*expert_config_));
    expert_configs_[k]->seed = config_->seed + k + 1;  // Different seed per expert

    // Apply per-expert hyperparameters if specified
    if (use_per_expert_max_depth) {
      expert_configs_[k]->max_depth = config_->mixture_expert_max_depths[k];
    }
    if (use_per_expert_num_leaves) {
      expert_configs_[k]->num_leaves = config_->mixture_expert_num_leaves[k];
    }
    if (use_per_expert_min_data_in_leaf) {
      expert_configs_[k]->min_data_in_leaf = config_->mixture_expert_min_data_in_leaf[k];
    }
    if (use_per_expert_min_gain_to_split) {
      expert_configs_[k]->min_gain_to_split = config_->mixture_expert_min_gain_to_split[k];
    }
    if (use_per_expert_extra_trees) {
      expert_configs_[k]->extra_trees = (config_->mixture_expert_extra_trees[k] != 0);
    }

    experts_.emplace_back(new GBDT());
    Log::Debug("MixtureGBDT::Init - initializing expert %d with seed %d, max_depth=%d, num_leaves=%d, min_data=%d, min_gain=%.4f, extra_trees=%d",
               k, expert_configs_[k]->seed, expert_configs_[k]->max_depth,
               expert_configs_[k]->num_leaves, expert_configs_[k]->min_data_in_leaf,
               expert_configs_[k]->min_gain_to_split, expert_configs_[k]->extra_trees ? 1 : 0);
    experts_[k]->Init(expert_configs_[k].get(), train_data_, nullptr, {});
    Log::Debug("MixtureGBDT::Init - expert %d initialized", k);
  }

  // Check smoothing modes
  use_markov_ = (config_->mixture_r_smoothing == "markov");
  use_momentum_ = (config_->mixture_r_smoothing == "momentum");

  // Initialize gate
  Log::Debug("MixtureGBDT::Init - creating gate");
  gate_.reset(new GBDT());
  Log::Debug("MixtureGBDT::Init - initializing gate");

  if (use_markov_) {
    Log::Info("MixtureGBDT: Markov mode enabled (lambda=%.2f). "
              "INFERENCE CONTRACT: standard Predict()/predict() returns "
              "un-smoothed routing — to match the routing used at training "
              "and validation, call Booster.predict_markov() / "
              "predict_regime_proba_markov() (Python) which sweep the "
              "Markov prior across the rows of the input. Without that, "
              "test-set metrics will silently disagree with val metrics "
              "selected during tuning.",
              config_->mixture_smoothing_lambda);
  } else if (use_momentum_) {
    Log::Info("MixtureGBDT: Momentum mode enabled (lambda=%.2f)",
              config_->mixture_smoothing_lambda);
  }

  // Warn when the legacy fixed-alpha E-step is enabled. With per-expert
  // variance estimation off, `score = log(π_k) − alpha·loss` makes alpha a
  // hyperparameter whose right value scales with the y-magnitude (Var(y)
  // for L2, |y| for L1), so the same alpha on (say) sp500 returns and a
  // synthetic-magnitude regression target produces wildly different
  // routing temperatures. Default behavior since PR #24 is variance
  // estimation on; users who explicitly turn it off should know the
  // alpha-tuning contract changes.
  if (!config_->mixture_estimate_variance) {
    Log::Warning(
        "MixtureGBDT: mixture_estimate_variance=false — falling back to the "
        "legacy `log(gate) − alpha * loss` E-step heuristic with fixed "
        "alpha=%g. alpha is a temperature on |residual|^p that depends on "
        "the y scale (alpha * loss = O(y_magnitude^p)), so the same alpha "
        "behaves very differently across datasets. Either keep the default "
        "(true) or tune mixture_e_step_alpha relative to Var(y) for L2 / "
        "E[|y − ymean|] for L1. ELBO logging is also disabled in this mode.",
        config_->mixture_e_step_alpha);
  }

  // Time-order guard for any mode whose responsibility / gate-proba update
  // shifts by row index. EMA / momentum / Markov smoothing all assume row i
  // is the temporal successor of row i-1. If the dataset is shuffled (which
  // is LightGBM's default for non-time-series problems and for any random
  // CV fold), these shifts blend unrelated samples and silently corrupt
  // routing. There is no reliable way to detect ordering from the in-memory
  // dataset, so we surface a loud warning instead.
  const bool order_dependent_smoothing =
      use_markov_ || use_momentum_ ||
      config_->mixture_r_smoothing == "ema";
  if (order_dependent_smoothing && config_->mixture_smoothing_lambda > 0.0) {
    Log::Warning(
        "MixtureGBDT: r_smoothing='%s' (lambda=%.2f) shifts responsibilities "
        "by row index — only valid if rows are in true temporal order. "
        "Random shuffling (default for many CV setups) will silently mix "
        "unrelated samples. Disable smoothing (lambda=0) for shuffled data.",
        config_->mixture_r_smoothing.c_str(),
        config_->mixture_smoothing_lambda);
  }
  gate_->Init(gate_config_.get(), train_data_, nullptr, {});
  Log::Debug("MixtureGBDT::Init - gate initialized");

  // Allocate buffers
  size_t nk = static_cast<size_t>(num_data_) * num_experts_;
  responsibilities_.resize(nk);
  expert_score_ptrs_.assign(num_experts_, nullptr);
  expert_pred_sm_.resize(nk);
  gate_proba_.resize(nk);
  // Bias-free routing prior used by E-step / ELBO / affinity. Initialized to
  // uniform 1/K so the very first EStep (if any happens before Forward) sees
  // a well-defined prior rather than zeros that would produce -inf log priors.
  gate_proba_no_bias_.assign(nk, 1.0 / num_experts_);
  yhat_.resize(num_data_);
  gradients_.resize(num_data_);
  hessians_.resize(num_data_);

  // Initialize expert bias for loss-free load balancing
  expert_bias_.resize(num_experts_, 0.0);

  // Initialize per-expert noise scale to the marginal residual variance.
  // Using the empirical variance of y as a proxy for the worst-case scale
  // ensures the first E-step does not divide by an absurdly small σ_k² for
  // experts that haven't yet predicted anything (all f_k start at 0).
  expert_variance_.resize(num_experts_, 1.0);
  if (config_->mixture_estimate_variance) {
    const label_t* init_labels = train_data_->metadata().label();
    if (init_labels != nullptr && num_data_ > 0) {
      double mean = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        mean += static_cast<double>(init_labels[i]);
      }
      mean /= num_data_;
      double var_or_scale = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double r = static_cast<double>(init_labels[i]) - mean;
        if (e_step_loss_type_ == "l1") {
          var_or_scale += std::fabs(r);  // Laplace b
        } else {
          var_or_scale += r * r;          // Gaussian σ²
        }
      }
      var_or_scale /= num_data_;
      var_or_scale = std::max(var_or_scale, kMixtureEpsilon);
      for (int k = 0; k < num_experts_; ++k) {
        expert_variance_[k] = var_or_scale;
      }
      Log::Info("MixtureGBDT: initial per-expert noise scale = %.4g (%s)",
                var_or_scale,
                e_step_loss_type_ == "l1" ? "Laplace b" : "Gaussian σ²");
    }
  }

  // Initialize expert load for auxiliary load balancing
  // Add small random perturbation to break initial symmetry
  expert_load_.resize(num_experts_);
  {
    std::mt19937 load_rng(config_->seed + 99999);
    std::uniform_real_distribution<double> noise_dist(-0.1, 0.1);
    double sum = 0.0;
    for (int k = 0; k < num_experts_; ++k) {
      expert_load_[k] = 1.0 / num_experts_ + noise_dist(load_rng);
      expert_load_[k] = std::max(expert_load_[k], 0.01);  // Ensure positive
      sum += expert_load_[k];
    }
    // Normalize to sum to 1
    for (int k = 0; k < num_experts_; ++k) {
      expert_load_[k] /= sum;
    }
  }

  // Initialize expert dropout RNG
  dropout_rng_.seed(config_->seed + 12345);  // Different seed from other RNGs
  dropout_dist_ = std::uniform_real_distribution<double>(0.0, 1.0);

  // Expert Choice Routing initialization
  use_expert_choice_ = (config_->mixture_routing_mode == "expert_choice");

  if (use_expert_choice_) {
    double capacity_ratio = static_cast<double>(num_data_) / num_experts_;
    expert_capacity_ = static_cast<int>(
        capacity_ratio * config_->mixture_expert_capacity_factor);
    expert_capacity_ = std::max(1, expert_capacity_);

    affinity_scores_.resize(nk);
    expert_selection_mask_.resize(nk);

    Log::Info("MixtureGBDT: Expert Choice Routing enabled "
              "(capacity=%d, factor=%.2f)",
              expert_capacity_, config_->mixture_expert_capacity_factor);
  }

  // Initialize early stopping parameters
  early_stopping_round_ = config_->early_stopping_round;
  early_stopping_min_delta_ = config_->early_stopping_min_delta;
  es_first_metric_only_ = config_->first_metric_only;

  InitResponsibilities();

  // Log temperature annealing config
  if (config_->mixture_gate_temperature_init != config_->mixture_gate_temperature_final) {
    Log::Info("MixtureGBDT: Gate temperature annealing enabled (init=%.2f, final=%.2f)",
              config_->mixture_gate_temperature_init, config_->mixture_gate_temperature_final);
  }

  Log::Info("MixtureGBDT: Initialization complete (smoothing=%s)",
            config_->mixture_r_smoothing.c_str());
}

double MixtureGBDT::ComputeTemperature(int moe_iter, int total_moe_iters) const {
  double t_init = config_->mixture_gate_temperature_init;
  double t_final = config_->mixture_gate_temperature_final;
  if (t_init == t_final) return t_init;  // No annealing

  // Exponential decay: T(t) = T_init * (T_final/T_init)^(t/T_total)
  double progress = std::min(1.0, static_cast<double>(moe_iter) / std::max(1, total_moe_iters));
  return t_init * std::pow(t_final / t_init, progress);
}

bool MixtureGBDT::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  if (gradients || hessians) {
    Log::Fatal("MixtureGBDT does not support custom objective gradients");
  }

  // === Update gate temperature ===
  {
    int moe_iter = iter_;
    const int total_moe_iters = config_->num_iterations;
    gate_temperature_ = ComputeTemperature(moe_iter, total_moe_iters);

    if (moe_iter % 10 == 0 &&
        config_->mixture_gate_temperature_init != config_->mixture_gate_temperature_final) {
      Log::Info("MixtureGBDT: Gate temperature = %.4f (moe_iter=%d/%d)",
                gate_temperature_, moe_iter, total_moe_iters);
    }
  }

  // Forward pass - compute expert predictions and gate probabilities.
  // Skipped when the end-of-iteration refresh below already computed the
  // identical state (forward_fresh_ is only set when temperature annealing
  // is off, so no input to Forward changed between there and here).
  if (!forward_fresh_) {
    Forward();
  }
  forward_fresh_ = false;

  // E-step: update responsibilities
  // Skip E-step for first few iterations to allow experts to differentiate
  // with the initial responsibilities. Without this, all experts start with
  // prediction=0, causing EStep to compute uniform responsibilities and
  // all experts train identically.
  const int warmup_iters = config_->mixture_warmup_iters;
  const int moe_iter = iter_;

  const bool past_warmup = (moe_iter >= warmup_iters);

  if (past_warmup) {
    if (use_expert_choice_) {
      EStepExpertChoice();
    } else {
      EStep();
    }

    // Apply time-series smoothing if enabled
    SmoothResponsibilities();

    // Compute the post-smoothing load once. It is both the prior used by the
    // next E-step's auxiliary penalty and the current load used by bias
    // balancing; scanning responsibilities separately for each consumer
    // doubled this O(N*K) pass when smoothing was disabled.
    UpdateExpertLoad();

    // Update expert bias for loss-free load balancing
    UpdateExpertBias();

    // M-step for the per-expert noise scale σ_k² (or Laplace b_k). This
    // closes the EM loop on the parameter that the legacy code held fixed
    // via the temperature hyperparameter `mixture_e_step_alpha`. With the
    // scale estimated from the data, the responsibility softmax becomes the
    // proper Bayesian posterior of the mixture model rather than a hand-
    // tuned reweighting of expert losses.
    UpdateExpertVariances();

    // v0.7 leaf-refit (issue #37). Rewrites leaf values of all existing
    // expert + gate trees against the freshly-updated r_ik before the next
    // tree is appended — restores the closed-form M-step on each tree's
    // existing partition structure, the actual EM-faithful update for
    // boosted-tree experts. ShouldRefit() encapsulates the warmup guard
    // and the trigger-mode dispatch (always / elbo / every_n). When refit
    // fires, Forward() is re-run so MStepExperts / MStepGate below see
    // the post-refit expert scores / gate_proba_.
    if (ShouldRefit()) {
      RefitExpertsAndGate();
      last_refit_moe_iter_ = moe_iter;  // start the elbo-trigger cooldown
      Forward();
    }
  }

  // M-step: update experts
  MStepExperts();

  // M-step: update gate (every iteration, including warmup).
  //
  // Earlier this skipped the gate during warmup on the theory that fitting
  // a frozen target (the EM-untouched r_init) would build trees that later
  // need "unlearning" once the E-step starts mutating r. In practice that
  // tradeoff was exactly backwards: r_init carries real structure (quantile
  // / kmeans / gmm partitioning of the data) and the gate sitting at uniform
  // softmax until iter == warmup_iters meant the first post-warmup E-step
  // used a *flat* prior π(x), throwing away the regime structure the init
  // had supplied. By the end of warmup_iters with this fix, the gate's
  // logits are ≈ log(r_init), so the first real E-step uses a meaningful
  // prior and the experts (already differentiated by warmup-time r-weighted
  // gradients) get a coherent routing signal. The "unlearning" cost is
  // bounded: trees built against r_init are still mostly correct under
  // small post-warmup updates because EM moves r incrementally from r_init.
  // (gate_type == "none" still skips entirely; it never trains a GBDT gate.)
  if (config_->mixture_gate_type == "gbdt") {
    MStepGate();
  } else if (config_->mixture_gate_type == "leaf_reuse") {
    MStepGateLeafReuse();
  }

  // ELBO / marginal log-likelihood diagnostic. EM with an exact M-step is
  // monotone non-decreasing in this quantity; here the M-step is
  // approximate (each expert / the gate adds one tree per iter), so
  // monotonicity is not guaranteed but should hold "most of the time".
  //
  // v0.8: ELBO is now computed every post-warmup iter (was every 10 in v0.7)
  // and pushed to elbo_history_, the sliding window read by ShouldRefit() in
  // "elbo" trigger mode. The 1-iter lag (trigger at iter t+1 reads ELBO from
  // iter t) is intentional — refit fires at the start of iter t+1, BEFORE
  // tree t+1 is built, modifying f_k against the freshly-detected drop or
  // plateau. Cost: one extra O(N·K) logsumexp per iter (~5–10% wall-time).
  //
  // Logging cadence is unchanged from v0.7 (every 10 iters past warmup +
  // first 5 iters) so console output looks the same to existing users. The
  // 5%-drop warning is a separate diagnostic from the trigger and stays
  // tied to the log cadence.
  if (config_->mixture_estimate_variance && moe_iter >= warmup_iters) {
    const double ll = ComputeMarginalLogLikelihood();

    // Push to sliding window, trim to mixture_elbo_window length.
    const int W = std::max(2, config_->mixture_elbo_window);
    elbo_history_.push_back(ll);
    while (static_cast<int>(elbo_history_.size()) > W) {
      elbo_history_.pop_front();
    }

    if (iter_ % 10 == 0 || iter_ < 5) {
      Log::Info("MixtureGBDT: iter=%d  marginal_log_lik=%.6f  (per_sample=%.6f)",
                iter_, ll,
                num_data_ > 0 ? ll / num_data_ : 0.0);

      // Monotonicity warning. Approximate M-step → small dips are normal,
      // but a drop bigger than 5% of |prev| is symptomatic of misalignment
      // between E-step and M-step — historically this has been a sign of:
      //   • bias-side regularizer fighting gate (pre PR #25)
      //   • diversity sign flip (pre PR #26)
      //   • dimension mismatch in scale estimation (pre quantile fix)
      //   • aggressive expert dropout decoupling experts from EM
      // This warning is independent of the v0.8 elbo trigger: the trigger
      // catches the *plateau* failure mode that this warning misses, and
      // this warning catches the *gross drop* that the trigger may also
      // catch (with a tighter threshold) but which the user should debug
      // regardless.
      const bool prev_finite = std::isfinite(prev_marginal_log_lik_) &&
                               prev_marginal_log_lik_ > -1e299;
      if (prev_finite && std::isfinite(ll)) {
        const double drop = prev_marginal_log_lik_ - ll;
        const double rel_scale = std::max(std::fabs(prev_marginal_log_lik_), 1.0);
        if (drop > 0.05 * rel_scale) {
          Log::Warning(
              "MixtureGBDT: marginal_log_lik dropped %.6f → %.6f "
              "(Δ=%.6f, %.1f%% of |prev|). Approximate M-step allows small "
              "dips; persistent / large drops mean E-step and M-step are "
              "optimizing inconsistent objectives. Suspect: high expert "
              "dropout, aggressive temperature "
              "annealing, or a recent code change to gradient/Hessian.",
              prev_marginal_log_lik_, ll, -drop,
              100.0 * drop / rel_scale);
        }
      }
      prev_marginal_log_lik_ = ll;
    }
  }

  // Refresh training-side buffers so yhat_ reflects the post-M-step model.
  // Without this, training metrics (GetEvalAt(0) / OutputMetric) were
  // evaluated on the START-of-iteration yhat_ while validation metrics used
  // the fresh post-M-step ForwardValid below — train and valid logs were
  // silently offset by one iteration. When annealing is off, the next
  // TrainOneIter reuses this Forward via forward_fresh_ so the per-iter
  // forward count is unchanged; with annealing on, the next iteration's
  // temperature differs and Forward must rerun there.
  Forward();
  forward_fresh_ = (config_->mixture_gate_temperature_init ==
                    config_->mixture_gate_temperature_final);

  ++iter_;

  // Update validation predictions
  for (size_t v = 0; v < valid_datas_.size(); ++v) {
    ForwardValid(static_cast<int>(v));
  }

  Log::Debug("MixtureGBDT::TrainOneIter - completed iteration %d", iter_);

  // Check if we should continue
  // For now, always continue
  return false;
}

void MixtureGBDT::Train(int snapshot_freq, const std::string& model_output_path) {
  auto start_time = std::chrono::steady_clock::now();
  bool is_finished = false;

  for (int iter = 0; iter < config_->num_iterations && !is_finished; ++iter) {
    is_finished = TrainOneIter(nullptr, nullptr);

    // Check early stopping if validation data exists
    if (!is_finished && !valid_datas_.empty()) {
      is_finished = EvalAndCheckEarlyStopping();
    }

    auto end_time = std::chrono::steady_clock::now();
    Log::Info("MixtureGBDT: %f seconds elapsed, finished iteration %d",
              std::chrono::duration<double, std::milli>(end_time - start_time).count() * 1e-3,
              iter + 1);

    if (snapshot_freq > 0 && (iter + 1) % snapshot_freq == 0) {
      std::string snapshot_out = model_output_path + ".snapshot_iter_" + std::to_string(iter + 1);
      SaveModelToFile(0, -1, 0, snapshot_out.c_str());
    }
  }
}

int MixtureGBDT::GetCurrentIteration() const {
  return iter_;
}

void MixtureGBDT::Checkpoint(int slot, bool restore) {
  if (!train_data_ || slot < 0) {
    Log::Fatal("MoE checkpoints require a training booster and a nonnegative slot");
  }
  if (!restore) {
    auto& best = checkpoints_[slot];
    best.iteration = iter_;
    best.temperature = gate_temperature_;
    best.bias = expert_bias_;
    best.variance = expert_variance_;
    // Append-only training needs just the round and O(K) gate state.
    // Refit and regrow can change both splits and values of earlier trees.
    if (config_->mixture_refit_leaves) {
      best.forests.clear();
      for (const auto& expert : experts_) best.forests.push_back(expert->CopyForest());
      best.forests.push_back(gate_->CopyForest());
    }
    return;
  }
  auto found = checkpoints_.find(slot);
  if (found == checkpoints_.end() || found->second.iteration > iter_) {
    Log::Fatal("No matching MoE early stopping checkpoint");
  }
  auto& best = found->second;
  if (best.iteration != iter_) {
    if (best.forests.empty()) {
      while (iter_ > best.iteration) RollbackOneIter();
    } else {
      for (int k = 0; k < num_experts_; ++k) {
        experts_[k]->RestoreForest(std::move(best.forests[k]));
      }
      gate_->RestoreForest(std::move(best.forests.back()));
      iter_ = best.iteration;
    }
    gate_temperature_ = best.temperature;
    expert_bias_ = std::move(best.bias);
    expert_variance_ = std::move(best.variance);
    Forward();
    for (size_t v = 0; v < valid_datas_.size(); ++v) ForwardValid(static_cast<int>(v));
    forward_fresh_ = false;
  }
  checkpoints_.clear();
}

void MixtureGBDT::RollbackOneIter() {
  if (iter_ > 0) {
    for (int k = 0; k < num_experts_; ++k) {
      experts_[k]->RollbackOneIter();
    }
    // The gate accumulates gate_iters_per_round_ GBDT iterations per MoE
    // iteration (MStepGate / MStepGateLeafReuse loop that many times), so
    // one MoE-iteration rollback must remove that many gate iterations.
    // Rolling back only one left the gate with g-1 extra tree blocks per
    // rolled-back iteration — early stopping then restored a routing that
    // never coexisted with the restored experts.
    for (int g = 0; g < gate_iters_per_round_; ++g) {
      gate_->RollbackOneIter();
    }
    --iter_;
    forward_fresh_ = false;  // buffers no longer match the model
  }
}

const double* MixtureGBDT::GetTrainingScore(int64_t* out_len) {
  *out_len = num_data_;
  return yhat_.data();
}

std::vector<double> MixtureGBDT::GetEvalAt(int data_idx) const {
  CHECK(data_idx >= 0 && data_idx <= static_cast<int>(valid_datas_.size()));
  std::vector<double> ret;

  if (data_idx == 0) {
    // Training data metrics
    for (const auto* metric : training_metrics_) {
      auto scores = metric->Eval(yhat_.data(), objective_function_);
      for (double score : scores) {
        ret.push_back(score);
      }
    }
  } else {
    // Validation data metrics
    int valid_idx = data_idx - 1;
    CHECK(valid_idx < static_cast<int>(valid_metrics_.size()));
    CHECK(valid_idx < static_cast<int>(yhat_valid_.size()));

    for (const auto* metric : valid_metrics_[valid_idx]) {
      auto scores = metric->Eval(yhat_valid_[valid_idx].data(), objective_function_);
      for (double score : scores) {
        ret.push_back(score);
      }
    }
  }
  return ret;
}

int64_t MixtureGBDT::GetNumPredictAt(int data_idx) const {
  if (data_idx == 0) {
    return num_data_;
  }
  int valid_idx = data_idx - 1;
  CHECK(valid_idx >= 0 && valid_idx < static_cast<int>(valid_datas_.size()));
  return valid_datas_[valid_idx]->num_data();
}

void MixtureGBDT::GetPredictAt(int data_idx, double* result, int64_t* out_len) {
  if (data_idx == 0) {
    std::copy(yhat_.begin(), yhat_.end(), result);
    *out_len = num_data_;
  } else {
    int valid_idx = data_idx - 1;
    CHECK(valid_idx >= 0 && valid_idx < static_cast<int>(yhat_valid_.size()));
    const auto& yhat = yhat_valid_[valid_idx];
    std::copy(yhat.begin(), yhat.end(), result);
    *out_len = static_cast<int64_t>(yhat.size());
  }
}

std::string MixtureGBDT::OutputMetric(int iter) {
  bool need_output = (iter % config_->metric_freq) == 0;
  std::string ret = "";
  std::stringstream msg_buf;
  std::vector<std::pair<size_t, size_t>> meet_early_stopping_pairs;

  // Print training metrics
  if (need_output) {
    for (const auto* metric : training_metrics_) {
      auto name = metric->GetName();
      auto scores = metric->Eval(yhat_.data(), objective_function_);
      for (size_t k = 0; k < name.size(); ++k) {
        Log::Info("Iteration:%d, training %s : %f", iter, name[k].c_str(), scores[k]);
        if (early_stopping_round_ > 0) {
          msg_buf << "Iteration:" << iter << ", training " << name[k] << " : " << scores[k] << '\n';
        }
      }
    }
  }

  int slot = 0;
  // Print and check validation metrics
  if (need_output || early_stopping_round_ > 0) {
    for (size_t i = 0; i < valid_metrics_.size(); ++i) {
      for (size_t j = 0; j < valid_metrics_[i].size(); ++j) {
        ++slot;
        auto scores = valid_metrics_[i][j]->Eval(yhat_valid_[i].data(), objective_function_);
        auto name = valid_metrics_[i][j]->GetName();

        for (size_t k = 0; k < name.size(); ++k) {
          std::stringstream tmp_buf;
          tmp_buf << "Iteration:" << iter << ", valid_" << (i + 1) << " " << name[k] << " : " << scores[k];
          if (need_output) {
            Log::Info(tmp_buf.str().c_str());
          }
          if (early_stopping_round_ > 0) {
            msg_buf << tmp_buf.str() << '\n';
          }
        }

        // Check early stopping
        if (es_first_metric_only_ && j > 0) {
          continue;
        }

        if (ret.empty() && early_stopping_round_ > 0 &&
            i < best_score_.size() && j < best_score_[i].size()) {
          double cur_score = valid_metrics_[i][j]->factor_to_bigger_better() * scores.back();
          if (cur_score - best_score_[i][j] > early_stopping_min_delta_) {
            // Found a better score
            best_score_[i][j] = cur_score;
            best_iter_[i][j] = iter;
            Checkpoint(slot, false);
            meet_early_stopping_pairs.emplace_back(i, j);
          } else if (iter - best_iter_[i][j] >= early_stopping_round_) {
            // No improvement for early_stopping_round_ iterations
            stopping_slot_ = slot;
            ret = best_msg_[i][j];
          }
        }
      }
    }
  }

  // Update best messages
  for (auto& pair : meet_early_stopping_pairs) {
    best_msg_[pair.first][pair.second] = msg_buf.str();
  }
  return ret;
}

bool MixtureGBDT::EvalAndCheckEarlyStopping() {
  std::string best_msg = OutputMetric(iter_);
  // Match Python's final-round rule when patience exceeds the remaining
  // training budget. The first monitored validation metric breaks ties.
  if (best_msg.empty() && iter_ == config_->num_iterations && checkpoints_.count(1)) {
    stopping_slot_ = 1;
    best_msg = best_msg_[0][0];
  }
  if (best_msg.empty()) return false;
  Log::Info("Early stopping at iteration %d, the best iteration round is %d",
            iter_, checkpoints_.at(stopping_slot_).iteration);
  Log::Info("Output of best iteration round:\n%s", best_msg.c_str());
  Checkpoint(stopping_slot_, true);
  return true;
}

void MixtureGBDT::GetResponsibilities(int64_t buffer_len, int64_t* out_len,
                                       double* out_data) const {
  // See header comment for the contract. Outside training (LoadModelFromString
  // path) num_data_ is 0 and responsibilities_ is empty — caller gets out_len=0
  // and an empty payload, which they can interpret as "no responsibilities to
  // snapshot here".
  *out_len = static_cast<int64_t>(responsibilities_.size());
  if (out_data == nullptr || buffer_len < *out_len || *out_len == 0) {
    return;  // size-query, undersized buffer, or nothing to copy
  }
  std::memcpy(out_data, responsibilities_.data(),
              static_cast<size_t>(*out_len) * sizeof(double));
}

void MixtureGBDT::PredictLeafIndex(const double* features, double* output) const {
  (void)features;
  (void)output;
  Log::Fatal("MixtureGBDT::PredictLeafIndex is not implemented");
}

void MixtureGBDT::PredictLeafIndexByMap(const std::unordered_map<int, double>& features,
                                        double* output) const {
  (void)features;
  (void)output;
  Log::Fatal("MixtureGBDT::PredictLeafIndexByMap is not implemented");
}

void MixtureGBDT::PredictContrib(const double* features, double* output) const {
  (void)features;
  (void)output;
  Log::Fatal("MixtureGBDT::PredictContrib (SHAP) is not implemented");
}

void MixtureGBDT::PredictContribByMap(const std::unordered_map<int, double>& features,
                                       std::vector<std::unordered_map<int, double>>* output) const {
  (void)features;
  (void)output;
  Log::Fatal("MixtureGBDT::PredictContribByMap is not implemented");
}

void MixtureGBDT::MergeFrom(const Boosting* other) {
  (void)other;
  Log::Fatal("MixtureGBDT::MergeFrom is not implemented");
}

void MixtureGBDT::ShuffleModels(int start_iter, int end_iter) {
  (void)start_iter;
  (void)end_iter;
  Log::Warning("MixtureGBDT::ShuffleModels is not supported");
}

void MixtureGBDT::ResetTrainingData(const Dataset* train_data,
                                    const ObjectiveFunction* objective_function,
                                    const std::vector<const Metric*>& training_metrics) {
  train_data_ = train_data;
  objective_function_ = objective_function;
  training_metrics_ = training_metrics;
  num_data_ = train_data_->num_data();

  for (int k = 0; k < num_experts_; ++k) {
    experts_[k]->ResetTrainingData(train_data_, nullptr, {});
  }
  gate_->ResetTrainingData(train_data_, nullptr, {});

  checkpoints_.clear();
  // Reallocate buffers
  size_t nk = static_cast<size_t>(num_data_) * num_experts_;
  responsibilities_.resize(nk);
  expert_score_ptrs_.assign(num_experts_, nullptr);
  expert_pred_sm_.resize(nk);
  gate_proba_.resize(nk);
  gate_proba_no_bias_.assign(nk, 1.0 / num_experts_);
  yhat_.resize(num_data_);
  gradients_.resize(num_data_);
  hessians_.resize(num_data_);

  // Reset expert bias for loss-free load balancing
  std::fill(expert_bias_.begin(), expert_bias_.end(), 0.0);

  // Monotonicity baseline is invalidated when retraining on new data.
  prev_marginal_log_lik_ = -1e300;
  elbo_history_.clear();
  last_refit_moe_iter_ = -1000000;
  forward_fresh_ = false;

  InitResponsibilities();
}

void MixtureGBDT::ResetConfig(const Config* config) {
  ValidateMixtureConfig(*config);
  if (config->mixture_num_experts != num_experts_ ||
      config->mixture_gate_iters_per_round != gate_iters_per_round_ ||
      config->mixture_gate_type != config_->mixture_gate_type ||
      config->mixture_routing_mode != config_->mixture_routing_mode ||
      config->mixture_r_smoothing != config_->mixture_r_smoothing ||
      config->mixture_refit_leaves != config_->mixture_refit_leaves) {
    Log::Fatal("Cannot change the mixture architecture during training");
  }
  config_ = std::unique_ptr<Config>(new Config(*config));
  // Mirror Init's leaf_reuse + refit incompatibility guard so a runtime
  // ResetConfig can't re-enable a known-broken combination silently.
  if (config_->mixture_refit_leaves && config_->mixture_gate_type == "leaf_reuse") {
    Log::Warning("MixtureGBDT: ResetConfig disabled mixture_refit_leaves due to "
                 "incompatible mixture_gate_type='leaf_reuse'. See Init for rationale.");
    config_->mixture_refit_leaves = false;
  }
  if (config_->mixture_regrow_oldest_trees &&
      config_->mixture_gate_type == "leaf_reuse") {
    Log::Warning("MixtureGBDT: ResetConfig disabled mixture_regrow_oldest_trees due to "
                 "incompatible mixture_gate_type='leaf_reuse'. See Init for rationale.");
    config_->mixture_regrow_oldest_trees = false;
  }
  gate_iters_per_round_ = std::max(1, config_->mixture_gate_iters_per_round);

  // Rebuild the derived expert / gate configs with the same transformations
  // Init applies, instead of handing experts the RAW user config. Passing
  // `config` straight through re-enabled per-expert bagging (which Init
  // disables deliberately — bagging_fraction<1 overwrites MStepExperts'
  // SetBaggingData restriction and reintroduces the degenerate-histogram
  // crash of issue #16) and wiped the per-expert symmetry-breaking seeds and
  // per-expert hyperparameter overrides. The gate conversely received the
  // STALE gate_config_, ignoring whatever the caller just changed.
  expert_config_ = std::unique_ptr<Config>(new Config(*config_));
  expert_config_->bagging_fraction = 1.0;
  expert_config_->bagging_freq = 0;
  expert_config_->pos_bagging_fraction = 1.0;
  expert_config_->neg_bagging_fraction = 1.0;
  if (expert_config_->use_quantized_grad) {
    expert_config_->quant_train_renew_leaf = true;
  }
  const bool per_max_depth = !config_->mixture_expert_max_depths.empty();
  const bool per_num_leaves = !config_->mixture_expert_num_leaves.empty();
  const bool per_min_data = !config_->mixture_expert_min_data_in_leaf.empty();
  const bool per_min_gain = !config_->mixture_expert_min_gain_to_split.empty();
  const bool per_extra_trees = !config_->mixture_expert_extra_trees.empty();
  for (int k = 0; k < num_experts_; ++k) {
    expert_configs_[k] = std::unique_ptr<Config>(new Config(*expert_config_));
    expert_configs_[k]->seed = config_->seed + k + 1;
    if (per_max_depth && k < static_cast<int>(config_->mixture_expert_max_depths.size())) {
      expert_configs_[k]->max_depth = config_->mixture_expert_max_depths[k];
    }
    if (per_num_leaves && k < static_cast<int>(config_->mixture_expert_num_leaves.size())) {
      expert_configs_[k]->num_leaves = config_->mixture_expert_num_leaves[k];
    }
    if (per_min_data && k < static_cast<int>(config_->mixture_expert_min_data_in_leaf.size())) {
      expert_configs_[k]->min_data_in_leaf = config_->mixture_expert_min_data_in_leaf[k];
    }
    if (per_min_gain && k < static_cast<int>(config_->mixture_expert_min_gain_to_split.size())) {
      expert_configs_[k]->min_gain_to_split = config_->mixture_expert_min_gain_to_split[k];
    }
    if (per_extra_trees && k < static_cast<int>(config_->mixture_expert_extra_trees.size())) {
      expert_configs_[k]->extra_trees = (config_->mixture_expert_extra_trees[k] != 0);
    }
    experts_[k]->ResetConfig(expert_configs_[k].get());
  }

  gate_config_ = std::unique_ptr<Config>(new Config(*config_));
  gate_config_->objective = "multiclass";
  gate_config_->num_class = num_experts_;
  gate_config_->max_depth = config_->mixture_gate_max_depth;
  gate_config_->num_leaves = config_->mixture_gate_num_leaves;
  gate_config_->learning_rate = config_->mixture_gate_learning_rate;
  gate_config_->lambda_l2 = config_->mixture_gate_lambda_l2;
  if (gate_config_->use_quantized_grad) {
    gate_config_->quant_train_renew_leaf = true;
  }
  gate_->ResetConfig(gate_config_.get());

  // Model state changed shape of derived params; force a fresh Forward.
  forward_fresh_ = false;
}

void MixtureGBDT::AddValidDataset(const Dataset* valid_data,
                                  const std::vector<const Metric*>& valid_metrics) {
  // Validate dataset alignment with training data
  if (!train_data_->CheckAlign(*valid_data)) {
    Log::Fatal("Cannot add validation data, since it has different bin mappers with training data");
  }

  // Store validation data and metrics
  valid_datas_.push_back(valid_data);
  valid_metrics_.push_back(valid_metrics);

  // Get validation data size
  data_size_t num_valid = valid_data->num_data();
  size_t nk_valid = static_cast<size_t>(num_valid) * num_experts_;

  // Allocate validation buffers for this dataset. Expert predictions are
  // consumed one expert at a time, so their scratch is N rather than N*K.
  expert_pred_valid_.emplace_back(num_valid, 0.0);
  gate_proba_valid_.emplace_back(nk_valid, 0.0);
  gate_raw_valid_.emplace_back(nk_valid, 0.0);
  yhat_valid_.emplace_back(num_valid, 0.0);

  // Add validation data to each expert and gate (they will manage their own ScoreUpdaters)
  for (int k = 0; k < num_experts_; ++k) {
    experts_[k]->AddValidDataset(valid_data, {});  // No metrics at expert level
  }
  gate_->AddValidDataset(valid_data, {});  // No metrics at gate level

  // Compute initial validation predictions if we have trained iterations
  if (iter_ > 0) {
    ForwardValid(static_cast<int>(valid_datas_.size()) - 1);
  }

  // Initialize early stopping tracking if enabled
  if (early_stopping_round_ > 0) {
    size_t num_metrics = valid_metrics.size();
    if (es_first_metric_only_) {
      num_metrics = std::min(num_metrics, static_cast<size_t>(1));
    }
    best_iter_.emplace_back(num_metrics, 0);
    best_score_.emplace_back(num_metrics, -std::numeric_limits<double>::infinity());
    best_msg_.emplace_back(num_metrics);
  }

  Log::Info("MixtureGBDT: Added validation dataset %d with %d samples",
            static_cast<int>(valid_datas_.size()), num_valid);
}

void MixtureGBDT::RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) {
  (void)tree_leaf_prediction;
  (void)nrow;
  (void)ncol;
  Log::Fatal("MixtureGBDT::RefitTree is not implemented");
}

std::string MixtureGBDT::DumpModel(int start_iteration, int num_iteration,
                                   int feature_importance_type) const {
  (void)start_iteration;
  (void)num_iteration;
  (void)feature_importance_type;
  Log::Fatal("MixtureGBDT::DumpModel is not implemented");
  return "{}";
}

std::string MixtureGBDT::ModelToIfElse(int num_iteration) const {
  (void)num_iteration;
  Log::Fatal("MixtureGBDT::ModelToIfElse is not implemented");
  return "";
}

bool MixtureGBDT::SaveModelToIfElse(int num_iteration, const char* filename) const {
  (void)num_iteration;
  (void)filename;
  Log::Fatal("MixtureGBDT::SaveModelToIfElse is not implemented");
  return false;
}

std::vector<double> MixtureGBDT::FeatureImportance(int num_iteration, int importance_type) const {
  // Sum importance across all experts
  std::vector<double> result(max_feature_idx_ + 1, 0.0);

  for (int k = 0; k < num_experts_; ++k) {
    auto expert_imp = experts_[k]->FeatureImportance(num_iteration, importance_type);
    for (size_t i = 0; i < expert_imp.size() && i < result.size(); ++i) {
      result[i] += expert_imp[i];
    }
  }

  return result;
}

double MixtureGBDT::GetUpperBoundValue() const {
  double max_val = -std::numeric_limits<double>::infinity();
  for (int k = 0; k < num_experts_; ++k) {
    max_val = std::max(max_val, experts_[k]->GetUpperBoundValue());
  }
  return max_val;
}

double MixtureGBDT::GetLowerBoundValue() const {
  double min_val = std::numeric_limits<double>::infinity();
  for (int k = 0; k < num_experts_; ++k) {
    min_val = std::min(min_val, experts_[k]->GetLowerBoundValue());
  }
  return min_val;
}

int MixtureGBDT::MaxFeatureIdx() const {
  return max_feature_idx_;
}

std::vector<std::string> MixtureGBDT::FeatureNames() const {
  return feature_names_;
}

int MixtureGBDT::LabelIdx() const {
  return label_idx_;
}

int64_t MixtureGBDT::TotalNumLeaves() const {
  auto component_leaves = [](const GBDT* model) {
    int64_t total = 0;
    for (int t = 0; t < model->NumberOfTotalModel(); ++t) {
      total += model->GetNumLeavesForTree(t);
    }
    return total;
  };

  int64_t total = gate_ ? component_leaves(gate_.get()) : 0;
  for (const auto& expert : experts_) {
    total += component_leaves(expert.get());
  }
  return total;
}

int MixtureGBDT::NumberOfTotalModel() const {
  // The CLI checks for a preloaded model before Init creates components.
  int total = gate_ ? gate_->NumberOfTotalModel() : 0;
  for (const auto& expert : experts_) total += expert->NumberOfTotalModel();
  return total;
}

int MixtureGBDT::NumModelPerIteration() const {
  // One tree per expert per iteration, plus gate trees
  return num_experts_ + (config_->mixture_gate_type == "none" ? 0 :
                         gate_iters_per_round_ * gate_->NumModelPerIteration());
}

int MixtureGBDT::NumberOfClasses() const {
  return 1;  // Regression output
}

bool MixtureGBDT::NeedAccuratePrediction() const {
  return true;
}

void MixtureGBDT::InitPredict(int start_iteration, int num_iteration, bool is_pred_contrib) {
  for (int k = 0; k < num_experts_; ++k) {
    experts_[k]->InitPredict(start_iteration, num_iteration, is_pred_contrib);
  }
  // Iteration ranges arrive in MoE units; the gate holds gate_iters_per_round_
  // GBDT iterations per MoE iteration (see SaveModelToString for the same
  // scaling and the failure mode without it).
  const int gate_start = (start_iteration > 0)
      ? start_iteration * gate_iters_per_round_ : start_iteration;
  const int gate_num = (num_iteration > 0)
      ? num_iteration * gate_iters_per_round_ : num_iteration;
  gate_->InitPredict(gate_start, gate_num, is_pred_contrib);
}

double MixtureGBDT::GetLeafValue(int tree_idx, int leaf_idx) const {
  (void)tree_idx;
  (void)leaf_idx;
  Log::Fatal("MixtureGBDT::GetLeafValue is not implemented for mixture models");
  return 0.0;  // Unreachable, but needed for compiler
}

void MixtureGBDT::SetLeafValue(int tree_idx, int leaf_idx, double val) {
  (void)tree_idx;
  (void)leaf_idx;
  (void)val;
  Log::Fatal("MixtureGBDT::SetLeafValue is not implemented for mixture models");
}

int MixtureGBDT::GetNumLeavesForTree(int tree_idx) const {
  (void)tree_idx;
  Log::Fatal("MixtureGBDT::GetNumLeavesForTree is not implemented for mixture models");
  return 0;
}

std::string MixtureGBDT::GetLoadedParam() const {
  Log::Debug("MixtureGBDT::GetLoadedParam called, loaded_parameter_=%s", loaded_parameter_.c_str());
  return loaded_parameter_;
}

std::string MixtureGBDT::ParserConfigStr() const {
  if (!experts_.empty()) {
    return experts_[0]->ParserConfigStr();
  }
  return "";
}

}  // namespace LightGBM
