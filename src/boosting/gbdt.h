/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef LIGHTGBM_SRC_BOOSTING_GBDT_H_
#define LIGHTGBM_SRC_BOOSTING_GBDT_H_

#include <LightGBM/boosting.h>
#include <LightGBM/objective_function.h>
#include <LightGBM/prediction_early_stop.h>
#include <LightGBM/cuda/vector_cudahost.h>
#include <LightGBM/utils/json11.h>
#include <LightGBM/utils/threading.h>
#include <LightGBM/sample_strategy.h>

#include <string>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuda/cuda_score_updater.hpp"
#include "score_updater.hpp"

namespace LightGBM {

using json11_internal_lightgbm::Json;

/*!
* \brief GBDT algorithm implementation. including Training, prediction, bagging.
*/
class GBDT : public GBDTBase {
 public:
  /*!
  * \brief Constructor
  */
  GBDT();

  /*!
  * \brief Destructor
  */
  ~GBDT();

  // Only needed for MoE refit, which changes previously trained trees.
  using Forest = std::vector<std::unique_ptr<Tree>>;
  Forest CopyForest() const;
  void RestoreForest(Forest forest);


  /*!
  * \brief Initialization logic
  * \param gbdt_config Config for boosting
  * \param train_data Training data
  * \param objective_function Training objective function
  * \param training_metrics Training metrics
  */
  void Init(const Config* gbdt_config, const Dataset* train_data,
            const ObjectiveFunction* objective_function,
            const std::vector<const Metric*>& training_metrics) override;

  /*!
  * \brief Traverse the tree of forced splits and check that all indices are less than the number of features.
  */
  void CheckForcedSplitFeatures();

  /*!
  * \brief Merge model from other boosting object. Will insert to the front of current boosting object
  * \param other
  */
  void MergeFrom(const Boosting* other) override {
    auto other_gbdt = reinterpret_cast<const GBDT*>(other);
    // tmp move to other vector
    auto original_models = std::move(models_);
    models_ = std::vector<std::unique_ptr<Tree>>();
    // push model from other first
    for (const auto& tree : other_gbdt->models_) {
      auto new_tree = std::unique_ptr<Tree>(new Tree(*(tree.get())));
      models_.push_back(std::move(new_tree));
    }
    num_init_iteration_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
    // push model in current object
    for (const auto& tree : original_models) {
      auto new_tree = std::unique_ptr<Tree>(new Tree(*(tree.get())));
      models_.push_back(std::move(new_tree));
    }
    num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  }

  /*!
   * \brief Sync score updaters with init iteration trees after MergeFrom.
   *
   * After MergeFrom, the merged trees are stored as init iterations but their
   * predictions are not reflected in train/valid score updaters. This method
   * adds the init tree predictions to all score updaters.
   */
  void SyncScoresFromMergedTrees() {
    if (!train_score_updater_ || num_init_iteration_ <= 0) return;
    for (int i = 0; i < num_init_iteration_; ++i) {
      for (int j = 0; j < num_tree_per_iteration_; ++j) {
        int idx = i * num_tree_per_iteration_ + j;
        if (idx < static_cast<int>(models_.size())) {
          train_score_updater_->AddScore(models_[idx].get(), j);
        }
      }
    }
    for (auto& score_updater : valid_score_updater_) {
      for (int i = 0; i < num_init_iteration_; ++i) {
        for (int j = 0; j < num_tree_per_iteration_; ++j) {
          int idx = i * num_tree_per_iteration_ + j;
          if (idx < static_cast<int>(models_.size())) {
            score_updater->AddScore(models_[idx].get(), j);
          }
        }
      }
    }
  }

  void ShuffleModels(int start_iter, int end_iter) override {
    int total_iter = static_cast<int>(models_.size()) / num_tree_per_iteration_;
    start_iter = std::max(0, start_iter);
    if (end_iter <= 0) {
      end_iter = total_iter;
    }
    end_iter = std::min(total_iter, end_iter);
    auto original_models = std::move(models_);
    std::vector<int> indices(total_iter);
    for (int i = 0; i < total_iter; ++i) {
      indices[i] = i;
    }
    Random tmp_rand(17);
    for (int i = start_iter; i < end_iter - 1; ++i) {
      int j = tmp_rand.NextShort(i + 1, end_iter);
      std::swap(indices[i], indices[j]);
    }
    models_ = std::vector<std::unique_ptr<Tree>>();
    for (int i = 0; i < total_iter; ++i) {
      for (int j = 0; j < num_tree_per_iteration_; ++j) {
        int tree_idx = indices[i] * num_tree_per_iteration_ + j;
        auto new_tree = std::unique_ptr<Tree>(new Tree(*(original_models[tree_idx].get())));
        models_.push_back(std::move(new_tree));
      }
    }
  }

  /*!
  * \brief Reset the training data
  * \param train_data New Training data
  * \param objective_function Training objective function
  * \param training_metrics Training metrics
  */
  void ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
                         const std::vector<const Metric*>& training_metrics) override;

  /*!
  * \brief Reset Boosting Config
  * \param gbdt_config Config for boosting
  */
  void ResetConfig(const Config* gbdt_config) override;

  /*!
  * \brief Adding a validation dataset
  * \param valid_data Validation dataset
  * \param valid_metrics Metrics for validation dataset
  */
  void AddValidDataset(const Dataset* valid_data,
                       const std::vector<const Metric*>& valid_metrics) override;

  /*!
  * \brief Perform a full training procedure
  * \param snapshot_freq frequency of snapshot
  * \param model_output_path path of model file
  */
  void Train(int snapshot_freq, const std::string& model_output_path) override;

  void RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) override;

  /*!
  * \brief Refit leaf values of every existing tree against caller-supplied
  *        gradients / Hessians, without changing tree structure. Used by the
  *        LightGBM-MoE v0.7 leaf-refit path so the M-step can rewrite all
  *        accumulated trees' leaves to reflect the current responsibilities,
  *        instead of being stuck at the leaf values determined when each tree
  *        was first added.
  *
  * Differs from RefitTree in three ways:
  *   1. The caller supplies gradients/Hessians via a callback rather than
  *      relying on the stored objective_function_, so the mixture path can
  *      inject r-weighted gradients (or for the gate, the soft-CE form).
  *   2. The callback fires once per "iteration" (which produces
  *      num_tree_per_iteration_ trees — i.e. K trees for a multiclass gate),
  *      mirroring RefitTree's per-iter Boosting() cadence so per-iter softmax
  *      coupling stays correct.
  *   3. Leaf values are mutated in place via Tree::SetLeafOutput; the per-tree
  *      score-updater reconciliation uses a mutate-AddScore-restore pattern
  *      (matching RollbackOneIter) so train_score_updater_ and all
  *      valid_score_updater_ stay consistent.
  *
  * \param recompute_grad_hess Callback invoked once per outer iteration,
  *        receives (grad_buf, hess_buf) of size num_tree_per_iteration_*num_data_
  *        in class-major layout (grad[tree_id*num_data + i]). The callback may
  *        read GetTrainingScore() to compute gradients against the current
  *        cumulative score (which is updated as earlier iters' refitted trees
  *        are written back).
  * \param l2_reg Additional L2 in the leaf Newton denominator (typically the
  *        config's mixture_refit_l2_reg).
  * \param refit_decay Blend factor in [0, 1]. final_v = decay * old_v + (1-decay) * fit_v.
  *        0.0 (full replace) is the default; raising stabilizes when E/M are out of sync.
  */
  virtual void RefitLeavesByGradients(
      std::function<void(score_t* grad_buf, score_t* hess_buf)> recompute_grad_hess,
      double l2_reg,
      double refit_decay);

  /*!
   * \brief v0.8 partition re-grow. Drops the iter-`s_iter` tree(s) and rebuilds
   *        them via `tree_learner_->Train()` against gradients/hessians supplied
   *        by the callback.
   *
   * Where RefitLeavesByGradients only rewrites leaf VALUES with each tree's
   * split structure frozen, this method discards the splits at iter `s_iter`
   * and lets the tree learner pick fresh splits for the current gradient
   * landscape. This is block coordinate ascent on the (split, leaf) pair
   * — one step closer to a free-parameter EM M-step within the GBDT-MoE
   * framework. See docs/v0.8/partition_regrow_design.md §2-3 for the math.
   *
   * Mechanics:
   *   1. Zero train_score_updater_ and all valid_score_updater_, then replay
   *      iters [0, s_iter) so the score reflects f^{(s_iter-1)} (the backbone
   *      with iter s_iter's tree(s) removed)
   *   2. Invoke `recompute_grad_hess(g_buf, h_buf)` once. Buffers are sized
   *      `num_tree_per_iteration_ * num_data_` in class-major layout, matching
   *      RefitLeavesByGradients. The callback may read GetTrainingScore() to
   *      compute gradients against the backbone (the score is at f^{(s_iter-1)}
   *      at this point).
   *   3. For each tree_id in [0, num_tree_per_iteration_):
   *        - tree_learner_->Train(g, h, is_first_tree=false) → new Tree*
   *        - Apply Tree::Shrinkage(shrinkage_rate_) (matches gbdt.cpp:581)
   *        - Replace models_[s_iter * K + tree_id] (in-place unique_ptr swap)
   *        - AddScore(tree_learner_.get(), new_tree, tree_id) on all updaters
   *   4. Replay iters (s_iter, T) so the score reflects the new full ensemble
   *
   * Bagging: forced to full-data inside this call (`SetBaggingData` with all
   * indices 0..num_data_-1) so the regrown tree sees every sample weighted
   * by `r`, not whatever hard partition MStepExperts last set. The next
   * MStepExperts call will reset bagging to its expected state.
   *
   * No-op when models_ has fewer than `(s_iter+1)` iters or when num_data_<=0.
   *
   * \param s_iter Iteration index of the tree(s) to regrow. For multiclass
   *        boosters (num_tree_per_iteration_>1, e.g. K-class softmax gate),
   *        all K trees at this iter are rebuilt as a unit (their softmax
   *        coupling makes per-class regrow ill-defined).
   * \param recompute_grad_hess Callback invoked exactly once after the score
   *        updaters are at f^{(s_iter-1)}; writes per-class g/h buffers.
   * \param l2_reg Reserved for future symmetry with RefitLeavesByGradients;
   *        currently the tree learner uses its own config-driven lambda.
   */
  virtual void RegrowTreeAt(
      int s_iter,
      std::function<void(score_t* grad_buf, score_t* hess_buf)> recompute_grad_hess,
      double l2_reg);

  /*!
   * \brief v0.8 partition re-grow, delete-mode variant. Removes iter-`s_iter`
   *        tree(s) entirely. Subsequent iters shift down by one;
   *        num_tree_per_iteration_ trees disappear from `models_`.
   *
   * Provided primarily as an ablation against RegrowTreeAt's `replace` mode:
   * isolates the effect of "current-r partition" from "preserved capacity".
   * In normal use prefer RegrowTreeAt — capacity loss generally hurts.
   *
   * Mechanics:
   *   1. Zero score updaters, replay iters [0, s_iter)
   *   2. `models_.erase` the K trees at slot `s_iter * K`
   *   3. Replay the remaining (now-shifted) iters
   *
   * No-op when models_ has fewer than `(s_iter+1)` iters.
   */
  virtual void DeleteTreeAt(int s_iter);

  /*!
  * \brief Training logic
  * \param gradients nullptr for using default objective, otherwise use self-defined boosting
  * \param hessians nullptr for using default objective, otherwise use self-defined boosting
  * \return True if cannot train any more
  */
  bool TrainOneIter(const score_t* gradients, const score_t* hessians) override;

  /*!
   * \brief Restrict the next tree building to a subset of samples.
   *
   * When bagging is disabled (bagging_fraction=1.0, the default), calling this
   * before TrainOneIter makes the tree learner build histograms only for the
   * specified sample indices. Score updates still cover all samples.
   *
   * The "score updates cover all samples" half of that contract is why
   * moe_score_complement_ exists: UpdateScore's fast path adds the new
   * tree's contribution via the tree learner, which only reaches samples
   * inside the learner's data partition, and the out-of-bag branch is dead
   * when bagging is off (bag_data_cnt == num_data). Before the v0.8.1 audit
   * fix, every sample OUTSIDE the subset silently kept a stale training
   * score forever — under MoE hard M-step (the default) the E-step then
   * computed responsibilities from frozen expert predictions for every
   * non-assigned sample, and training metrics diverged from predict().
   * We record the complement here and UpdateScore adds each new tree's
   * output for those rows explicitly.
   *
   * \param used_indices Array of sample indices to train on
   * \param num_used Number of indices
   */
  void SetBaggingData(const data_size_t* used_indices, data_size_t num_used) {
    tree_learner_->SetBaggingData(nullptr, used_indices, num_used);
    moe_score_complement_.clear();
    if (used_indices != nullptr && num_used < num_data_) {
      if (static_cast<data_size_t>(moe_used_mark_.size()) != num_data_) {
        moe_used_mark_.resize(num_data_);
      }
      std::fill(moe_used_mark_.begin(), moe_used_mark_.end(), 0);
      for (data_size_t i = 0; i < num_used; ++i) {
        moe_used_mark_[used_indices[i]] = 1;
      }
      moe_score_complement_.reserve(num_data_ - num_used);
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!moe_used_mark_[i]) {
          moe_score_complement_.push_back(i);
        }
      }
    }
  }

  /*!
  * \brief Rollback one iteration
  */
  void RollbackOneIter() override;

  /*!
  * \brief Get current iteration
  */
  int GetCurrentIteration() const override { return static_cast<int>(models_.size()) / num_tree_per_iteration_; }

  /*!
  * \brief Get parameters as a JSON string
  */
  std::string GetLoadedParam() const override {
    if (loaded_parameter_.empty()) {
      return std::string("{}");
    }
    const auto param_types = Config::ParameterTypes();
    const auto lines = Common::Split(loaded_parameter_.c_str(), "\n");
    bool first = true;
    std::stringstream str_buf;
    str_buf << "{";
    for (const auto& line : lines) {
      const auto pair = Common::Split(line.c_str(), ":");
      if (pair[1] == " ]")
        continue;
      const auto param = pair[0].substr(1);
      const auto value_str = pair[1].substr(1, pair[1].size() - 2);
      auto iter = param_types.find(param);
      if (iter == param_types.end()) {
        Log::Warning("Ignoring unrecognized parameter '%s' found in model string.", param.c_str());
        continue;
      }
      std::string param_type = iter->second;
      if (first) {
        first = false;
        str_buf << "\"";
      } else {
        str_buf << ",\"";
      }
      str_buf << param << "\": ";
      if (param_type == "string") {
        str_buf << "\"" << value_str << "\"";
      } else if (param_type == "int") {
        int value;
        Common::Atoi(value_str.c_str(), &value);
        str_buf << value;
      } else if (param_type == "double") {
        double value;
        Common::Atof(value_str.c_str(), &value);
        str_buf << value;
      } else if (param_type == "bool") {
        bool value = value_str == "1";
        str_buf << std::boolalpha << value;
      } else if (param_type.substr(0, 6) == "vector") {
        str_buf << "[";
        if (param_type.substr(7, 6) == "string") {
          const auto parts = Common::Split(value_str.c_str(), ",");
          str_buf << "\"" << Common::Join(parts, "\",\"") << "\"";
        } else {
          str_buf << value_str;
        }
        str_buf << "]";
      }
    }
    str_buf << "}";
    return str_buf.str();
  }

  /*!
  * \brief Can use early stopping for prediction or not
  * \return True if cannot use early stopping for prediction
  */
  bool NeedAccuratePrediction() const override {
    if (objective_function_ == nullptr) {
      return true;
    } else {
      return objective_function_->NeedAccuratePrediction();
    }
  }

  /*!
  * \brief Get evaluation result at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \return evaluation result
  */
  std::vector<double> GetEvalAt(int data_idx) const override;

  /*!
  * \brief Get current training score
  * \param out_len length of returned score
  * \return training score
  */
  const double* GetTrainingScore(int64_t* out_len) override;

  /*!
  * \brief Get size of prediction at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \return The size of prediction
  */
  int64_t GetNumPredictAt(int data_idx) const override {
    CHECK(data_idx >= 0 && data_idx <= static_cast<int>(valid_score_updater_.size()));
    data_size_t num_data = train_data_->num_data();
    if (data_idx > 0) {
      num_data = valid_score_updater_[data_idx - 1]->num_data();
    }
    return static_cast<int64_t>(num_data) * num_class_;
  }

  /*!
  * \brief Get prediction result at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \param result used to store prediction result, should allocate memory before call this function
  * \param out_len length of returned score
  */
  void GetPredictAt(int data_idx, double* out_result, int64_t* out_len) override;

  /*!
  * \brief Get number of prediction for one data
  * \param start_iteration Start index of the iteration to predict
  * \param num_iteration number of used iterations
  * \param is_pred_leaf True if predicting leaf index
  * \param is_pred_contrib True if predicting feature contribution
  * \return number of prediction
  */
  inline int NumPredictOneRow(int start_iteration, int num_iteration, bool is_pred_leaf, bool is_pred_contrib) const override {
    int num_pred_in_one_row = num_class_;
    if (is_pred_leaf) {
      int max_iteration = GetCurrentIteration();
      start_iteration = std::max(start_iteration, 0);
      start_iteration = std::min(start_iteration, max_iteration);
      if (num_iteration > 0) {
        num_pred_in_one_row *= static_cast<int>(std::min(max_iteration - start_iteration, num_iteration));
      } else {
        num_pred_in_one_row *= (max_iteration - start_iteration);
      }
    } else if (is_pred_contrib) {
      num_pred_in_one_row = num_tree_per_iteration_ * (max_feature_idx_ + 2);  // +1 for 0-based indexing, +1 for baseline
    }
    return num_pred_in_one_row;
  }

  void PredictRaw(const double* features, double* output,
                  const PredictionEarlyStopInstance* earlyStop) const override;

  void PredictRawByMap(const std::unordered_map<int, double>& features, double* output,
                       const PredictionEarlyStopInstance* early_stop) const override;

  void Predict(const double* features, double* output,
               const PredictionEarlyStopInstance* earlyStop) const override;

  void PredictByMap(const std::unordered_map<int, double>& features, double* output,
                    const PredictionEarlyStopInstance* early_stop) const override;

  void PredictLeafIndex(const double* features, double* output) const override;

  void PredictLeafIndexByMap(const std::unordered_map<int, double>& features, double* output) const override;

  void PredictContrib(const double* features, double* output) const override;

  void PredictContribByMap(const std::unordered_map<int, double>& features,
                           std::vector<std::unordered_map<int, double>>* output) const override;

  /*!
  * \brief Dump model to json format string
  * \param start_iteration The model will be saved start from
  * \param num_iteration Number of iterations that want to dump, -1 means dump all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \return Json format string of model
  */
  std::string DumpModel(int start_iteration, int num_iteration,
                        int feature_importance_type) const override;

  /*!
  * \brief Translate model to if-else statement
  * \param num_iteration Number of iterations that want to translate, -1 means translate all
  * \return if-else format codes of model
  */
  std::string ModelToIfElse(int num_iteration) const override;

  /*!
  * \brief Translate model to if-else statement
  * \param num_iteration Number of iterations that want to translate, -1 means translate all
  * \param filename Filename that want to save to
  * \return is_finish Is training finished or not
  */
  bool SaveModelToIfElse(int num_iteration, const char* filename) const override;

  /*!
  * \brief Save model to file
  * \param start_iteration The model will be saved start from
  * \param num_iterations Number of model that want to save, -1 means save all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \param filename Filename that want to save to
  * \return is_finish Is training finished or not
  */
  bool SaveModelToFile(int start_iteration, int num_iterations,
                       int feature_importance_type,
                       const char* filename) const override;

  /*!
  * \brief Save model to string
  * \param start_iteration The model will be saved start from
  * \param num_iterations Number of model that want to save, -1 means save all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \return Non-empty string if succeeded
  */
  std::string SaveModelToString(int start_iteration, int num_iterations, int feature_importance_type) const override;

  /*!
  * \brief Restore from a serialized buffer
  */
  bool LoadModelFromString(const char* buffer, size_t len) override;

  /*!
  * \brief Calculate feature importances
  * \param num_iteration Number of model that want to use for feature importance, -1 means use all
  * \param importance_type: 0 for split, 1 for gain
  * \return vector of feature_importance
  */
  std::vector<double> FeatureImportance(int num_iteration, int importance_type) const override;

  /*!
  * \brief Calculate upper bound value
  * \return upper bound value
  */
  double GetUpperBoundValue() const override;

  /*!
  * \brief Calculate lower bound value
  * \return lower bound value
  */
  double GetLowerBoundValue() const override;

  /*!
  * \brief Get max feature index of this model
  * \return Max feature index of this model
  */
  inline int MaxFeatureIdx() const override { return max_feature_idx_; }

  /*!
  * \brief Get feature names of this model
  * \return Feature names of this model
  */
  inline std::vector<std::string> FeatureNames() const override { return feature_names_; }

  /*!
  * \brief Get index of label column
  * \return index of label column
  */
  inline int LabelIdx() const override { return label_idx_; }

  /*!
  * \brief Get number of weak sub-models
  * \return Number of weak sub-models
  */
  inline int NumberOfTotalModel() const override { return static_cast<int>(models_.size()); }

  /*!
   * \brief Get the most recently added tree (nullptr if no trees yet)
   */
  const Tree* GetLatestTree() const {
    return models_.empty() ? nullptr : models_.back().get();
  }

  /*!
  * \brief Get number of tree per iteration
  * \return number of tree per iteration
  */
  inline int NumModelPerIteration() const override { return num_tree_per_iteration_; }

  /*!
  * \brief Get number of classes
  * \return Number of classes
  */
  inline int NumberOfClasses() const override { return num_class_; }

  inline void InitPredict(int start_iteration, int num_iteration, bool is_pred_contrib) override {
    num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
    start_iteration = std::max(start_iteration, 0);
    start_iteration = std::min(start_iteration, num_iteration_for_pred_);
    if (num_iteration > 0) {
      num_iteration_for_pred_ = std::min(num_iteration, num_iteration_for_pred_ - start_iteration);
    } else {
      num_iteration_for_pred_ = num_iteration_for_pred_ - start_iteration;
    }
    start_iteration_for_pred_ = start_iteration;

    if (is_pred_contrib && !models_initialized_) {
      std::lock_guard<std::mutex> lock(instance_mutex_);
      if (models_initialized_)
        return;

      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int i = 0; i < static_cast<int>(models_.size()); ++i) {
        models_[i]->RecomputeMaxDepth();
      }

      models_initialized_ = true;
    }
  }

  inline double GetLeafValue(int tree_idx, int leaf_idx) const override {
    CHECK(tree_idx >= 0 && static_cast<size_t>(tree_idx) < models_.size());
    CHECK(leaf_idx >= 0 && leaf_idx < models_[tree_idx]->num_leaves());
    return models_[tree_idx]->LeafOutput(leaf_idx);
  }

  inline void SetLeafValue(int tree_idx, int leaf_idx, double val) override {
    CHECK(tree_idx >= 0 && static_cast<size_t>(tree_idx) < models_.size());
    CHECK(leaf_idx >= 0 && leaf_idx < models_[tree_idx]->num_leaves());
    models_[tree_idx]->SetLeafOutput(leaf_idx, val);
  }

  inline int GetNumLeavesForTree(int tree_idx) const override {
    CHECK(tree_idx >= 0 && static_cast<size_t>(tree_idx) < models_.size());
    return models_[tree_idx]->num_leaves();
  }

  /*!
  * \brief Get Type name of this boosting object
  */
  const char* SubModelName() const override { return "tree"; }

  bool IsLinear() const override { return linear_tree_; }

  inline std::string ParserConfigStr() const override {return parser_config_str_;}

 protected:
  virtual bool GetIsConstHessian(const ObjectiveFunction* objective_function) {
    if (objective_function != nullptr && !data_sample_strategy_->IsHessianChange()) {
      return objective_function->IsConstantHessian();
    } else {
      return false;
    }
  }
  /*!
  * \brief Print eval result and check early stopping
  */
  virtual bool EvalAndCheckEarlyStopping();

  /*!
  * \brief reset config for bagging
  */
  void ResetBaggingConfig(const Config* config, bool is_change_dataset);

  /*!
  * \brief calculate the objective function
  */
  virtual void Boosting();

  /*!
  * \brief updating score after tree was trained
  * \param tree Trained tree of this iteration
  * \param cur_tree_id Current tree for multiclass training
  */
  virtual void UpdateScore(const Tree* tree, const int cur_tree_id);

  /*!
  * \brief eval results for one metric

  */
  virtual std::vector<double> EvalOneMetric(const Metric* metric, const double* score, const data_size_t num_data) const;

  /*!
  * \brief Print metric result of current iteration
  * \param iter Current iteration
  * \return best_msg if met early_stopping
  */
  std::string OutputMetric(int iter);

  virtual double BoostFromAverage(int class_id, bool update_scorer);

  /*!
  * \brief Reset gradient buffers, must be called after sample strategy is reset
  */
  void ResetGradientBuffers();

  /*! \brief current iteration */
  int iter_;
  /*! \brief Pointer to training data */
  const Dataset* train_data_;
  /*! \brief Config of gbdt */
  std::unique_ptr<Config> config_;
  /*! \brief Tree learner, will use this class to learn trees */
  std::unique_ptr<TreeLearner> tree_learner_;
  /*! \brief Objective function */
  const ObjectiveFunction* objective_function_;
  /*! \brief Store and update training data's score */
  std::unique_ptr<ScoreUpdater> train_score_updater_;
  /*! \brief Metrics for training data */
  std::vector<const Metric*> training_metrics_;
  /*! \brief Store and update validation data's scores */
  std::vector<std::unique_ptr<ScoreUpdater>> valid_score_updater_;
  /*! \brief Metric for validation data */
  std::vector<std::vector<const Metric*>> valid_metrics_;
  /*! \brief Number of rounds for early stopping */
  int early_stopping_round_;
  /*! \brief Minimum improvement for early stopping */
  double early_stopping_min_delta_;
  /*! \brief Only use first metric for early stopping */
  bool es_first_metric_only_;
  /*! \brief Best iteration(s) for early stopping */
  std::vector<std::vector<int>> best_iter_;
  /*! \brief Best score(s) for early stopping */
  std::vector<std::vector<double>> best_score_;
  /*! \brief output message of best iteration */
  std::vector<std::vector<std::string>> best_msg_;
  /*! \brief Trained models(trees) */
  std::vector<std::unique_ptr<Tree>> models_;
  /*! \brief Max feature index of training data*/
  int max_feature_idx_;
  /*! \brief Parser config file content */
  std::string parser_config_str_ = "";
  /*! \brief Are the models initialized (passed RecomputeMaxDepth phase) */
  bool models_initialized_ = false;
  /*! \brief Mutex for exclusive models initialization */
  std::mutex instance_mutex_;

#ifdef USE_CUDA
  /*! \brief First order derivative of training data */
  std::vector<score_t, CHAllocator<score_t>> gradients_;
  /*! \brief Second order derivative of training data */
  std::vector<score_t, CHAllocator<score_t>> hessians_;
#else
  /*! \brief First order derivative of training data */
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> gradients_;
  /*! \brief Second order derivative of training data */
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> hessians_;
#endif
  /*! \brief Pointer to gradient vector, can be on CPU or GPU */
  score_t* gradients_pointer_;
  /*! \brief Pointer to hessian vector, can be on CPU or GPU */
  score_t* hessians_pointer_;
  /*! \brief Whether boosting is done on GPU, used for device_type=cuda */
  bool boosting_on_gpu_;
  #ifdef USE_CUDA
  /*! \brief Gradient vector on GPU */
  CUDAVector<score_t> cuda_gradients_;
  /*! \brief Hessian vector on GPU */
  CUDAVector<score_t> cuda_hessians_;
  /*! \brief Buffer for scores when boosting is on GPU but evaluation is not, used only with device_type=cuda */
  mutable std::vector<double> host_score_;
  /*! \brief Buffer for scores when boosting is not on GPU but evaluation is, used only with device_type=cuda */
  mutable CUDAVector<double> cuda_score_;
  #endif  // USE_CUDA

  /*! \brief Number of training data */
  data_size_t num_data_;
  /*! \brief Sparse-activation (MoE hard M-step) score-complement bookkeeping:
   *  samples excluded from the current SetBaggingData subset. UpdateScore
   *  adds each new tree's contribution for these rows so their training
   *  scores stay current (see SetBaggingData). Empty when no subset active. */
  std::vector<data_size_t> moe_score_complement_;
  /*! \brief Scratch mark buffer for building moe_score_complement_ */
  std::vector<uint8_t> moe_used_mark_;
  /*! \brief Number of trees per iterations */
  int num_tree_per_iteration_;
  /*! \brief Number of class */
  int num_class_;
  /*! \brief Index of label column */
  data_size_t label_idx_;
  /*! \brief number of used model */
  int num_iteration_for_pred_;
  /*! \brief Start iteration of used model */
  int start_iteration_for_pred_;
  /*! \brief Shrinkage rate for one iteration */
  double shrinkage_rate_;
  /*! \brief Number of loaded initial models */
  int num_init_iteration_;
  /*! \brief Feature names */
  std::vector<std::string> feature_names_;
  std::vector<std::string> feature_infos_;
  std::vector<bool> class_need_train_;
  bool is_constant_hessian_;
  std::unique_ptr<ObjectiveFunction> loaded_objective_;
  bool average_output_;
  bool need_re_bagging_;
  bool balanced_bagging_;
  std::string loaded_parameter_;
  std::vector<int8_t> monotone_constraints_;
  Json forced_splits_json_;
  bool linear_tree_;
  std::unique_ptr<SampleStrategy> data_sample_strategy_;
};

}  // namespace LightGBM
#endif   // LIGHTGBM_SRC_BOOSTING_GBDT_H_
