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
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace LightGBM {

namespace {

// Weighted least squares with a separate intercept on each side. The reduction
// in SSE when a common slope is replaced by two slopes is
// (bL - bR)^2 / (1/SxxL + 1/SxxR). A pure mean shift earns no slope gain.
struct SlopeStats {
  double w = 0, x = 0, y = 0, xx = 0, xy = 0;
  data_size_t count = 0;

  void Add(double z, double label, double weight) {
    if (weight <= 0) return;
    w += weight;
    x += weight * z;
    y += weight * label;
    xx += weight * z * z;
    xy += weight * z * label;
    ++count;
  }

  void Accumulate(const SlopeStats& b, int sign) {
    w += sign * b.w;
    x += sign * b.x;
    y += sign * b.y;
    xx += sign * b.xx;
    xy += sign * b.xy;
    count += sign * b.count;
  }

  double Gain(const SlopeStats& other, double* contrast = nullptr) const {
    if (w <= 0 || other.w <= 0) return 0;
    const double left = xx - x * x / w;
    const double right = other.xx - other.x * other.x / other.w;
    if (left <= 1e-12 * w || right <= 1e-12 * other.w) return 0;
    const double diff = (xy - x * y / w) / left -
                        (other.xy - other.x * other.y / other.w) / right;
    if (contrast) *contrast = diff;
    return diff * diff / (1.0 / left + 1.0 / right);
  }
};

struct SlopeSplit {
  double gain = 0;
  int feature = -1;
  uint32_t threshold = 0;
  int effect = -1;
  int second = -1;
  int direction = 0;
};

// Scan numeric feature pairs in bin space. Reuse a single histogram instead
// of materializing N x D x D interactions. Row lists remain in ascending
// order for sparse bin iterators.
SlopeSplit FindSlopeSplit(const Dataset& data, const std::vector<data_size_t>& rows,
                          const std::vector<int>& features, int min_rows) {
  SlopeSplit best;
  if (rows.size() / 2 < static_cast<size_t>(min_rows)) return best;
  const auto* y = data.metadata().label();
  const auto* weights = data.metadata().weights();
  std::vector<uint32_t> bins(rows.size());
  for (int f : features) {
    std::unique_ptr<BinIterator> split(data.FeatureIterator(f));
    for (size_t i = 0; i < rows.size(); ++i) bins[i] = split->Get(rows[i]);
    std::vector<SlopeStats> hist(data.FeatureNumBin(f));
    for (int d : features) {
      if (d == f) continue;
      std::fill(hist.begin(), hist.end(), SlopeStats{});
      std::unique_ptr<BinIterator> effect(data.FeatureIterator(d));
      for (size_t i = 0; i < rows.size(); ++i) {
        const auto row = rows[i];
        hist[bins[i]].Add(effect->Get(row), y[row], weights ? weights[row] : 1.0);
      }
      SlopeStats left, right;
      for (const auto& bin : hist) right.Accumulate(bin, 1);
      for (size_t b = 0; b + 1 < hist.size(); ++b) {
        left.Accumulate(hist[b], 1);
        right.Accumulate(hist[b], -1);
        if (left.count < min_rows || right.count < min_rows) continue;
        const double gain = left.Gain(right);
        if (gain > best.gain) {
          best.gain = gain;
          best.feature = f;
          best.effect = d;
          best.threshold = static_cast<uint32_t>(b);
        }
      }
    }
  }
  return best;
}

// Screen the primary axis and response feature once with FindSlopeSplit.
// Refine that pair only, so searching oblique boundaries stays quadratic
// in feature count. Coordinates use bin rank, independent of input units.
int RankBin(const Dataset& data, int feature, uint32_t bin) {
  return static_cast<int>(std::lround(255.0 * bin / std::max(1, data.FeatureNumBin(feature) - 1)));
}

int Project(int u, int v, int direction) {
  if (direction < 0) v = 255 - v;
  return std::abs(direction) == 1 ? u + v :
         std::abs(direction) == 2 ? 2 * u + v : u + 2 * v;
}

void RefineSlopeSplit(const Dataset& data, const std::vector<data_size_t>& rows,
                      const std::vector<int>& features, int min_rows, SlopeSplit* best) {
  if (best->feature < 0) return;
  const auto* y = data.metadata().label();
  const auto* weights = data.metadata().weights();
  std::vector<uint32_t> axis(rows.size()), effect(rows.size()), hash(rows.size(), 2166136261u);
  // Hash observed bin patterns so identical inputs stay together, regardless
  // of row order. No label or row number enters the fold assignment.
  for (int f : features) {
    std::unique_ptr<BinIterator> it(data.FeatureIterator(f));
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto bin = it->Get(rows[i]);
      hash[i] = (hash[i] ^ bin) * 16777619u;
      if (f == best->feature) axis[i] = bin;
      if (f == best->effect) effect[i] = bin;
    }
  }
  struct Folds { SlopeStats stats[2]; };
  best->gain = 0;
  auto scan = [&](int second, int direction, const std::vector<int>& v) {
    std::vector<Folds> hist(direction ? 766 : data.FeatureNumBin(best->feature));
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto row = rows[i];
      const auto bin = direction ? Project(RankBin(data, best->feature, axis[i]), v[i], direction) : axis[i];
      hist[bin].stats[hash[i] >> 31].Add(effect[i], y[row], weights ? weights[row] : 1.0);
    }
    Folds left, right;
    for (const auto& bin : hist) {
      for (int j = 0; j < 2; ++j) right.stats[j].Accumulate(bin.stats[j], 1);
    }
    for (size_t b = 0; b + 1 < hist.size(); ++b) {
      double contrast[2] = {}, gain[2] = {};
      for (int j = 0; j < 2; ++j) {
        auto& l = left.stats[j];
        auto& r = right.stats[j];
        l.Accumulate(hist[b].stats[j], 1);
        r.Accumulate(hist[b].stats[j], -1);
        if (std::min(l.count, r.count) >= std::max(2, (min_rows + 1) / 2)) {
          gain[j] = l.Gain(r, &contrast[j]);
        }
      }
      // A slope change estimated in one fold must reduce SSE in the
      // other. Relative to its optimal contrast d, using d' incurs
      // (d-d')^2 times the effective centered sum of squares.
      if (contrast[0] * contrast[1] <= 0) continue;
      double score = 0;
      for (int j = 0; j < 2; ++j) {
        const double diff = 1.0 - contrast[1 - j] / contrast[j];
        score += gain[j] * (1.0 - diff * diff);
      }
      if (score > best->gain) {
        best->gain = score;
        best->second = second;
        best->direction = direction;
        best->threshold = static_cast<uint32_t>(b);
      }
    }
  };
  std::vector<int> v(rows.size());
  scan(-1, 0, v);
  for (int f : features) {
    if (f == best->feature || f == best->effect) continue;
    std::unique_ptr<BinIterator> it(data.FeatureIterator(f));
    for (size_t i = 0; i < rows.size(); ++i) v[i] = RankBin(data, f, it->Get(rows[i]));
    for (int dir : {1, -1, 2, -2, 3, -3}) scan(f, dir, v);
  }
  // Even unrelated features yield a positive maximum when scanning many
  // thresholds. Require a gain above a search-size penalty. This is a
  // conservative heuristic, not a calibrated significance test.
  double mass = 0, mass2 = 0, mean = 0, total = 0;
  for (auto row : rows) {
    const double w = weights ? weights[row] : 1.0;
    if (w <= 0) continue;
    mass += w;
    mass2 += w * w;
    const double delta = y[row] - mean;
    mean += w * delta / mass;
    total += w * delta * (y[row] - mean);
  }
  const double effective_n = mass * mass / mass2;
  const double d = static_cast<double>(features.size());
  double thresholds = 6 * (d - 2) * 765;
  for (int f : features) thresholds += (d - 1) * (data.FeatureNumBin(f) - 1);
  if (best->gain <= 2 * std::log(std::max(2.0, thresholds)) * total / effective_n) {
    best->feature = -1;
    best->gain = 0;
  }
}

bool InitByInteraction(const Dataset& data, int k, int min_rows, bool projected,
                       std::vector<double>* r) {
  std::vector<int> features;
  for (int f = 0; f < data.num_features(); ++f) {
    const auto* mapper = data.FeatureBinMapper(f);
    if (mapper->bin_type() == NumericalBin && mapper->missing_type() == MissingType::None) {
      features.push_back(f);
    }
  }
  if (features.size() < 2) return false;
  std::vector<std::vector<data_size_t>> groups(1);
  groups[0].resize(data.num_data());
  std::iota(groups[0].begin(), groups[0].end(), 0);
  auto find = [&](const std::vector<data_size_t>& rows) {
    auto split = FindSlopeSplit(data, rows, features, min_rows);
    if (projected) RefineSlopeSplit(data, rows, features, min_rows, &split);
    return split;
  };
  // Cache the best split per group. Only the two children need a rescan.
  std::vector<SlopeSplit> candidates(1);
  for (int next = 1; next < k; ++next) {
    candidates.back() = find(groups.back());
    const auto it = std::max_element(candidates.begin(), candidates.end(),
        [](const SlopeSplit& a, const SlopeSplit& b) { return a.gain < b.gain; });
    if (it->feature < 0) return false;
    const size_t parent = it - candidates.begin();
    std::unique_ptr<BinIterator> split(data.FeatureIterator(it->feature));
    std::unique_ptr<BinIterator> second(it->second < 0 ? nullptr : data.FeatureIterator(it->second));
    std::vector<data_size_t> left, right;
    for (auto row : groups[parent]) {
      uint32_t bin = split->Get(row);
      if (second) {
        bin = Project(RankBin(data, it->feature, bin),
                      RankBin(data, it->second, second->Get(row)), it->direction);
      }
      (bin <= it->threshold ? left : right).push_back(row);
    }
    groups[parent] = std::move(left);
    groups.push_back(std::move(right));
    if (next + 1 < k) {
      candidates[parent] = find(groups[parent]);
      candidates.emplace_back();
    }
  }
  std::fill(r->begin(), r->end(), 0.0);
  for (int j = 0; j < k; ++j) {
    for (auto row : groups[j]) (*r)[static_cast<size_t>(row) * k + j] = 1.0;
  }
  return true;
}

}  // namespace

void MixtureGBDT::InitResponsibilities() {
  const bool projected = config_->mixture_init == "projected_interaction";
  if (projected || config_->mixture_init == "interaction") {
    if (config_->mixture_warmup_iters == 0) {
      Log::Fatal("Interaction initialization needs mixture_warmup_iters >= 1 "
                 "so the first E-step does not overwrite its partition");
    }
    if (InitByInteraction(*train_data_, num_experts_, std::max(2, config_->min_data_in_leaf),
                          projected, &responsibilities_)) {
      return;
    }
    if (projected) {
      // Keep K, but do not manufacture a partition from the row order.
      Log::Warning("No supported partition into %d groups. Starting all experts "
                   "with equal responsibilities.", num_experts_);
      std::fill(responsibilities_.begin(), responsibilities_.end(), 1.0 / num_experts_);
      return;
    }
    Log::Warning("Insufficient numeric slope splits for interaction init. Using uniform init.");
  }
  const label_t* labels = train_data_->metadata().label();

  if (config_->mixture_init == "quantile") {
    // Quantile-based initialization: assign samples to experts based on label quantiles
    // This breaks symmetry by giving each expert a different subset of data
    Log::Info("MixtureGBDT: Using quantile-based initialization");

    // Sort indices by label value
    std::vector<data_size_t> sorted_indices(num_data_);
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
    std::sort(sorted_indices.begin(), sorted_indices.end(),
              [labels](data_size_t a, data_size_t b) { return labels[a] < labels[b]; });

    // Assign to experts based on quantiles with soft boundaries
    const double base_r = 0.1 / num_experts_;  // Small base probability for all experts
    const double main_r = 1.0 - base_r * num_experts_;  // Main probability for assigned expert

    for (data_size_t rank = 0; rank < num_data_; ++rank) {
      data_size_t i = sorted_indices[rank];
      int assigned_expert = static_cast<int>(rank * num_experts_ / num_data_);
      if (assigned_expert >= num_experts_) assigned_expert = num_experts_ - 1;

      for (int k = 0; k < num_experts_; ++k) {
        if (k == assigned_expert) {
          responsibilities_[i * num_experts_ + k] = main_r + base_r;
        } else {
          responsibilities_[i * num_experts_ + k] = base_r;
        }
      }
    }
  } else if (config_->mixture_init == "random") {
    // Random initialization: randomly assign samples to experts
    Log::Info("MixtureGBDT: Using random initialization");

    std::mt19937 rng(config_->seed);
    std::uniform_int_distribution<int> dist(0, num_experts_ - 1);

    const double base_r = 0.1 / num_experts_;
    const double main_r = 1.0 - base_r * num_experts_;

    for (data_size_t i = 0; i < num_data_; ++i) {
      int assigned_expert = dist(rng);
      for (int k = 0; k < num_experts_; ++k) {
        if (k == assigned_expert) {
          responsibilities_[i * num_experts_ + k] = main_r + base_r;
        } else {
          responsibilities_[i * num_experts_ + k] = base_r;
        }
      }
    }
  } else if (config_->mixture_init == "balanced_kmeans") {
    // Balanced K-Means on (features, label). Each expert gets exactly N/K
    // samples. The label is concatenated as an extra dimension, which biases
    // clusters toward y-magnitude — useful when y is the strongest signal,
    // but does NOT discover regimes in X-space alone.
    Log::Info("MixtureGBDT: Using Balanced K-Means init on features + label");
    InitResponsibilitiesBalancedKMeans(labels, /*include_label=*/true);

  } else if (config_->mixture_init == "kmeans_features") {
    // Balanced K-Means on raw features only. Discovers regimes as regions
    // in X-space, independent of y-magnitude. Recommended for regime-
    // switching problems where the regime is a function of features
    // (e.g. macro indicators, market microstructure) rather than y itself.
    Log::Info("MixtureGBDT: Using Balanced K-Means init on features only "
              "(regime discovery in X-space)");
    InitResponsibilitiesBalancedKMeans(labels, /*include_label=*/false);

  } else if (config_->mixture_init == "gmm") {
    // GMM on (features, label). Soft responsibilities aligned with EM
    // theory (Jacobs 1991), but again y is included as a dim so y-magnitude
    // dominates the partition.
    Log::Info("MixtureGBDT: Using GMM init on features + label");
    InitResponsibilitiesGMM(labels, /*include_label=*/true);

  } else if (config_->mixture_init == "gmm_features") {
    // GMM on raw features only — the cleanest probabilistic regime-init
    // when regimes live in X-space.
    Log::Info("MixtureGBDT: Using GMM init on features only "
              "(regime discovery in X-space)");
    InitResponsibilitiesGMM(labels, /*include_label=*/false);

  } else if (config_->mixture_init == "tree_hierarchical") {
    // Tree-based hierarchical clustering initialization
    // Trains a deep decision tree, then clusters leaves by mean y
    // Reference: Similar to MoEfication's co-activation graph approach
    Log::Info("MixtureGBDT: Using tree-based hierarchical clustering initialization");

    InitResponsibilitiesTreeHierarchical(labels);

  } else {
    // Default: uniform initialization
    // All experts start with equal responsibility (1/K).
    // BreakUniformSymmetryIfNeeded perturbs this assignment by row index.
    Log::Info("MixtureGBDT: Using uniform initialization");

    const double uniform_r = 1.0 / num_experts_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] = uniform_r;
      }
    }
  }

  // After whichever scheme just ran, ensure r is not pathologically uniform
  // — that's an EM fixed point that empirically left the model frozen for
  // `mixture_init=uniform` even with hard_m_step / variance estimation /
  // diversity_lambda turned up (verified in examples/em_init_sensitivity.py).
  // The breaker is a no-op when r is already non-uniform.
  BreakUniformSymmetryIfNeeded();
}

namespace {

// Compact design matrix for the K-Means / GMM initializers.
//
// Feature values come from Dataset::FeatureIterator as bin indices, i.e.
// small integers bounded by FeatureNumBin(f). Materializing them as a dense
// N x D double matrix costs 8 bytes per element (~5.3 GB per fit at
// 177k rows x 3.7k features) and scales with the number of concurrent fits.
// Bin indices fit in 1-2 bytes and the z-score normalization only needs the
// per-dimension mean / std, so the matrix is stored in the narrowest integer
// type that fits and normalized on the fly: (v - mean[d]) * inv_std[d].
// The label column (when present) stays as a separate double vector (N x 8B).
template <typename BinT>
struct CompactBinMatrix {
  std::vector<BinT> bins;       // N x num_features, row-major bin indices
  std::vector<double> label;    // N label values when the label is a column
  std::vector<double> mean;     // D
  std::vector<double> inv_std;  // D
  int num_features = 0;
  int D = 0;

  inline double Raw(data_size_t i, int d) const {
    return d < num_features
               ? static_cast<double>(
                     bins[static_cast<size_t>(i) * num_features + d])
               : label[i];
  }
  inline double Get(data_size_t i, int d) const {
    return (Raw(i, d) - mean[d]) * inv_std[d];
  }
};

template <typename BinT>
CompactBinMatrix<BinT> BuildCompactBinMatrix(const Dataset* train_data,
                                             const label_t* labels,
                                             bool include_label,
                                             data_size_t N) {
  CompactBinMatrix<BinT> m;
  m.num_features = train_data->num_features();
  m.D = m.num_features + (include_label ? 1 : 0);
  m.bins.resize(static_cast<size_t>(N) * m.num_features);
  if (include_label) m.label.resize(N);

  const int num_threads = OMP_NUM_THREADS();
  m.mean.assign(m.D, 0.0);
  // Sparse BinIterator::RawGet advances mutable cursor state. Parallelize by
  // feature so each iterator remains private and rows are visited in order.
  #pragma omp parallel for num_threads(num_threads) schedule(static)
  for (int f = 0; f < m.num_features; ++f) {
    std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
    double sum = 0.0;
    for (data_size_t i = 0; i < N; ++i) {
      const BinT value = static_cast<BinT>(iter->RawGet(i));
      m.bins[static_cast<size_t>(i) * m.num_features + f] = value;
      sum += static_cast<double>(value);
    }
    m.mean[f] = sum / N;
  }

  if (include_label) {
    double label_sum = 0.0;
    #pragma omp parallel for num_threads(num_threads) schedule(static) reduction(+:label_sum)
    for (data_size_t i = 0; i < N; ++i) {
      const double value = static_cast<double>(labels[i]);
      m.label[i] = value;
      label_sum += value;
    }
    m.mean[m.num_features] = label_sum / N;
  }

  std::vector<double> thread_sum(
      static_cast<size_t>(num_threads) * m.D, 0.0);
  std::fill(thread_sum.begin(), thread_sum.end(), 0.0);
  #pragma omp parallel num_threads(num_threads)
  {
    const int tid = omp_get_thread_num();
    double* local_ss = thread_sum.data() + static_cast<size_t>(tid) * m.D;
    #pragma omp for schedule(static)
    for (data_size_t i = 0; i < N; ++i) {
      for (int d = 0; d < m.D; ++d) {
        const double diff = m.Raw(i, d) - m.mean[d];
        local_ss[d] += diff * diff;
      }
    }
  }
  std::vector<double> stddev(m.D, 0.0);
  for (int t = 0; t < num_threads; ++t) {
    for (int d = 0; d < m.D; ++d) {
      stddev[d] += thread_sum[static_cast<size_t>(t) * m.D + d];
    }
  }
  m.inv_std.assign(m.D, 1.0);
  for (int d = 0; d < m.D; ++d) {
    const double s = std::sqrt(stddev[d] / N);
    // Constant dimensions get scale 1 to avoid division by zero
    m.inv_std[d] = (s < 1e-10) ? 1.0 : 1.0 / s;
  }
  return m;
}

// Widest bin index the dataset uses decides the storage type.
inline int MaxFeatureNumBin(const Dataset* train_data) {
  int max_num_bin = 0;
  for (int f = 0; f < train_data->num_features(); ++f) {
    max_num_bin = std::max(max_num_bin, train_data->FeatureNumBin(f));
  }
  return max_num_bin;
}

template <typename BinT>
void BalancedKMeansImpl(const CompactBinMatrix<BinT>& X, int K,
                        data_size_t N, int max_iters, uint32_t seed,
                        int num_experts, double* responsibilities) {
  const int D = X.D;

  // Initialize centroids using K-means++
  std::vector<double> centroids(static_cast<size_t>(K) * D, 0.0);
  std::mt19937 rng(seed);

  // First centroid: random sample
  std::uniform_int_distribution<data_size_t> sample_dist(0, N - 1);
  data_size_t first_idx = sample_dist(rng);
  for (int d = 0; d < D; ++d) {
    centroids[0 * D + d] = X.Get(first_idx, d);
  }

  // Remaining centroids: K-means++ (proportional to squared distance)
  std::vector<double> min_dist_sq(N, std::numeric_limits<double>::max());
  for (int k = 1; k < K; ++k) {
    // Update minimum distances to existing centroids
    double total_dist = 0.0;
    for (data_size_t i = 0; i < N; ++i) {
      double dist_sq = 0.0;
      for (int d = 0; d < D; ++d) {
        double diff = X.Get(i, d) - centroids[(k - 1) * D + d];
        dist_sq += diff * diff;
      }
      min_dist_sq[i] = std::min(min_dist_sq[i], dist_sq);
      total_dist += min_dist_sq[i];
    }

    // Sample next centroid proportional to squared distance
    std::uniform_real_distribution<double> prob_dist(0.0, total_dist);
    double r = prob_dist(rng);
    double cumsum = 0.0;
    data_size_t next_idx = 0;
    for (data_size_t i = 0; i < N; ++i) {
      cumsum += min_dist_sq[i];
      if (cumsum >= r) {
        next_idx = i;
        break;
      }
    }
    for (int d = 0; d < D; ++d) {
      centroids[k * D + d] = X.Get(next_idx, d);
    }
  }

  // K-means iterations
  std::vector<int> assignments(N);
  std::vector<double> distances(static_cast<size_t>(N) * K);
  std::vector<data_size_t> cluster_sizes(K, 0);
  std::vector<data_size_t> cluster_capacity(K);
  std::vector<std::pair<double, data_size_t>> sample_order(N);
  std::vector<double> new_centroids(static_cast<size_t>(K) * D, 0.0);
  std::vector<int> counts(K, 0);

  const data_size_t base_size = N / K;
  const data_size_t remainder = N % K;
  for (int k = 0; k < K; ++k) {
    cluster_capacity[k] = base_size + (k < remainder ? 1 : 0);
  }

  for (int iter = 0; iter < max_iters; ++iter) {
    // Compute distances to all centroids
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < N; ++i) {
      for (int k = 0; k < K; ++k) {
        double dist_sq = 0.0;
        for (int d = 0; d < D; ++d) {
          double diff = X.Get(i, d) - centroids[k * D + d];
          dist_sq += diff * diff;
        }
        distances[i * K + k] = dist_sq;
      }
    }

    // Balanced assignment using greedy approach
    // Target: each cluster gets exactly N/K samples (with remainder distributed)
    std::fill(cluster_sizes.begin(), cluster_sizes.end(), 0);

    // Sort samples by their minimum distance to any centroid (greedy)
    for (data_size_t i = 0; i < N; ++i) {
      double min_d = distances[i * K];
      for (int k = 1; k < K; ++k) {
        min_d = std::min(min_d, distances[i * K + k]);
      }
      sample_order[i] = {min_d, i};
    }
    std::sort(sample_order.begin(), sample_order.end());

    // Assign samples (closest first)
    std::fill(assignments.begin(), assignments.end(), -1);
    for (const auto& [min_d, i] : sample_order) {
      // Find closest available cluster
      int best_k = -1;
      double best_dist = std::numeric_limits<double>::max();
      for (int k = 0; k < K; ++k) {
        if (cluster_sizes[k] < cluster_capacity[k] && distances[i * K + k] < best_dist) {
          best_dist = distances[i * K + k];
          best_k = k;
        }
      }
      if (best_k >= 0) {
        assignments[i] = best_k;
        cluster_sizes[best_k]++;
      }
    }

    // Handle any unassigned (shouldn't happen with proper capacity)
    for (data_size_t i = 0; i < N; ++i) {
      if (assignments[i] < 0) {
        // Find any cluster with room
        for (int k = 0; k < K; ++k) {
          if (cluster_sizes[k] < cluster_capacity[k]) {
            assignments[i] = k;
            cluster_sizes[k]++;
            break;
          }
        }
      }
    }

    // Update centroids
    std::fill(new_centroids.begin(), new_centroids.end(), 0.0);
    std::fill(counts.begin(), counts.end(), 0);

    for (data_size_t i = 0; i < N; ++i) {
      int k = assignments[i];
      for (int d = 0; d < D; ++d) {
        new_centroids[k * D + d] += X.Get(i, d);
      }
      counts[k]++;
    }

    for (int k = 0; k < K; ++k) {
      if (counts[k] > 0) {
        for (int d = 0; d < D; ++d) {
          new_centroids[k * D + d] /= counts[k];
        }
      }
    }

    // Check convergence
    double max_shift = 0.0;
    for (int k = 0; k < K; ++k) {
      for (int d = 0; d < D; ++d) {
        max_shift = std::max(max_shift,
                             std::abs(new_centroids[k * D + d] - centroids[k * D + d]));
      }
    }
    centroids.swap(new_centroids);

    if (max_shift < 1e-6) {
      Log::Debug("MixtureGBDT: Balanced K-Means converged at iteration %d", iter + 1);
      break;
    }
  }

  // Convert assignments to soft responsibilities
  const double base_r = 0.05 / K;  // Small base probability
  const double main_r = 1.0 - base_r * K;  // Main probability for assigned expert

  for (data_size_t i = 0; i < N; ++i) {
    int assigned_k = assignments[i];
    for (int k = 0; k < K; ++k) {
      if (k == assigned_k) {
        responsibilities[i * num_experts + k] = main_r + base_r;
      } else {
        responsibilities[i * num_experts + k] = base_r;
      }
    }
  }

  // Log cluster sizes for verification
  std::vector<int> final_counts(K, 0);
  for (data_size_t i = 0; i < N; ++i) {
    final_counts[assignments[i]]++;
  }
  std::string count_str;
  for (int k = 0; k < K; ++k) {
    count_str += std::to_string(final_counts[k]);
    if (k < K - 1) count_str += ", ";
  }
  Log::Info("MixtureGBDT: Balanced K-Means cluster sizes = [%s]", count_str.c_str());
}

template <typename BinT>
void GMMInitImpl(const CompactBinMatrix<BinT>& X, int K, data_size_t N,
                 int max_iters, double min_variance, int num_experts,
                 double* responsibilities) {
  const int D = X.D;

  // Initialize GMM parameters using quantile-based seeding
  // (sort by first feature or label, then place centroids at quantile positions)
  std::vector<double> means(static_cast<size_t>(K) * D);      // K x D
  std::vector<double> variances(static_cast<size_t>(K) * D);  // K x D (diagonal covariance)
  std::vector<double> weights(K, 1.0 / K);                    // Mixing coefficients

  // Sort indices by the last dimension (the label when include_label=true,
  // otherwise the last raw feature) purely for quantile seeding
  std::vector<data_size_t> sorted_idx(N);
  std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
  std::sort(sorted_idx.begin(), sorted_idx.end(),
            [&X, D](data_size_t a, data_size_t b) {
              return X.Get(a, D - 1) < X.Get(b, D - 1);
            });

  // Place initial means at quantile positions
  for (int k = 0; k < K; ++k) {
    data_size_t quantile_idx = sorted_idx[(k * N + N / 2) / K];
    for (int d = 0; d < D; ++d) {
      means[k * D + d] = X.Get(quantile_idx, d);
      variances[k * D + d] = 1.0;  // Initial variance = 1 (normalized data)
    }
  }

  // EM iterations
  std::vector<double> gamma(static_cast<size_t>(N) * K);  // Responsibilities
  const size_t kd = static_cast<size_t>(K) * D;
  const int num_threads = OMP_NUM_THREADS();
  std::vector<double> log_component(K, 0.0);
  std::vector<double> inv_two_var(kd, 0.0);
  std::vector<double> N_k(K, 0.0);
  std::vector<double> new_means(kd, 0.0);
  std::vector<double> new_variances(kd, 0.0);
  std::vector<double> thread_Nk(
      static_cast<size_t>(num_threads) * K, 0.0);
  std::vector<double> thread_moments(
      static_cast<size_t>(num_threads) * kd, 0.0);

  for (int iter = 0; iter < max_iters; ++iter) {
    for (int k = 0; k < K; ++k) {
      double base = std::log(weights[k] + 1e-300);
      for (int d = 0; d < D; ++d) {
        const size_t idx = static_cast<size_t>(k) * D + d;
        const double var_k = std::max(variances[idx], min_variance);
        base -= 0.5 * std::log(2.0 * M_PI * var_k);
        inv_two_var[idx] = 0.5 / var_k;
      }
      log_component[k] = base;
    }

    // E-step: compute responsibilities
    #pragma omp parallel num_threads(num_threads)
    {
      double log_prob_stack[64];
      std::vector<double> log_prob_heap;
      double* log_prob = log_prob_stack;
      if (K > 64) {
        log_prob_heap.resize(K);
        log_prob = log_prob_heap.data();
      }
      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < N; ++i) {
        double max_log_prob = -std::numeric_limits<double>::max();
        for (int k = 0; k < K; ++k) {
          double log_p = log_component[k];
          const size_t k_off = static_cast<size_t>(k) * D;
          for (int d = 0; d < D; ++d) {
            const double diff = X.Get(i, d) - means[k_off + d];
            log_p -= diff * diff * inv_two_var[k_off + d];
          }
          log_prob[k] = log_p;
          max_log_prob = std::max(max_log_prob, log_p);
        }

        double sum_exp = 0.0;
        for (int k = 0; k < K; ++k) {
          gamma[i * K + k] = std::exp(log_prob[k] - max_log_prob);
          sum_exp += gamma[i * K + k];
        }
        const double inv_sum = 1.0 / sum_exp;
        for (int k = 0; k < K; ++k) {
          gamma[i * K + k] *= inv_sum;
        }
      }
    }

    // M-step: update parameters
    std::fill(N_k.begin(), N_k.end(), 0.0);
    std::fill(new_means.begin(), new_means.end(), 0.0);
    std::fill(thread_Nk.begin(), thread_Nk.end(), 0.0);
    std::fill(thread_moments.begin(), thread_moments.end(), 0.0);

    // Compute new means
    #pragma omp parallel num_threads(num_threads)
    {
      const int tid = omp_get_thread_num();
      double* local_Nk = thread_Nk.data() + static_cast<size_t>(tid) * K;
      double* local_sum = thread_moments.data() + static_cast<size_t>(tid) * kd;
      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < N; ++i) {
        for (int k = 0; k < K; ++k) {
          const double g = gamma[i * K + k];
          local_Nk[k] += g;
          const size_t k_off = static_cast<size_t>(k) * D;
          for (int d = 0; d < D; ++d) {
            local_sum[k_off + d] += g * X.Get(i, d);
          }
        }
      }
    }
    for (int t = 0; t < num_threads; ++t) {
      const double* local_Nk = thread_Nk.data() + static_cast<size_t>(t) * K;
      const double* local_sum = thread_moments.data() + static_cast<size_t>(t) * kd;
      for (int k = 0; k < K; ++k) N_k[k] += local_Nk[k];
      for (size_t j = 0; j < kd; ++j) new_means[j] += local_sum[j];
    }
    for (int k = 0; k < K; ++k) {
      if (N_k[k] > 1e-10) {
        for (int d = 0; d < D; ++d) {
          new_means[k * D + d] /= N_k[k];
        }
      }
    }

    // Compute new variances
    std::fill(new_variances.begin(), new_variances.end(), 0.0);
    std::fill(thread_moments.begin(), thread_moments.end(), 0.0);
    #pragma omp parallel num_threads(num_threads)
    {
      const int tid = omp_get_thread_num();
      double* local_var = thread_moments.data() + static_cast<size_t>(tid) * kd;
      #pragma omp for schedule(static)
      for (data_size_t i = 0; i < N; ++i) {
        for (int k = 0; k < K; ++k) {
          const double g = gamma[i * K + k];
          const size_t k_off = static_cast<size_t>(k) * D;
          for (int d = 0; d < D; ++d) {
            const double diff = X.Get(i, d) - new_means[k_off + d];
            local_var[k_off + d] += g * diff * diff;
          }
        }
      }
    }
    for (int t = 0; t < num_threads; ++t) {
      const double* local_var = thread_moments.data() + static_cast<size_t>(t) * kd;
      for (size_t j = 0; j < kd; ++j) new_variances[j] += local_var[j];
    }
    for (int k = 0; k < K; ++k) {
      if (N_k[k] > 1e-10) {
        for (int d = 0; d < D; ++d) {
          new_variances[k * D + d] /= N_k[k];
          new_variances[k * D + d] = std::max(new_variances[k * D + d], min_variance);
        }
      }
    }

    // Update weights
    for (int k = 0; k < K; ++k) {
      weights[k] = N_k[k] / N;
      weights[k] = std::max(weights[k], 1e-10);  // Prevent zero weight
    }
    // Renormalize weights
    double weight_sum = 0.0;
    for (int k = 0; k < K; ++k) weight_sum += weights[k];
    for (int k = 0; k < K; ++k) weights[k] /= weight_sum;

    // Check convergence (mean shift)
    double max_shift = 0.0;
    for (int k = 0; k < K; ++k) {
      for (int d = 0; d < D; ++d) {
        max_shift = std::max(max_shift, std::abs(new_means[k * D + d] - means[k * D + d]));
      }
    }

    means.swap(new_means);
    variances.swap(new_variances);

    if (max_shift < 1e-6) {
      Log::Debug("MixtureGBDT: GMM converged at iteration %d", iter + 1);
      break;
    }
  }

  // Copy final responsibilities (gamma)
  // Note: GMM gives soft assignments naturally
  for (data_size_t i = 0; i < N; ++i) {
    for (int k = 0; k < K; ++k) {
      // Ensure minimum responsibility
      responsibilities[i * num_experts + k] = std::max(gamma[i * K + k], 0.01 / K);
    }
    // Renormalize
    double sum = 0.0;
    for (int k = 0; k < K; ++k) {
      sum += responsibilities[i * num_experts + k];
    }
    for (int k = 0; k < K; ++k) {
      responsibilities[i * num_experts + k] /= sum;
    }
  }

  // Log weight distribution
  std::string weight_str;
  for (int k = 0; k < K; ++k) {
    weight_str += std::to_string(weights[k]).substr(0, 5);
    if (k < K - 1) weight_str += ", ";
  }
  Log::Info("MixtureGBDT: GMM mixing weights = [%s]", weight_str.c_str());
}

}  // anonymous namespace

void MixtureGBDT::InitResponsibilitiesBalancedKMeans(const label_t* labels,
                                                     bool include_label) {
  // Balanced K-Means with optional label dimension.
  // Reference: MoEfication (ACL 2022) uses Balanced K-Means for expert assignment.
  //
  // Algorithm:
  // 1. Initialize centroids using K-means++
  // 2. Iterate: assign samples to nearest centroid
  // 3. Balance: ensure each cluster has exactly N/K samples (greedy)
  //
  // include_label=true:  cluster on (features + label) - biased toward y
  // include_label=false: cluster on features only - true regime discovery
  //
  // Feature values are read via Dataset::FeatureIterator, which returns the
  // *bin* index for each (feature, sample) pair. The previous implementation
  // used Dataset::raw_index(f), which is null whenever the dataset wasn't
  // created with keep_raw_data=true (the LightGBM default is false). With
  // raw features unavailable, the code emitted a warning and silently fell
  // back to labels-only clustering - the "K-means on features" mode was
  // never actually K-means on features for the typical user. Bin indices
  // are an int discretization of the continuous features (typically 256
  // bins), which is sufficient resolution for K-means seeding of K experts
  // and is available regardless of keep_raw_data. The z-score
  // normalization below absorbs the per-feature scale of the bins.

  const int K = num_experts_;
  const data_size_t N = num_data_;
  const int max_iters = 20;

  const int num_features = train_data_->num_features();
  const int D = num_features + (include_label ? 1 : 0);
  if (D == 0) {
    Log::Warning("MixtureGBDT: Cannot run Balanced K-Means with 0 dimensions, "
                 "falling back to uniform responsibilities");
    const double uniform_r = 1.0 / num_experts_;
    for (data_size_t i = 0; i < N; ++i) {
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] = uniform_r;
      }
    }
    return;
  }

  const uint32_t seed = static_cast<uint32_t>(config_->seed);
  const int max_num_bin = MaxFeatureNumBin(train_data_);
  if (max_num_bin <= 256) {
    BalancedKMeansImpl(
        BuildCompactBinMatrix<uint8_t>(train_data_, labels, include_label, N),
        K, N, max_iters, seed, num_experts_, responsibilities_.data());
  } else if (max_num_bin <= 65536) {
    BalancedKMeansImpl(
        BuildCompactBinMatrix<uint16_t>(train_data_, labels, include_label, N),
        K, N, max_iters, seed, num_experts_, responsibilities_.data());
  } else {
    BalancedKMeansImpl(
        BuildCompactBinMatrix<uint32_t>(train_data_, labels, include_label, N),
        K, N, max_iters, seed, num_experts_, responsibilities_.data());
  }
}

void MixtureGBDT::InitResponsibilitiesGMM(const label_t* labels,
                                          bool include_label) {
  // Gaussian Mixture Model initialization
  // Reference: Classical MoE (Jacobs et al., 1991)
  //
  // Algorithm:
  // 1. Initialize with quantile-seeded centroids
  // 2. EM iterations:
  //    E-step: compute posterior probabilities (responsibilities)
  //    M-step: update means, variances, mixing coefficients
  // 3. Final posteriors become the initial responsibilities
  //
  // Feature values are read via Dataset::FeatureIterator (bin indices), the
  // same fix used for InitResponsibilitiesBalancedKMeans - see that
  // function for the rationale on why raw_index() was wrong by default.

  const int K = num_experts_;
  const data_size_t N = num_data_;
  const int max_iters = 30;  // EM iterations
  const double min_variance = 1e-6;  // Prevent collapse

  const int num_features = train_data_->num_features();
  const int D = num_features + (include_label ? 1 : 0);
  if (D == 0) {
    Log::Warning("MixtureGBDT: Cannot run GMM with 0 dimensions, falling "
                 "back to uniform responsibilities");
    const double uniform_r = 1.0 / num_experts_;
    for (data_size_t i = 0; i < N; ++i) {
      for (int k = 0; k < num_experts_; ++k) {
        responsibilities_[i * num_experts_ + k] = uniform_r;
      }
    }
    return;
  }

  const int max_num_bin = MaxFeatureNumBin(train_data_);
  if (max_num_bin <= 256) {
    GMMInitImpl(
        BuildCompactBinMatrix<uint8_t>(train_data_, labels, include_label, N),
        K, N, max_iters, min_variance, num_experts_, responsibilities_.data());
  } else if (max_num_bin <= 65536) {
    GMMInitImpl(
        BuildCompactBinMatrix<uint16_t>(train_data_, labels, include_label, N),
        K, N, max_iters, min_variance, num_experts_, responsibilities_.data());
  } else {
    GMMInitImpl(
        BuildCompactBinMatrix<uint32_t>(train_data_, labels, include_label, N),
        K, N, max_iters, min_variance, num_experts_, responsibilities_.data());
  }
}


void MixtureGBDT::InitResponsibilitiesTreeHierarchical(const label_t* labels) {
  // Hierarchical clustering initialization based on label distribution
  //
  // Algorithm:
  // 1. Create fine-grained bins based on label values (like tree leaves)
  // 2. Compute mean y and count for each bin
  // 3. Build distance matrix between bins (|mean_y_i - mean_y_j|)
  // 4. Agglomerative hierarchical clustering (average linkage) to merge bins into K groups
  // 5. Assign samples to experts based on their bin's cluster
  //
  // This provides a principled way to partition the label space into K regions
  // that are as homogeneous as possible within each cluster.

  const int K = num_experts_;
  const data_size_t N = num_data_;

  // Step 1: Create fine-grained bins based on label values
  // Use more bins than experts for fine-grained initial partitioning
  const int num_bins = std::max(64, K * 16);

  // Sort samples by label to find bin boundaries
  std::vector<data_size_t> sorted_indices(N);
  std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
  std::sort(sorted_indices.begin(), sorted_indices.end(),
            [labels](data_size_t a, data_size_t b) { return labels[a] < labels[b]; });

  // Assign samples to bins (equal-frequency binning)
  std::vector<int> bin_assignment(N);
  std::vector<std::vector<data_size_t>> bin_samples(num_bins);
  std::vector<double> bin_mean_y(num_bins, 0.0);
  std::vector<int> bin_count(num_bins, 0);

  for (data_size_t rank = 0; rank < N; ++rank) {
    data_size_t i = sorted_indices[rank];
    int bin = static_cast<int>(static_cast<int64_t>(rank) * num_bins / N);
    if (bin >= num_bins) bin = num_bins - 1;
    bin_assignment[i] = bin;
    bin_samples[bin].push_back(i);
    bin_mean_y[bin] += labels[i];
    bin_count[bin]++;
  }

  // Compute mean y for each bin
  for (int b = 0; b < num_bins; ++b) {
    if (bin_count[b] > 0) {
      bin_mean_y[b] /= bin_count[b];
    }
  }

  Log::Info("MixtureGBDT: Created %d bins for hierarchical clustering", num_bins);

  // Step 2: Hierarchical clustering (agglomerative with average linkage)
  // We'll merge bins until we have K clusters

  if (num_bins <= K) {
    // If we have fewer bins than experts, assign each bin to a different expert
    Log::Warning("MixtureGBDT: Only %d bins, less than K=%d experts", num_bins, K);

    // Sort bins by mean y and distribute
    std::vector<std::pair<double, int>> bin_order;
    for (int b = 0; b < num_bins; ++b) {
      bin_order.push_back({bin_mean_y[b], b});
    }
    std::sort(bin_order.begin(), bin_order.end());

    std::vector<int> bin_to_expert(num_bins);
    for (size_t i = 0; i < bin_order.size(); ++i) {
      int expert = static_cast<int>(i * K / num_bins);
      if (expert >= K) expert = K - 1;
      bin_to_expert[bin_order[i].second] = expert;
    }

    // Assign responsibilities
    const double base_r = 0.05 / K;
    const double main_r = 1.0 - base_r * K;

    for (data_size_t i = 0; i < N; ++i) {
      int bin = bin_assignment[i];
      int assigned_expert = bin_to_expert[bin];
      for (int k = 0; k < K; ++k) {
        responsibilities_[i * num_experts_ + k] = (k == assigned_expert) ? main_r + base_r : base_r;
      }
    }
  } else {
    // Hierarchical clustering to merge bins into K clusters
    // Using agglomerative clustering with average linkage

    // Initialize: each bin is its own cluster
    // cluster_members[c] = list of bin indices in cluster c
    std::vector<std::vector<int>> cluster_members(num_bins);
    for (int b = 0; b < num_bins; ++b) {
      cluster_members[b].push_back(b);
    }

    // Compute initial cluster centroids (mean y of cluster)
    std::vector<double> cluster_centroid(num_bins);
    std::vector<int> cluster_weight(num_bins);  // Total sample count in cluster
    for (int b = 0; b < num_bins; ++b) {
      cluster_centroid[b] = bin_mean_y[b];
      cluster_weight[b] = bin_count[b];
    }

    // Track active clusters
    std::vector<bool> active(num_bins, true);
    int num_active = num_bins;

    // Merge until K clusters remain
    while (num_active > K) {
      // Find closest pair of clusters
      double min_dist = std::numeric_limits<double>::max();
      int merge_i = -1, merge_j = -1;

      for (int i = 0; i < num_bins; ++i) {
        if (!active[i]) continue;
        for (int j = i + 1; j < num_bins; ++j) {
          if (!active[j]) continue;

          // Distance = |centroid_i - centroid_j|
          double dist = std::abs(cluster_centroid[i] - cluster_centroid[j]);

          if (dist < min_dist) {
            min_dist = dist;
            merge_i = i;
            merge_j = j;
          }
        }
      }

      if (merge_i < 0 || merge_j < 0) break;

      // Merge cluster j into cluster i
      // Update centroid using weighted average
      double new_weight = cluster_weight[merge_i] + cluster_weight[merge_j];
      cluster_centroid[merge_i] = (cluster_centroid[merge_i] * cluster_weight[merge_i] +
                                    cluster_centroid[merge_j] * cluster_weight[merge_j]) / new_weight;
      cluster_weight[merge_i] = static_cast<int>(new_weight);

      // Move members from j to i
      for (int bin_idx : cluster_members[merge_j]) {
        cluster_members[merge_i].push_back(bin_idx);
      }
      cluster_members[merge_j].clear();

      // Deactivate cluster j
      active[merge_j] = false;
      num_active--;
    }

    // Create bin -> expert mapping
    std::vector<int> bin_to_expert(num_bins);
    int expert_idx = 0;

    // Sort clusters by centroid for consistent ordering
    std::vector<std::pair<double, int>> cluster_order;
    for (int i = 0; i < num_bins; ++i) {
      if (active[i]) {
        cluster_order.push_back({cluster_centroid[i], i});
      }
    }
    std::sort(cluster_order.begin(), cluster_order.end());

    for (const auto& [centroid, cluster_idx] : cluster_order) {
      for (int bin_local_idx : cluster_members[cluster_idx]) {
        bin_to_expert[bin_local_idx] = expert_idx;
      }
      expert_idx++;
    }

    // Assign responsibilities
    const double base_r = 0.05 / K;
    const double main_r = 1.0 - base_r * K;

    for (data_size_t i = 0; i < N; ++i) {
      int bin = bin_assignment[i];
      int assigned_expert = bin_to_expert[bin];
      for (int k = 0; k < K; ++k) {
        responsibilities_[i * num_experts_ + k] = (k == assigned_expert) ? main_r + base_r : base_r;
      }
    }

    // Log cluster sizes
    std::vector<int> expert_counts(K, 0);
    for (data_size_t i = 0; i < N; ++i) {
      int bin = bin_assignment[i];
      expert_counts[bin_to_expert[bin]]++;
    }

    std::string count_str;
    for (int k = 0; k < K; ++k) {
      count_str += std::to_string(expert_counts[k]);
      if (k < K - 1) count_str += ", ";
    }
    Log::Info("MixtureGBDT: Tree hierarchical cluster sizes = [%s]", count_str.c_str());
  }
}

void MixtureGBDT::BreakUniformSymmetryIfNeeded() {
  // Detect: every responsibility row is essentially uniform (within tol).
  // Catches `mixture_init=uniform` and any pathological init that happens to
  // land near uniform (rare but possible with degenerate features).
  const double uniform = 1.0 / num_experts_;
  const double tol = 1e-6;
  bool is_uniform = true;
  for (data_size_t i = 0; i < num_data_ && is_uniform; ++i) {
    for (int k = 0; k < num_experts_; ++k) {
      if (std::abs(responsibilities_[i * num_experts_ + k] - uniform) > tol) {
        is_uniform = false;
        break;
      }
    }
  }
  if (!is_uniform) return;

  // Inject a deterministic, expert-distinct, sample-varying perturbation.
  // Sinusoidal because it's bounded, smooth, and gives every (i, k) pair a
  // different displacement (no two experts collide on any sample). Magnitude
  // ε=0.05 is small enough to remain a valid stochastic distribution after
  // renormalization but large enough that downstream gradients see different
  // weights per expert — the only thing the EM fixed-point loop required.
  const double epsilon = 0.05;
  const double n_inv = 2.0 * M_PI / std::max<data_size_t>(num_data_, 1);
  for (data_size_t i = 0; i < num_data_; ++i) {
    double sum = 0.0;
    for (int k = 0; k < num_experts_; ++k) {
      const double phase = n_inv * static_cast<double>(i) * (k + 1);
      const double v = std::max(0.0, uniform + epsilon * std::sin(phase));
      responsibilities_[i * num_experts_ + k] = v;
      sum += v;
    }
    const double inv_sum = 1.0 / std::max(sum, kMixtureEpsilon);
    for (int k = 0; k < num_experts_; ++k) {
      responsibilities_[i * num_experts_ + k] *= inv_sum;
    }
  }
  Log::Info("MixtureGBDT: detected uniform r_init; applied deterministic "
            "symmetry-breaking perturbation (eps=%.2f). Without this, EM is "
            "stuck at the uniform fixed point — verified empirically in "
            "examples/em_init_sensitivity.py.",
            epsilon);
}

}  // namespace LightGBM
