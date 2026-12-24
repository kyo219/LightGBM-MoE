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

// On wide data, keep every potential split axis but bound the number of
// response features whose slopes we test. A sign change can cancel the
// global slope, so also screen for correlation of squared deviations.
std::vector<int> ScreenEffects(const Dataset& data, const std::vector<int>& features) {
  constexpr size_t limit = 32;
  if (features.size() <= limit) return features;
  const auto* y = data.metadata().label();
  const auto* weights = data.metadata().weights();
  double mass = 0, mean_y = 0;
  for (data_size_t i = 0; i < data.num_data(); ++i) {
    const double w = weights ? weights[i] : 1.0;
    mass += w;
    mean_y += w * y[i];
  }
  mean_y /= mass;

  std::vector<std::pair<double, int>> ranked;
  for (int f : features) {
    std::unique_ptr<BinIterator> it(data.FeatureIterator(f));
    double mean_x = 0;
    for (data_size_t i = 0; i < data.num_data(); ++i) {
      mean_x += (weights ? static_cast<double>(weights[i]) : 1.0) * it->Get(i);
    }
    mean_x /= mass;
    it.reset(data.FeatureIterator(f));
    double xx = 0, yy = 0, xy = 0, xxxx = 0, yyyy = 0, xxyy = 0;
    for (data_size_t i = 0; i < data.num_data(); ++i) {
      const double w = weights ? weights[i] : 1.0;
      const double u = it->Get(i) - mean_x;
      const double v = y[i] - mean_y;
      xx += w * u * u;
      yy += w * v * v;
      xy += w * u * v;
      xxxx += w * u * u * u * u;
      yyyy += w * v * v * v * v;
      xxyy += w * u * u * v * v;
    }
    auto corr = [](double a, double b, double c) {
      return a > 0 && b > 0 ? std::abs(c) / std::sqrt(a * b) : 0.0;
    };
    const double score = std::max(corr(xx, yy, xy),
        corr(xxxx - xx * xx / mass, yyyy - yy * yy / mass, xxyy - xx * yy / mass));
    ranked.emplace_back(-score, f);
  }
  std::partial_sort(ranked.begin(), ranked.begin() + limit, ranked.end());
  std::vector<int> effects;
  for (size_t i = 0; i < limit; ++i) effects.push_back(ranked[i].second);
  return effects;
}

// Scan numeric feature pairs in bin space. Reuse a single histogram instead
// of materializing N x D x D interactions. Row lists remain in ascending
// order for sparse bin iterators.
SlopeSplit FindSlopeSplit(const Dataset& data, const std::vector<data_size_t>& rows,
                          const std::vector<int>& features, const std::vector<int>& effects,
                          int min_rows) {
  SlopeSplit best;
  if (rows.size() / 2 < static_cast<size_t>(min_rows)) return best;
  const auto* y = data.metadata().label();
  const auto* weights = data.metadata().weights();
  std::vector<uint32_t> bins(rows.size());
  for (int f : features) {
    std::unique_ptr<BinIterator> split(data.FeatureIterator(f));
    for (size_t i = 0; i < rows.size(); ++i) bins[i] = split->Get(rows[i]);
    std::vector<SlopeStats> hist(data.FeatureNumBin(f));
    for (int d : effects) {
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

bool InitByInteraction(const Dataset& data, int k, int min_rows, bool projected, bool screen,
                       std::vector<double>* r) {
  std::vector<int> features;
  for (int f = 0; f < data.num_features(); ++f) {
    const auto* mapper = data.FeatureBinMapper(f);
    if (mapper->bin_type() == NumericalBin && mapper->missing_type() == MissingType::None) {
      features.push_back(f);
    }
  }
  if (features.size() < 2) return false;
  const auto effects = screen ? ScreenEffects(data, features) : features;
  std::vector<std::vector<data_size_t>> groups(1);
  groups[0].resize(data.num_data());
  std::iota(groups[0].begin(), groups[0].end(), 0);
  auto find = [&](const std::vector<data_size_t>& rows) {
    auto split = FindSlopeSplit(data, rows, features, effects, min_rows);
    if (projected) RefineSlopeSplit(data, rows, features, min_rows, &split);
    return split;
  };
  // Cache the best split per group. Only the two children need a rescan.
  std::vector<SlopeSplit> candidates(1);
  for (int next = 1; next < k; ++next) {
    candidates.back() = find(groups.back());
    const auto it = std::max_element(candidates.begin(), candidates.end(),
        [](const SlopeSplit& a, const SlopeSplit& b) { return a.gain < b.gain; });
    if (it->feature < 0) {
      if (groups.size() == 1) return false;
      Log::Warning("Found %d supported partitions for K=%d. Sharing each partition "
                   "among experts without splitting by row index.", static_cast<int>(groups.size()), k);
      break;
    }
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
  const int count = static_cast<int>(groups.size());
  for (int j = 0; j < count; ++j) {
    const int copies = 1 + (k - 1 - j) / count;
    for (auto row : groups[j]) {
      for (int expert = j; expert < k; expert += count) {
        (*r)[static_cast<size_t>(row) * k + expert] = 1.0 / copies;
      }
    }
  }
  return true;
}

}  // namespace

void MixtureGBDT::InitResponsibilities() {
  std::string init = config_->mixture_init;
  if (init == "auto") {
    int numeric = 0;
    for (int f = 0; f < train_data_->num_features(); ++f) {
      const auto* mapper = train_data_->FeatureBinMapper(f);
      if (mapper->bin_type() == NumericalBin && mapper->missing_type() == MissingType::None) ++numeric;
    }
    init = numeric >= 2 ? "projected_interaction" : "kmeans_features";
  }
  const bool projected = init == "projected_interaction";
  if (projected || init == "interaction") {
    if (!InitByInteraction(*train_data_, num_experts_, std::max(2, config_->min_data_in_leaf),
                           projected, config_->mixture_init == "auto", &responsibilities_)) {
      Log::Warning("No supported interaction split. Starting with equal responsibilities.");
      std::fill(responsibilities_.begin(), responsibilities_.end(), 1.0 / num_experts_);
    }
    return;
  }
  InitByClustering(init != "kmeans_features", init == "gmm");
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
                                             data_size_t N, const label_t* weights) {
  CompactBinMatrix<BinT> m;
  m.num_features = train_data->num_features();
  m.D = m.num_features + (include_label ? 1 : 0);
  m.bins.resize(static_cast<size_t>(N) * m.num_features);
  if (include_label) m.label.resize(N);

  const int num_threads = OMP_NUM_THREADS();
  const double mass = weights ? std::accumulate(weights, weights + N, 0.0) : N;
  m.mean.assign(m.D, 0.0);
  // Sparse BinIterator::Get advances mutable cursor state. Parallelize by
  // feature so each iterator remains private and rows are visited in order.
  #pragma omp parallel for num_threads(num_threads) schedule(static)
  for (int f = 0; f < m.num_features; ++f) {
    std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
    double sum = 0.0;
    for (data_size_t i = 0; i < N; ++i) {
      const BinT value = static_cast<BinT>(iter->Get(i));
      m.bins[static_cast<size_t>(i) * m.num_features + f] = value;
      sum += (weights ? weights[i] : 1.0) * static_cast<double>(value);
    }
    m.mean[f] = sum / mass;
  }

  if (include_label) {
    double label_sum = 0.0;
    #pragma omp parallel for num_threads(num_threads) schedule(static) reduction(+:label_sum)
    for (data_size_t i = 0; i < N; ++i) {
      const double value = static_cast<double>(labels[i]);
      m.label[i] = value;
      label_sum += (weights ? weights[i] : 1.0) * value;
    }
    m.mean[m.num_features] = label_sum / mass;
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
        local_ss[d] += (weights ? weights[i] : 1.0) * diff * diff;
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
    const double s = std::sqrt(stddev[d] / mass);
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
int KMeansImpl(const CompactBinMatrix<BinT>& x, int k, data_size_t n, uint32_t seed,
               const label_t* weights, double* responsibilities) {
  const int d = x.D;
  std::mt19937 rng(seed);
  std::vector<double> centers(static_cast<size_t>(k) * d);
  auto distance = [&](data_size_t i, int c) {
    double sum = 0;
    for (int f = 0; f < d; ++f) {
      const double diff = x.Get(i, f) - centers[static_cast<size_t>(c) * d + f];
      sum += diff * diff;
    }
    return sum;
  };

  // Weighted k-means++ seeding. Stop when all distinct inputs are covered.
  std::vector<double> probability(n, 1.0);
  if (weights) std::copy(weights, weights + n, probability.begin());
  int groups = 0;
  while (groups < k) {
    std::discrete_distribution<data_size_t> pick(probability.begin(), probability.end());
    const data_size_t row = pick(rng);
    const int c = groups++;
    for (int f = 0; f < d; ++f) centers[static_cast<size_t>(c) * d + f] = x.Get(row, f);
    if (groups == k) break;
    double total = 0;
    for (data_size_t i = 0; i < n; ++i) {
      // Subtract before scaling. A fused multiply-subtract against the
      // rounded center can otherwise give identical rows nonzero distance
      // and let k-means++ seed the same input more than once.
      double squared_distance = 0.0;
      for (int f = 0; f < d; ++f) {
        const double diff = (x.Raw(i, f) - x.Raw(row, f)) * x.inv_std[f];
        squared_distance += diff * diff;
      }
      const double mass = (weights ? weights[i] : 1.0) * squared_distance;
      probability[i] = c == 0 ? mass : std::min(probability[i], mass);
      total += probability[i];
    }
    if (total <= 0) break;
  }

  // Lloyd updates. Every row uses the nearest center, even if many other
  // rows already chose it. Empty clusters keep their previous center.
  std::vector<int> assignment(n, -1);
  std::vector<double> sums(centers.size()), mass(groups);
  for (int iter = 0; iter < 20; ++iter) {
    int changed = 0;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:changed)
    for (data_size_t i = 0; i < n; ++i) {
      int nearest = 0;
      double best = distance(i, 0);
      for (int c = 1; c < groups; ++c) {
        const double dist = distance(i, c);
        if (dist < best) {
          best = dist;
          nearest = c;
        }
      }
      changed += assignment[i] != nearest;
      assignment[i] = nearest;
    }
    if (!changed) break;
    std::fill(mass.begin(), mass.end(), 0);
    std::fill(sums.begin(), sums.end(), 0);
    for (data_size_t i = 0; i < n; ++i) {
      const int c = assignment[i];
      const double w = weights ? weights[i] : 1.0;
      mass[c] += w;
      for (int f = 0; f < d; ++f) sums[static_cast<size_t>(c) * d + f] += w * x.Get(i, f);
    }
    for (int c = 0; c < groups; ++c) {
      if (mass[c] == 0) continue;
      for (int f = 0; f < d; ++f) {
        const size_t idx = static_cast<size_t>(c) * d + f;
        centers[idx] = sums[idx] / mass[c];
      }
    }
  }

  // When K exceeds the number of distinct inputs, share an entire group
  // among redundant experts. Never split identical inputs by row number.
  std::fill_n(responsibilities, static_cast<size_t>(n) * k, 0.0);
  for (data_size_t i = 0; i < n; ++i) {
    const int group = assignment[i];
    const int copies = 1 + (k - 1 - group) / groups;
    for (int j = group; j < k; j += groups) {
      responsibilities[static_cast<size_t>(i) * k + j] = 1.0 / copies;
    }
  }
  return groups;
}

// Start from the actual cluster assignments. Estimate component sizes from
// those rows before computing the first posterior, including sample weights.
template <typename BinT>
void RefineGMM(const CompactBinMatrix<BinT>& X, int K, data_size_t N,
               const label_t* row_weights, double* gamma) {
  const int D = X.D;
  constexpr double min_variance = 1e-6;
  constexpr int max_iters = 30;
  std::vector<double> means(static_cast<size_t>(K) * D);
  std::vector<double> variances(static_cast<size_t>(K) * D);
  std::vector<double> weights(K);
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
          const double g = (row_weights ? row_weights[i] : 1.0) * gamma[static_cast<size_t>(i) * K + k];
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
      if (N_k[k] > 0) {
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
          const double g = (row_weights ? row_weights[i] : 1.0) * gamma[static_cast<size_t>(i) * K + k];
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
      if (N_k[k] > 0) {
        for (int d = 0; d < D; ++d) {
          new_variances[k * D + d] /= N_k[k];
          new_variances[k * D + d] = std::max(new_variances[k * D + d], min_variance);
        }
      }
    }

    const double total = std::accumulate(N_k.begin(), N_k.end(), 0.0);
    for (int k = 0; k < K; ++k) weights[k] = N_k[k] / total;

    // Check convergence (mean shift)
    double max_shift = 0.0;
    for (int k = 0; k < K; ++k) {
      for (int d = 0; d < D; ++d) {
        max_shift = std::max(max_shift, std::abs(new_means[k * D + d] - means[k * D + d]));
      }
    }

    means.swap(new_means);
    variances.swap(new_variances);

    for (int k = 0; k < K; ++k) {
      double base = weights[k] > 0 ? std::log(weights[k]) : -std::numeric_limits<double>::infinity();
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
          gamma[static_cast<size_t>(i) * K + k] = std::exp(log_prob[k] - max_log_prob);
          sum_exp += gamma[static_cast<size_t>(i) * K + k];
        }
        const double inv_sum = 1.0 / sum_exp;
        for (int k = 0; k < K; ++k) {
          gamma[static_cast<size_t>(i) * K + k] *= inv_sum;
        }
      }
    }

    if (iter > 0 && max_shift < 1e-6) {
      Log::Debug("MixtureGBDT: GMM converged at iteration %d", iter + 1);
      break;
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

void MixtureGBDT::InitByClustering(bool fit_gmm, bool include_label) {
  if (train_data_->num_features() == 0 && !include_label) {
    std::fill(responsibilities_.begin(), responsibilities_.end(), 1.0 / num_experts_);
    return;
  }
  const auto* weights = train_data_->metadata().weights();
  const auto* labels = train_data_->metadata().label();
  auto run = [&](auto bin) {
    auto x = BuildCompactBinMatrix<decltype(bin)>(train_data_, labels, include_label, num_data_, weights);
    const int groups = KMeansImpl(x, num_experts_, num_data_, config_->seed, weights, responsibilities_.data());
    if (fit_gmm && groups == num_experts_) {
      RefineGMM(x, num_experts_, num_data_, weights, responsibilities_.data());
    }
  };
  const int max_num_bin = MaxFeatureNumBin(train_data_);
  if (max_num_bin <= 256) {
    run(uint8_t{});
  } else if (max_num_bin <= 65536) {
    run(uint16_t{});
  } else {
    run(uint32_t{});
  }
}

}  // namespace LightGBM
