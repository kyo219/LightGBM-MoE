#!/usr/bin/env python
# coding: utf-8
"""
Benchmark: Standard GBDT vs MoE GBDT

3つのデータセットで Standard GBDT と MoE GBDT を比較。
- RMSE比較
- Regime分離の確認（Gate機能）
- Expert予測差の確認
- 可視化

Usage:
    python examples/benchmark.py                    # Full benchmark (100 trials)
    python examples/benchmark.py --trials 10        # Quick test
"""

import argparse
import time
import warnings
from dataclasses import dataclass
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
import optuna
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

import lightgbm_moe as lgb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# =============================================================================
# Diverse Expert Role System
# =============================================================================
# Expert role templates - each defines parameter ranges in (depth, leaves, min_data) space
# Designed to cover different regions of the parameter space
EXPERT_ROLE_TEMPLATES = [
    {
        "name": "shallow_narrow",
        "description": "浅くて葉が少ない（単純なルール）",
        "max_depth": (3, 5),
        "num_leaves": (8, 40),
        "min_data_in_leaf": (60, 100),
    },
    {
        "name": "shallow_wide",
        "description": "浅いけど葉が多い（広く浅くカバー）",
        "max_depth": (3, 5),
        "num_leaves": (80, 128),
        "min_data_in_leaf": (5, 25),
    },
    {
        "name": "deep_narrow",
        "description": "深いけど葉が少ない（深い特化）",
        "max_depth": (10, 12),
        "num_leaves": (8, 40),
        "min_data_in_leaf": (50, 100),
    },
    {
        "name": "deep_wide",
        "description": "深くて葉も多い（複雑なパターン）",
        "max_depth": (9, 12),
        "num_leaves": (80, 128),
        "min_data_in_leaf": (5, 20),
    },
    {
        "name": "balanced",
        "description": "バランス型（中間）",
        "max_depth": (6, 8),
        "num_leaves": (40, 80),
        "min_data_in_leaf": (25, 55),
    },
    {
        "name": "medium_wide",
        "description": "中程度の深さで葉が多い",
        "max_depth": (6, 8),
        "num_leaves": (80, 128),
        "min_data_in_leaf": (10, 35),
    },
]


def _role_center_normalized(role: dict) -> tuple:
    """
    Compute normalized center of a role in (depth, leaves, min_data) space.
    All values normalized to [0, 1].
    """
    d = (role["max_depth"][0] + role["max_depth"][1]) / 2
    leaves = (role["num_leaves"][0] + role["num_leaves"][1]) / 2
    m = (role["min_data_in_leaf"][0] + role["min_data_in_leaf"][1]) / 2

    # Normalize to [0, 1]
    d_norm = (d - 3) / 9  # depth 3-12
    l_norm = (leaves - 8) / 120  # leaves 8-128
    m_norm = (m - 5) / 95  # min_data 5-100

    return (d_norm, l_norm, m_norm)


def select_diverse_roles(num_experts: int, roles: list = None) -> list:
    """
    Select num_experts roles that are maximally distant from each other.
    Uses greedy farthest-point sampling in normalized parameter space.

    Parameters
    ----------
    num_experts : int
        Number of experts (roles to select)
    roles : list, optional
        List of role templates. Defaults to EXPERT_ROLE_TEMPLATES.

    Returns
    -------
    list
        Selected role templates, ordered by selection.
    """
    if roles is None:
        roles = EXPERT_ROLE_TEMPLATES

    if num_experts > len(roles):
        raise ValueError(f"num_experts ({num_experts}) > available roles ({len(roles)})")

    centers = [_role_center_normalized(r) for r in roles]

    # Greedy farthest-point sampling
    # Start with the role closest to corner (0, 1, 1) = shallow_wide-like
    # This tends to give good coverage
    selected_indices = [1]  # shallow_wide as starting point

    while len(selected_indices) < num_experts:
        best_idx = -1
        best_min_dist = -1

        for i, c in enumerate(centers):
            if i in selected_indices:
                continue

            # Compute minimum squared distance to any selected role
            min_dist = min(sum((a - b) ** 2 for a, b in zip(c, centers[s], strict=True)) for s in selected_indices)

            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_idx = i

        selected_indices.append(best_idx)

    return [roles[i] for i in selected_indices]


def print_selected_roles(roles: list):
    """Print selected roles for debugging."""
    print("Selected Expert Roles:")
    for i, role in enumerate(roles):
        print(
            f"  E{i}: {role['name']} - depth={role['max_depth']}, "
            f"leaves={role['num_leaves']}, min_data={role['min_data_in_leaf']}"
        )


# =============================================================================
# Expert Collapse Early Stopping
# =============================================================================
def expert_collapse_stopper(
    X_sample: np.ndarray,
    check_every: int = 20,
    corr_threshold: float = 0.7,
    min_expert_ratio: float = 0.05,
    min_iters: int = 50,
    verbose: bool = False,
):
    """
    Expert collapseを検知したら学習を打ち切るcallback。

    Parameters
    ----------
    X_sample : np.ndarray
        チェック用のサンプルデータ（全データだと重いのでサブセット推奨）
    check_every : int
        何iteration毎にチェックするか
    corr_threshold : float
        Expert間の相関がこの値を超えたらcollapse判定（max pairwise）
    min_expert_ratio : float
        各Expertの最低利用率。これを下回るExpertがあればcollapse判定
    min_iters : int
        最低限このiteration数は回す（初期は相関高くなりがち）
    verbose : bool
        検知時にログを出力するか

    Returns
    -------
    callback : callable
        lgb.train()に渡すcallback関数
    """

    def callback(env):
        iteration = env.iteration

        # 最低限のiterationは回す & 定期チェック
        if iteration < min_iters or iteration % check_every != 0:
            return

        try:
            model = env.model

            # Expert予測を取得
            expert_preds = model.predict_expert_pred(X_sample)
            K = expert_preds.shape[1]

            # 1. Expert間の相関をチェック（max pairwise）
            max_corr = 0.0
            for i in range(K):
                for j in range(i + 1, K):
                    corr = abs(np.corrcoef(expert_preds[:, i], expert_preds[:, j])[0, 1])
                    max_corr = max(max_corr, corr)

            if max_corr > corr_threshold:
                if verbose:
                    print(f"[iter {iteration}] Expert collapse detected: max_corr={max_corr:.3f} > {corr_threshold}")
                raise lgb.EarlyStopException(iteration, [])

            # 2. Expert利用率をチェック（各Expertが最低min_expert_ratio以上）
            regime_pred = model.predict_regime(X_sample)
            n_samples = len(regime_pred)
            for k in range(K):
                expert_ratio = (regime_pred == k).sum() / n_samples
                if expert_ratio < min_expert_ratio:
                    if verbose:
                        print(
                            f"[iter {iteration}] Expert underutilization detected: "
                            f"Expert {k} ratio={expert_ratio:.1%} < {min_expert_ratio:.1%}"
                        )
                    raise lgb.EarlyStopException(iteration, [])

        except lgb.EarlyStopException:
            raise  # Re-raise early stop exception
        except Exception:
            # predict_expert_pred等が失敗した場合は無視（非MoEモデルなど）
            pass

    return callback


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class BenchmarkConfig:
    n_trials: int = 100
    n_splits: int = 5
    num_boost_round: int = 100
    seed: int = 42


# =============================================================================
# Data Generation
# =============================================================================
def generate_synthetic_data(n_samples: int = 2000, noise_level: float = 0.5, seed: int = 42):
    """
    Synthetic regime-switching data (regime determinable from X).
    MoEが得意とするケース：特徴量からregimeが決まる。
    """
    # Local generator: np.random.seed() mutated GLOBAL numpy state, silently
    # coupling any downstream code that relies on the global RNG to this call.
    rng = np.random.default_rng(seed)
    n_features = 5
    X = rng.standard_normal((n_samples, n_features))

    regime_score = 0.5 * X[:, 1] + 0.3 * X[:, 2] - 0.2 * X[:, 3]
    regime_true = (regime_score > 0).astype(int)

    y = np.zeros(n_samples)

    mask0 = regime_true == 0
    y[mask0] = 5.0 * X[mask0, 0] + 3.0 * X[mask0, 0] * X[mask0, 2] + 2.0 * np.sin(2 * X[mask0, 3]) + 10.0

    mask1 = regime_true == 1
    y[mask1] = -5.0 * X[mask1, 0] - 2.0 * X[mask1, 1] ** 2 + 3.0 * np.cos(2 * X[mask1, 4]) - 10.0

    y += rng.standard_normal(n_samples) * noise_level

    return X, y, regime_true


def generate_hamilton_gnp_data(n_samples: int = 500, seed: int = 42):
    """
    Hamilton GNP-like regime-switching data (latent regime).

    Time-series features (lag, moving average, volatility) are added
    to make the latent regime partially observable from past y values.
    """
    rng = np.random.default_rng(seed)
    n_base_features = 4
    X_base = rng.standard_normal((n_samples, n_base_features))

    t = np.arange(n_samples)
    regime_prob = 0.5 + 0.3 * np.sin(2 * np.pi * t / 100)
    regime_true = (rng.random(n_samples) < regime_prob).astype(int)

    y = np.zeros(n_samples)

    mask0 = regime_true == 0
    y[mask0] = 0.8 + 0.3 * X_base[mask0, 0] + 0.2 * X_base[mask0, 1]

    mask1 = regime_true == 1
    y[mask1] = -0.5 + 0.1 * X_base[mask1, 0] - 0.3 * X_base[mask1, 2]

    y += rng.standard_normal(n_samples) * 0.3

    # Add time-series features derived from y
    # Focus on regime-indicative statistics (level, volatility),
    # NOT raw lags (which would leak y directly for autoregression)
    ts_features = []

    # Moving averages — captures regime level (regime 0: y≈0.8, regime 1: y≈-0.5)
    for window in [5, 10, 20]:
        ma = np.zeros(n_samples)
        for i in range(1, n_samples):
            start = max(0, i - window)
            ma[i] = np.mean(y[start:i])
        ts_features.append(ma)

    # Rolling volatility — regime transitions cause variance spikes
    for window in [5, 10]:
        vol = np.zeros(n_samples)
        for i in range(2, n_samples):
            start = max(0, i - window)
            vol[i] = np.std(y[start:i])
        ts_features.append(vol)

    # MA difference (short - long) — detects regime transitions
    ma5 = ts_features[0]  # MA(5)
    ma20 = ts_features[2]  # MA(20)
    ts_features.append(ma5 - ma20)

    # Sign of MA — directly indicates regime (positive = regime 0, negative = regime 1)
    ts_features.append(np.sign(ma5))

    # Rolling fraction of positive y — proxy for regime proportion
    frac_pos = np.zeros(n_samples)
    for i in range(1, n_samples):
        start = max(0, i - 10)
        frac_pos[i] = np.mean(y[start:i] > 0)
    ts_features.append(frac_pos)

    X = np.column_stack([X_base] + ts_features)

    return X, y, regime_true


DATASETS = {
    "Synthetic": {
        "generator": generate_synthetic_data,
        "params": {"n_samples": 2000},
        "description": "X->Regime (MoE ideal)",
    },
    "Hamilton": {
        "generator": generate_hamilton_gnp_data,
        "params": {"n_samples": 500},
        "description": "Latent regime",
    },
}


# =============================================================================
# Real-world & HMM datasets (added for the 5-dataset benchmark)
# =============================================================================
import urllib.request as _urlreq  # noqa: E402  (section-local imports for the real-data generators)
from pathlib import Path as _Path  # noqa: E402

_CACHE_DIR = _Path(__file__).parent / "data_cache"
_CACHE_DIR.mkdir(exist_ok=True)


def _add_ts_features(y_arr: np.ndarray, windows_ma=(5, 10, 20), windows_vol=(5, 10)) -> np.ndarray:
    """Build standard time-series features from a 1D series y_arr.

    Returns an (N, F) feature matrix. Row i uses ONLY y_arr[:i] — strictly
    past values, exclusive of the current index. Callers that want "features
    known at time t" must therefore read row t+1 (which sees y_arr[..t]).
    """
    n = len(y_arr)
    feats = []
    for w in windows_ma:
        ma = np.zeros(n)
        for i in range(1, n):
            start = max(0, i - w)
            ma[i] = np.mean(y_arr[start:i])
        feats.append(ma)
    for w in windows_vol:
        vol = np.zeros(n)
        for i in range(2, n):
            start = max(0, i - w)
            vol[i] = np.std(y_arr[start:i])
        feats.append(vol)
    feats.append(feats[0] - feats[len(windows_ma) - 1])  # MA(short) - MA(long)
    feats.append(np.sign(feats[0]))
    frac_pos = np.zeros(n)
    for i in range(1, n):
        start = max(0, i - 10)
        frac_pos[i] = np.mean(y_arr[start:i] > 0)
    feats.append(frac_pos)
    return np.column_stack(feats)


def generate_fred_gdp_data(seed: int = 42, fred_series: str = "GDPC1"):
    """US Real GDP (`GDPC1`) from FRED, transformed for Hamilton-style regression.

    - Source: https://fred.stlouisfed.org/series/GDPC1 (no auth, CSV endpoint)
    - Methodology cite: Hamilton, J. D. (1989). A New Approach to the Economic Analysis
      of Nonstationary Time Series and the Business Cycle. *Econometrica* 57(2), 357-384.
      https://www.jstor.org/stable/1912559
    - Target: 100 * log-difference (quarterly growth rate, Hamilton's transform)
    - Features: 4 lags of growth rate (Hamilton MS-AR(4)) + engineered MA / volatility features
    """
    cache = _CACHE_DIR / f"fred_{fred_series}.csv"
    if not cache.exists():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_series}"
        _urlreq.urlretrieve(url, cache)

    import pandas as pd

    df = pd.read_csv(cache)
    df.columns = [c.strip().lower() for c in df.columns]
    val_col = [c for c in df.columns if c != "observation_date" and c != "date"][0]
    df = df.rename(columns={val_col: "value"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    # Hamilton-style growth rate: 100 * Δlog(GDP)
    log_g = np.log(df["value"].to_numpy())
    growth = 100.0 * np.diff(log_g)

    # Build lag features (lags 1..4 of growth rate) and TS features
    lag_max = 4
    n = len(growth) - lag_max
    lags = np.column_stack([growth[lag_max - k - 1 : lag_max - k - 1 + n] for k in range(lag_max)])
    ts_feats = _add_ts_features(growth)
    ts_feats = ts_feats[lag_max:]
    X = np.column_stack([lags, ts_feats])
    y = growth[lag_max:]

    return X, y, None  # No ground-truth regime label


def _yf_download_close(symbol: str, start: str, end: str, cache_name: str):
    """Cached yfinance close-price download.

    Returns a ``pandas.Series`` of daily close prices.
    """
    import pandas as pd

    cache = _CACHE_DIR / f"{cache_name}.csv"
    if cache.exists():
        s = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        return s.dropna()
    import yfinance as yf

    df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"yfinance returned empty data for {symbol} ({start}..{end})")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    close.to_csv(cache, header=[symbol])
    return close


def generate_sp500_basic_data(seed: int = 42, start: str = "2010-01-01", end: str = "2024-12-31"):
    """S&P 500 daily log returns from Yahoo Finance, with the *minimal* feature set (~13 cols).

    Kept side-by-side with the enhanced `generate_sp500_data` so the comparative
    study can show how MoE's advantage tracks with how observable the regime is
    (more / better features → more MoE lift).

    - Source: Yahoo Finance, symbol `^GSPC`
    - Target: next-day log return
    - Features: lagged returns at lags {1, 2, 3, 5, 10} + standard MA / vol / regime-proxy
      features from `_add_ts_features` (8 columns).
    """
    close = _yf_download_close("^GSPC", start=start, end=end, cache_name="sp500_GSPC")
    px = close.to_numpy(dtype=np.float64)
    log_ret = np.diff(np.log(px))

    # Alignment convention (audit fix): row t's features may use log_ret[..t]
    # (everything known at the close of day t); the target is log_ret[t+1].
    # The previous construction had an off-by-one — the most recent return a
    # feature row saw was log_ret[t-1] while the target was log_ret[t+1], so
    # the model was effectively predicting two steps ahead with the single
    # most informative lag silently discarded (and the README claimed
    # "next-day"). lag-1 now means "today's return", as documented.
    lag_set = (1, 2, 3, 5, 10)
    lag_max = max(lag_set)
    t_idx = np.arange(lag_max - 1, len(log_ret) - 1)  # feature time t
    if len(t_idx) <= 0:
        raise RuntimeError("S&P series too short after lag construction")
    lags = np.column_stack([log_ret[t_idx - (k - 1)] for k in lag_set])
    # _add_ts_features row j sees log_ret[:j] (strictly past), so row t+1
    # sees log_ret[..t] — exactly the info set of feature time t.
    ts_feats = _add_ts_features(log_ret)[t_idx + 1]
    X = np.column_stack([lags, ts_feats])
    y = log_ret[t_idx + 1]
    return X, y, None


def generate_sp500_data(seed: int = 42, start: str = "2010-01-01", end: str = "2024-12-31"):
    """S&P 500 daily log returns from Yahoo Finance, with practitioner feature set.

    - Source: Yahoo Finance, symbol `^GSPC` — https://finance.yahoo.com/quote/%5EGSPC/history
    - Index methodology: S&P Dow Jones Indices —
      https://www.spglobal.com/spdji/en/indices/equity/sp-500/
    - Target: next-day log return (causal predictive setup)
    - Features (~28, all causal): multi-horizon lags, momentum (cum return),
      realized volatility & vol ratio, multi-window MAs and MA crossovers,
      RSI(14)/RSI(30), rolling skew/kurtosis, Bollinger band position,
      drawdown from rolling high, fraction of positive returns.
    """
    close = _yf_download_close("^GSPC", start=start, end=end, cache_name="sp500_GSPC")
    px = close.to_numpy(dtype=np.float64)
    log_px = np.log(px)
    log_ret = np.diff(log_px)
    log_px_ret = log_px[1:]  # aligned with log_ret
    n_ret = len(log_ret)

    feats: list[np.ndarray] = []

    # Alignment convention (audit fix): feature row t may use log_ret[..t]
    # (and prices through the close of day t); the target is log_ret[t+1].
    # Return windows/lags previously EXCLUDED log_ret[t] (arr[i-w:i],
    # log_ret[:-lag]) while the price-level features below already used the
    # day-t close — one day staler than the information set allows, and
    # inconsistent within the same feature row. All return-based features
    # now include the current index: lag-1 = today's return.

    # 1) Lagged returns (lag k = k-1 steps back from today, so lag-1 = today)
    for lag in (1, 2, 3, 5, 10, 20, 60):
        f = np.zeros(n_ret)
        f[lag - 1 :] = log_ret[: n_ret - lag + 1]
        feats.append(f)

    # 2) Cumulative log return over window (momentum), inclusive of today
    def _rolling_sum(arr, w):
        out = np.zeros_like(arr)
        for i in range(w - 1, len(arr)):
            out[i] = arr[i - w + 1 : i + 1].sum()
        return out

    cum5 = _rolling_sum(log_ret, 5)
    cum20 = _rolling_sum(log_ret, 20)
    cum60 = _rolling_sum(log_ret, 60)
    feats.extend([cum5, cum20, cum60])

    # 3) Realized volatility (sqrt of sum of squared returns)
    sq = log_ret**2
    rv5 = np.sqrt(_rolling_sum(sq, 5))
    rv20 = np.sqrt(_rolling_sum(sq, 20))
    rv60 = np.sqrt(_rolling_sum(sq, 60))
    rv_ratio = np.divide(rv5, rv20, out=np.zeros_like(rv5), where=rv20 > 0)
    feats.extend([rv5, rv20, rv60, rv_ratio])

    # 4) Multi-window MAs and MA crossovers
    ma5 = cum5 / 5
    ma20 = cum20 / 20
    ma60 = cum60 / 60
    feats.extend([ma5, ma20, ma60, ma5 - ma20, ma20 - ma60])

    # 5) RSI(14) and RSI(30) — Wilder's, computed on returns
    def _rsi(arr, w):
        out = np.full(len(arr), 50.0)
        for i in range(w - 1, len(arr)):
            window = arr[i - w + 1 : i + 1]
            gains = np.maximum(window, 0).sum()
            losses = -np.minimum(window, 0).sum()
            if losses == 0:
                out[i] = 100.0
            else:
                rs = gains / losses
                out[i] = 100.0 - 100.0 / (1.0 + rs)
        return out

    feats.append(_rsi(log_ret, 14))
    feats.append(_rsi(log_ret, 30))

    # 6) Rolling skewness / kurtosis (excess) over 20 days
    skew = np.zeros(n_ret)
    kurt = np.zeros(n_ret)
    for i in range(19, n_ret):
        w = log_ret[i - 19 : i + 1]
        m = w.mean()
        s = w.std()
        if s > 0:
            skew[i] = ((w - m) ** 3).mean() / s**3
            kurt[i] = ((w - m) ** 4).mean() / s**4 - 3.0
    feats.extend([skew, kurt])

    # 7) Bollinger band position (z-score of log price vs MA(20))
    bb = np.zeros(n_ret)
    for i in range(19, n_ret):
        w = log_px_ret[i - 19 : i + 1]
        sd = w.std()
        if sd > 0:
            bb[i] = (log_px_ret[i] - w.mean()) / (2.0 * sd)
    feats.append(bb)

    # 8) Drawdown from rolling high (log price)
    def _drawdown(arr, w):
        out = np.zeros_like(arr)
        for i in range(w - 1, len(arr)):
            peak = arr[i - w + 1 : i + 1].max()
            out[i] = arr[i] - peak  # <= 0
        return out

    feats.append(_drawdown(log_px_ret, 20))
    feats.append(_drawdown(log_px_ret, 60))

    # 9) Fraction of positive returns over last w days
    def _frac_pos(arr, w):
        out = np.zeros_like(arr)
        for i in range(w - 1, len(arr)):
            out[i] = float((arr[i - w + 1 : i + 1] > 0).mean())
        return out

    feats.append(_frac_pos(log_ret, 5))
    feats.append(_frac_pos(log_ret, 20))

    X_full = np.column_stack(feats)

    # Burn the longest window (60) so all features are well-formed; -1 reserves the next-day target
    burn = 60
    n = n_ret - burn - 1
    if n <= 0:
        raise RuntimeError("S&P series too short after feature construction")
    X = X_full[burn : burn + n]
    y = log_ret[burn + 1 : burn + 1 + n]
    return X, y, None


def generate_vix_data(seed: int = 42, start: str = "2010-01-01", end: str = "2024-12-31"):
    """CBOE Volatility Index daily close from Yahoo Finance.

    - Source: Yahoo Finance, symbol `^VIX` — https://finance.yahoo.com/quote/%5EVIX/history
    - Index methodology: CBOE — https://www.cboe.com/tradable_products/vix/
    - Target: next-day VIX level
    - Features: lagged VIX at lags {1, 2, 3, 5, 10} + MA / rolling-vol features
    """
    close = _yf_download_close("^VIX", start=start, end=end, cache_name="vix_VIX")
    vix = close.to_numpy(dtype=np.float64)

    # Leakage fix (audit): this used to demean with `vix - vix.mean()` — the
    # FULL-SAMPLE mean, which includes future data. The sign(MA) and
    # frac-positive features then encoded "is the current level above the
    # all-time mean", i.e. genuine lookahead for a mean-reverting series.
    # Demean causally instead: centered[i] = vix[i] - mean(vix[:i])
    # (expanding mean of strictly past values; centered[0] uses vix[0]).
    expanding_mean = np.cumsum(vix) / np.arange(1, len(vix) + 1)
    centered = vix.copy()
    centered[1:] -= expanding_mean[:-1]
    centered[0] = 0.0

    # Same alignment convention as generate_sp500_basic_data (audit fix):
    # row t's features use vix[..t]; target is vix[t+1]. lag-1 = today.
    lag_set = (1, 2, 3, 5, 10)
    lag_max = max(lag_set)
    t_idx = np.arange(lag_max - 1, len(vix) - 1)
    if len(t_idx) <= 0:
        raise RuntimeError("VIX series too short after lag construction")
    lags = np.column_stack([vix[t_idx - (k - 1)] for k in lag_set])
    ts_feats = _add_ts_features(centered)[t_idx + 1]
    X = np.column_stack([lags, ts_feats])
    y = vix[t_idx + 1]
    return X, y, None


def generate_openml_control_data(name: str, data_id: int, seed: int = 42, max_rows: int = 10000):
    """Non-regime CONTROL dataset from the Grinsztajn et al. (2022) regression
    track ("Why do tree-based models still outperform deep learning on typical
    tabular data?", NeurIPS D&B). These are standard i.i.d. tabular regression
    problems with NO regime structure — the control group for the MoE study:
    on these, MoE should at best tie naive LightGBM ("does no harm").

    - Source: OpenML, fetched by immutable `data_id` (v1 originals; the
      Grinsztajn suite's cleaned re-uploads derive from these). Cached to
      data_cache/openml_{name}.csv so provenance hashing covers them.
    - Preprocessing (ours, documented rather than inherited): numeric columns
      only, rows with NaN dropped, target = OpenML default target.
    - Rows are SHUFFLED with `seed` and capped at `max_rows` (matching the
      tabular-benchmark "medium-sized" 10k convention). These rows carry no
      temporal meaning, so the study's chronological holdout / expanding CV
      behave like random splits here — valid, just not time-ordered. The
      per-seed shuffle also gives multi-seed runs genuine data variation.
    """
    import pandas as pd

    cache = _CACHE_DIR / f"openml_{name}.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        df = bunch.data.copy()
        df["__target__"] = bunch.target
        df.to_csv(cache, index=False)

    target_col = "__target__"
    y_raw = pd.to_numeric(df[target_col], errors="coerce")
    X_df = df.drop(columns=[target_col]).select_dtypes(include=[np.number])
    keep = (~y_raw.isna()) & (~X_df.isna().any(axis=1))
    X_all = X_df[keep].to_numpy(dtype=np.float64)
    y_all = y_raw[keep].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X_all))[:max_rows]
    return X_all[order], y_all[order], None


# Grinsztajn regression-track controls: (name, OpenML data_id).
OPENML_CONTROL_DATASETS = {
    "houses": 537,  # California housing, 20640 x 8
    "cpu_act": 197,  # computer activity, 8192 x 21
    "elevators": 216,  # aircraft control, 16599 x 18
    "wine_quality": 287,  # red+white wine, 6497 x 11
}


def generate_hmm_data(n_samples: int = 2000, n_states: int = 3, n_features: int = 5, seed: int = 42):
    """K-state Gaussian-emission HMM with partially observable regime.

    - Source: internal generator (no external dataset).
    - Methodology cite: Rabiner, L. R. (1989). A Tutorial on Hidden Markov Models and Selected
      Applications in Speech Recognition. *Proceedings of the IEEE* 77(2), 257-286.
      https://www.cs.ubc.ca/~murphyk/Bayes/rabiner.pdf
    - Hidden state evolves as a Markov chain with persistent diagonal-heavy transition matrix.
    - Each state emits y from N(mu_k, sigma_k^2). Mus are well separated, sigmas vary.
    - X has n_features Gaussian columns; the FIRST 2 columns are weakly correlated with the
      hidden state (so the gate has *some* signal, but not a free lunch).
    - Returns ground-truth regime labels for evaluation.
    """
    rng = np.random.default_rng(seed)

    # Persistent transition: diagonal-heavy
    T = np.full((n_states, n_states), 0.05 / max(1, n_states - 1))
    np.fill_diagonal(T, 0.95)
    T = T / T.sum(axis=1, keepdims=True)

    # Emission means and stdevs (well-separated)
    mus = np.linspace(-3.0, 3.0, n_states)
    sigmas = np.linspace(0.4, 1.0, n_states)

    state = rng.integers(0, n_states)
    states = np.zeros(n_samples, dtype=int)
    y = np.zeros(n_samples)
    for t in range(n_samples):
        states[t] = state
        y[t] = rng.normal(mus[state], sigmas[state])
        state = rng.choice(n_states, p=T[state])

    # Features: first 2 columns weakly carry state info, rest are pure noise
    X = rng.standard_normal((n_samples, n_features))
    state_signal = (states - states.mean()) / max(1.0, states.std())
    X[:, 0] += 0.6 * state_signal  # weak observable
    X[:, 1] += 0.4 * state_signal  # weaker observable
    return X, y, states


# =============================================================================
# Evaluation
# =============================================================================
def evaluate_cv(
    X,
    y,
    params,
    config: BenchmarkConfig,
    use_collapse_stopper: bool = False,
    collapse_stopper_kwargs: dict = None,
):
    """Time-series cross-validation with early stopping.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target values
    params : dict
        LightGBM parameters
    config : BenchmarkConfig
        Benchmark configuration
    use_collapse_stopper : bool
        Whether to use expert collapse early stopping (for MoE models)
    collapse_stopper_kwargs : dict
        Arguments for expert_collapse_stopper (corr_threshold, min_expert_ratio, etc.)
    """
    tscv = TimeSeriesSplit(n_splits=config.n_splits)
    scores = []

    if collapse_stopper_kwargs is None:
        collapse_stopper_kwargs = {}

    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        # Build callbacks
        callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]

        if use_collapse_stopper:
            # Use a sample of training data for collapse detection
            sample_size = min(500, len(X_train))
            sample_idx = np.random.choice(len(X_train), sample_size, replace=False)
            X_sample = X_train[sample_idx]

            callbacks.append(expert_collapse_stopper(X_sample, **collapse_stopper_kwargs))

        try:
            model = lgb.train(
                params,
                train_data,
                num_boost_round=config.num_boost_round,
                valid_sets=[valid_data],
                callbacks=callbacks,
            )
            pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, pred))
            scores.append(rmse)
        except lgb.EarlyStopException:
            # Collapse detected - treat as failed trial
            scores.append(float("inf"))
        except Exception:
            scores.append(float("inf"))

    return np.mean(scores)


# =============================================================================
# Optuna Objectives
# =============================================================================
def create_objective_standard(X, y, config: BenchmarkConfig):
    def objective(trial):
        params = {
            "objective": "regression",
            "boosting": "gbdt",
            "verbose": -1,
            "num_threads": 4,
            "seed": config.seed,
            "num_leaves": trial.suggest_int("num_leaves", 8, 128),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 0, 7),
        }
        return evaluate_cv(X, y, params, config)

    return objective


def create_objective_moe(
    X,
    y,
    config: BenchmarkConfig,
    per_expert: bool = False,
    use_collapse_stopper: bool = False,
    collapse_stopper_kwargs: dict = None,
):
    """Create MoE objective for Optuna (Token Choice routing).

    WARNING: Token Choice routing is prone to Expert Collapse.
    Consider using create_objective_moe_expert_choice() instead.

    Parameters
    ----------
    use_collapse_stopper : bool
        If True, stop training early when expert collapse is detected.
    collapse_stopper_kwargs : dict
        Arguments for expert_collapse_stopper:
        - corr_threshold: float (default 0.7)
        - min_expert_ratio: float (default 0.05)
        - check_every: int (default 20)
        - min_iters: int (default 50)
    """
    if collapse_stopper_kwargs is None:
        collapse_stopper_kwargs = {}

    def objective(trial):
        smoothing = trial.suggest_categorical("mixture_r_smoothing", ["none", "ema", "markov"])
        num_experts = trial.suggest_int("mixture_num_experts", 2, 4)
        routing_mode = trial.suggest_categorical("mixture_routing_mode", ["token_choice", "expert_choice"])

        params = {
            "objective": "regression",
            "boosting": "mixture",
            "verbose": -1,
            "num_threads": 4,
            "seed": config.seed,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 0, 7),
            "mixture_num_experts": num_experts,
            "mixture_e_step_alpha": trial.suggest_float("mixture_e_step_alpha", 0.1, 3.0),
            "mixture_e_step_mode": trial.suggest_categorical("mixture_e_step_mode", ["em", "loss_only"]),
            "mixture_warmup_iters": trial.suggest_int("mixture_warmup_iters", 5, 50),
            "mixture_balance_factor": trial.suggest_int("mixture_balance_factor", 2, 10),
            "mixture_r_smoothing": smoothing,
            "mixture_smoothing_lambda": trial.suggest_float("mixture_smoothing_lambda", 0.0, 0.9)
            if smoothing != "none"
            else 0.0,
            "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
            "mixture_routing_mode": routing_mode,
            # Diversity regularization to ensure expert differentiation
            "mixture_diversity_lambda": trial.suggest_float("mixture_diversity_lambda", 0.0, 0.5),
            # Gate parameters - wider search for stronger regime detection
            "mixture_gate_max_depth": trial.suggest_int("mixture_gate_max_depth", 2, 10),
            "mixture_gate_num_leaves": trial.suggest_int("mixture_gate_num_leaves", 4, 64),
            "mixture_gate_learning_rate": trial.suggest_float("mixture_gate_learning_rate", 0.01, 0.5, log=True),
            "mixture_gate_lambda_l2": trial.suggest_float("mixture_gate_lambda_l2", 1e-3, 10.0, log=True),
            "mixture_gate_iters_per_round": trial.suggest_int("mixture_gate_iters_per_round", 1, 3),
        }

        # Expert Choice specific parameters
        if routing_mode == "expert_choice":
            params["mixture_expert_capacity_factor"] = trial.suggest_float("mixture_expert_capacity_factor", 0.8, 1.5)
            params["mixture_expert_choice_score"] = "combined"
            params["mixture_expert_choice_boost"] = trial.suggest_float("mixture_expert_choice_boost", 5.0, 30.0)
            params["mixture_expert_choice_hard"] = trial.suggest_categorical(
                "mixture_expert_choice_hard", [True, False]
            )

        if per_expert:
            max_depths = [trial.suggest_int(f"max_depth_{k}", 3, 12) for k in range(num_experts)]
            num_leaves = [trial.suggest_int(f"num_leaves_{k}", 8, 128) for k in range(num_experts)]
            min_data = [trial.suggest_int(f"min_data_in_leaf_{k}", 5, 100) for k in range(num_experts)]

            params["mixture_expert_max_depths"] = ",".join(map(str, max_depths))
            params["mixture_expert_num_leaves"] = ",".join(map(str, num_leaves))
            params["mixture_expert_min_data_in_leaf"] = ",".join(map(str, min_data))
        else:
            params["num_leaves"] = trial.suggest_int("num_leaves", 8, 128)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 12)
            params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 5, 100)

        return evaluate_cv(
            X,
            y,
            params,
            config,
            use_collapse_stopper=use_collapse_stopper,
            collapse_stopper_kwargs=collapse_stopper_kwargs,
        )

    return objective


def create_objective_moe_expert_choice(
    X,
    y,
    config: BenchmarkConfig,
    per_expert: bool = False,
    diverse_roles: bool = True,
    use_collapse_stopper: bool = False,
    collapse_stopper_kwargs: dict = None,
):
    """MoE with Expert Choice Routing objective for Optuna.

    Parameters
    ----------
    per_expert : bool
        If True, use per-expert tree structure parameters.
    diverse_roles : bool
        If True (and per_expert=True), use diverse role templates to ensure
        experts have maximally distant parameter configurations.
        Each expert is assigned a distinct role (shallow_wide, deep_narrow, etc.)
        and samples parameters within that role's constrained range.
    use_collapse_stopper : bool
        If True, stop training early when expert collapse is detected.
    collapse_stopper_kwargs : dict
        Arguments for expert_collapse_stopper.
    """
    if collapse_stopper_kwargs is None:
        collapse_stopper_kwargs = {}

    def objective(trial):
        num_experts = trial.suggest_int("mixture_num_experts", 2, 4)

        params = {
            "objective": "regression",
            "boosting": "mixture",
            "verbose": -1,
            "num_threads": 4,
            "seed": config.seed,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 0, 7),
            "mixture_num_experts": num_experts,
            "mixture_e_step_alpha": trial.suggest_float("mixture_e_step_alpha", 0.1, 2.0),
            "mixture_warmup_iters": trial.suggest_int("mixture_warmup_iters", 5, 50),
            "mixture_r_smoothing": "none",
            "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
            # Expert Choice Routing parameters
            "mixture_routing_mode": "expert_choice",
            "mixture_expert_capacity_factor": trial.suggest_float("mixture_expert_capacity_factor", 0.8, 1.5),
            "mixture_expert_choice_score": "combined",
            "mixture_expert_choice_boost": trial.suggest_float("mixture_expert_choice_boost", 5.0, 30.0),
            "mixture_expert_choice_hard": trial.suggest_categorical("mixture_expert_choice_hard", [True, False]),
            # Diversity regularization to ensure expert differentiation
            "mixture_diversity_lambda": trial.suggest_float("mixture_diversity_lambda", 0.0, 0.5),
            # Gate parameters - wider search for stronger regime detection
            "mixture_gate_max_depth": trial.suggest_int("mixture_gate_max_depth", 2, 10),
            "mixture_gate_num_leaves": trial.suggest_int("mixture_gate_num_leaves", 4, 64),
            "mixture_gate_learning_rate": trial.suggest_float("mixture_gate_learning_rate", 0.01, 0.5, log=True),
            "mixture_gate_lambda_l2": trial.suggest_float("mixture_gate_lambda_l2", 1e-3, 10.0, log=True),
            "mixture_gate_iters_per_round": trial.suggest_int("mixture_gate_iters_per_round", 1, 3),
        }

        if per_expert:
            if diverse_roles:
                # Use diverse role templates - each expert gets a distinct role
                # with constrained parameter ranges to ensure diversity
                selected_roles = select_diverse_roles(num_experts)

                max_depths = []
                num_leaves = []
                min_data = []

                for k, role in enumerate(selected_roles):
                    d_min, d_max = role["max_depth"]
                    l_min, l_max = role["num_leaves"]
                    m_min, m_max = role["min_data_in_leaf"]

                    max_depths.append(trial.suggest_int(f"max_depth_{k}", d_min, d_max))
                    num_leaves.append(trial.suggest_int(f"num_leaves_{k}", l_min, l_max))
                    min_data.append(trial.suggest_int(f"min_data_in_leaf_{k}", m_min, m_max))

                    # Store role name for logging
                    trial.set_user_attr(f"role_{k}", role["name"])
            else:
                # Original per-expert: independent full-range sampling
                max_depths = [trial.suggest_int(f"max_depth_{k}", 3, 12) for k in range(num_experts)]
                num_leaves = [trial.suggest_int(f"num_leaves_{k}", 8, 128) for k in range(num_experts)]
                min_data = [trial.suggest_int(f"min_data_in_leaf_{k}", 5, 100) for k in range(num_experts)]

            params["mixture_expert_max_depths"] = ",".join(map(str, max_depths))
            params["mixture_expert_num_leaves"] = ",".join(map(str, num_leaves))
            params["mixture_expert_min_data_in_leaf"] = ",".join(map(str, min_data))
        else:
            params["num_leaves"] = trial.suggest_int("num_leaves", 8, 128)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 12)
            params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 5, 100)

        return evaluate_cv(
            X,
            y,
            params,
            config,
            use_collapse_stopper=use_collapse_stopper,
            collapse_stopper_kwargs=collapse_stopper_kwargs,
        )

    return objective


# =============================================================================
# MoE Analysis (Regime Separation & Expert Differentiation)
# =============================================================================
def analyze_moe(X, y, regime_true, best_params, config: BenchmarkConfig, is_expert_choice: bool = False):
    """Analyze MoE model: regime separation & expert differentiation.

    Parameters
    ----------
    is_expert_choice : bool
        If True, include Expert Choice routing fixed parameters.
        Optuna's best_params only contains trial.suggest_* values,
        so fixed params like mixture_routing_mode must be added separately.
    """
    full_params = {
        "objective": "regression",
        "boosting": "mixture",
        "verbose": -1,
        "num_threads": 4,
        "seed": config.seed,
    }
    full_params.update(best_params)

    # Add Expert Choice fixed parameters if needed
    # These are not in best_params because they're not trial.suggest_* values
    if is_expert_choice:
        full_params["mixture_routing_mode"] = "expert_choice"
        full_params["mixture_r_smoothing"] = "none"

    train_data = lgb.Dataset(X, label=y)
    model = lgb.train(full_params, train_data, num_boost_round=config.num_boost_round)

    # Run label-free diagnostics
    diag = lgb.diagnose_moe(model, X, y, print_report=False)

    # Regime accuracy (with best permutation) — requires ground-truth labels
    regime_pred = model.predict_regime(X)
    regime_proba = model.predict_regime_proba(X)
    expert_preds = model.predict_expert_pred(X)
    K = diag["K"]

    n_true_regimes = len(np.unique(regime_true))
    best_acc = 0
    for perm in permutations(range(K)):
        mapped = np.array([perm[p] % n_true_regimes for p in regime_pred])
        acc = (mapped == regime_true).mean()
        best_acc = max(best_acc, acc)

    # Merge diagnostics + regime accuracy + raw arrays (backward compat)
    result = dict(diag)
    result["regime_accuracy"] = best_acc
    result["regime_pred"] = regime_pred
    result["regime_proba"] = regime_proba
    result["expert_preds"] = expert_preds
    result["regime_true"] = regime_true
    # Backward-compatible aliases
    result["gate_working"] = not diag["expert_collapsed"] and diag["confidence_ratio"] > 0.1
    result["proba_range"] = (regime_proba.min(), regime_proba.max())
    result["experts_different"] = not diag["expert_collapsed"]

    return result


# =============================================================================
# Benchmark Runner
# =============================================================================
def run_benchmark(
    name: str,
    X,
    y,
    regime_true,
    config: BenchmarkConfig,
    use_collapse_stopper: bool = False,
    collapse_stopper_kwargs: dict = None,
):
    """Run benchmark for one dataset.

    Compares:
    1. Standard GBDT
    2. MoE (Shared tree structure, routing mode searched)
    3. MoE-PE (Per-Expert tree structure, routing mode searched)

    Parameters
    ----------
    use_collapse_stopper : bool
        If True, enable expert collapse early stopping for MoE models.
    collapse_stopper_kwargs : dict
        Arguments for expert_collapse_stopper.
    """
    print(f"\n{'=' * 70}")
    print(f"Dataset: {name}")
    print(f"{'=' * 70}")
    print(f"Samples: {len(y)}, Features: {X.shape[1]}")
    print(f"Regime distribution: {(regime_true == 0).mean():.1%} / {(regime_true == 1).mean():.1%}")

    if use_collapse_stopper:
        print(f"Expert Collapse Stopper: ENABLED {collapse_stopper_kwargs}")

    results = {}

    # 1. Standard GBDT
    print(f"\n[1] Standard GBDT ({config.n_trials} trials)...")
    start = time.time()
    study_std = optuna.create_study(direction="minimize")
    study_std.optimize(
        create_objective_standard(X, y, config),
        n_trials=config.n_trials,
        show_progress_bar=True,
    )
    results["Standard"] = {
        "rmse": study_std.best_value,
        "params": study_std.best_params,
        "time": time.time() - start,
    }
    print(f"  Best RMSE: {study_std.best_value:.4f}")

    # 2. MoE (Shared tree structure)
    print(f"\n[2] MoE (Shared) ({config.n_trials} trials)...")
    start = time.time()
    study_moe = optuna.create_study(direction="minimize")
    study_moe.optimize(
        create_objective_moe(
            X,
            y,
            config,
            per_expert=False,
            use_collapse_stopper=use_collapse_stopper,
            collapse_stopper_kwargs=collapse_stopper_kwargs,
        ),
        n_trials=config.n_trials,
        show_progress_bar=True,
    )
    results["MoE"] = {
        "rmse": study_moe.best_value,
        "params": study_moe.best_params,
        "time": time.time() - start,
    }
    print(f"  Best RMSE: {study_moe.best_value:.4f}")

    # 3. MoE-PE (Per-Expert with routing search)
    print(f"\n[3] MoE-PE (Per-Expert) ({config.n_trials} trials)...")
    start = time.time()
    study_moe_pe = optuna.create_study(direction="minimize")
    study_moe_pe.optimize(
        create_objective_moe(
            X,
            y,
            config,
            per_expert=True,
            use_collapse_stopper=use_collapse_stopper,
            collapse_stopper_kwargs=collapse_stopper_kwargs,
        ),
        n_trials=config.n_trials,
        show_progress_bar=True,
    )
    results["MoE-PE"] = {
        "rmse": study_moe_pe.best_value,
        "params": study_moe_pe.best_params,
        "time": time.time() - start,
    }
    print(f"  Best RMSE: {study_moe_pe.best_value:.4f}")

    # MoE Analysis
    print("\n[4] MoE Analysis (Regime Separation & Expert Differentiation)...")
    moe_routing = study_moe.best_params.get("mixture_routing_mode", "token_choice")
    moe_pe_routing = study_moe_pe.best_params.get("mixture_routing_mode", "token_choice")
    analysis_moe = analyze_moe(
        X, y, regime_true, study_moe.best_params, config, is_expert_choice=(moe_routing == "expert_choice")
    )
    analysis_moe_pe = analyze_moe(
        X, y, regime_true, study_moe_pe.best_params, config, is_expert_choice=(moe_pe_routing == "expert_choice")
    )
    results["analysis_moe"] = analysis_moe
    results["analysis_moe_pe"] = analysis_moe_pe

    # Print analysis
    print(f"  MoE ({moe_routing}) -> {analysis_moe['verdict']}")
    print(
        f"    Routing gain: {analysis_moe['routing_gain']:+.1f}%  |  "
        f"Specialization: {analysis_moe['specialization_rate']:.1%}  |  "
        f"Corr: {analysis_moe['expert_corr_max']:.2f}"
    )
    print(f"    Regime accuracy: {analysis_moe['regime_accuracy']:.1%}")
    print(f"  MoE-PE ({moe_pe_routing}) -> {analysis_moe_pe['verdict']}")
    print(
        f"    Routing gain: {analysis_moe_pe['routing_gain']:+.1f}%  |  "
        f"Specialization: {analysis_moe_pe['specialization_rate']:.1%}  |  "
        f"Corr: {analysis_moe_pe['expert_corr_max']:.2f}"
    )
    print(f"    Regime accuracy: {analysis_moe_pe['regime_accuracy']:.1%}")

    # Summary
    std_rmse = results["Standard"]["rmse"]
    moe_rmse = results["MoE"]["rmse"]
    moe_pe_rmse = results["MoE-PE"]["rmse"]
    best_rmse = min(moe_rmse, moe_pe_rmse)
    improvement = (std_rmse - best_rmse) / std_rmse * 100

    print("\n  --- Summary ---")
    print(f"  Standard RMSE:   {std_rmse:.4f}")
    print(f"  MoE RMSE:        {moe_rmse:.4f}")
    print(f"  MoE-PE RMSE:     {moe_pe_rmse:.4f}")
    print(f"  Best MoE Impr:   {improvement:+.1f}%")

    return results


# =============================================================================
# Visualization
# =============================================================================
def create_visualization(all_results: dict, output_path: str):
    """Create visualization of regime separation and expert differentiation."""
    n_datasets = len(all_results)
    fig, axes = plt.subplots(n_datasets, 3, figsize=(15, 4 * n_datasets))

    if n_datasets == 1:
        axes = axes.reshape(1, -1)

    for i, (name, results) in enumerate(all_results.items()):
        # Use best MoE analysis for visualization
        if results["MoE"]["rmse"] <= results["MoE-PE"]["rmse"]:
            analysis = results["analysis_moe"]
        else:
            analysis = results["analysis_moe_pe"]
        regime_true = analysis["regime_true"]
        regime_pred = analysis["regime_pred"]
        expert_preds = analysis["expert_preds"]
        K = analysis["K"]

        # Plot 1: Regime Separation
        ax1 = axes[i, 0]
        for true_r in [0, 1]:
            mask = regime_true == true_r
            for pred_e in range(min(K, 2)):
                pct = (regime_pred[mask] == pred_e).mean() * 100
                if pred_e == 0:
                    ax1.barh(f"True R{true_r}", pct, color="C0", alpha=0.7)
                    ax1.text(pct / 2, true_r, f"{pct:.0f}%", ha="center", va="center", fontweight="bold")
                else:
                    ax1.barh(f"True R{true_r}", -pct, color="C1", alpha=0.7)
                    ax1.text(-pct / 2, true_r, f"{pct:.0f}%", ha="center", va="center", fontweight="bold")
        ax1.axvline(0, color="black", linewidth=0.5)
        ax1.set_xlim(-110, 110)
        ax1.set_xlabel("% to E0 (left) / E1 (right)")
        ax1.set_title(f"{name}: Regime Separation\n(Acc: {analysis['regime_accuracy']:.1%})")

        # Plot 2: Expert Predictions Scatter
        ax2 = axes[i, 1]
        colors = ["C0" if r == 0 else "C1" for r in regime_true]
        ax2.scatter(expert_preds[:, 0], expert_preds[:, 1], c=colors, alpha=0.3, s=10)
        lims = [expert_preds.min() - 1, expert_preds.max() + 1]
        ax2.plot(lims, lims, "k--", alpha=0.5)
        ax2.set_xlabel("Expert 0 Prediction")
        ax2.set_ylabel("Expert 1 Prediction")
        ax2.set_title(
            f"{name}: Expert Preds\n(corr: {analysis['expert_corr_min']:.2f}~{analysis['expert_corr_max']:.2f})"
        )

        # Plot 3: RMSE Comparison
        ax3 = axes[i, 2]
        methods = ["Standard", "MoE", "MoE-PE"]
        rmses = [results["Standard"]["rmse"], results["MoE"]["rmse"], results["MoE-PE"]["rmse"]]
        bars = ax3.bar(methods, rmses, color=["gray", "C0", "C3"], alpha=0.7)
        ax3.set_ylabel("RMSE")
        ax3.set_title(f"{name}: RMSE Comparison")
        for bar, rmse in zip(bars, rmses, strict=True):
            ax3.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{rmse:.3f}", ha="center", va="bottom", fontsize=8
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nVisualization saved: {output_path}")
    plt.close()


def create_regime_demo(X, y, regime_true, config: BenchmarkConfig, output_path: str):
    """
    Create regime-switching demo visualization on Synthetic dataset.
    Shows MoE's ability to detect and separate regimes.
    """
    print("\n[Regime Demo] Creating demo visualization on Synthetic data...")

    # Train/Test split (time-based)
    train_size = int(len(y) * 0.7)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    regime_test = regime_true[train_size:]
    t_test = np.arange(len(y_test))

    # Train Standard GBDT
    params_std = {
        "objective": "regression",
        "boosting": "gbdt",
        "verbose": -1,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "seed": config.seed,
    }
    train_data = lgb.Dataset(X_train, label=y_train)
    model_std = lgb.train(params_std, train_data, num_boost_round=100)
    pred_std = model_std.predict(X_test)

    # Train MoE GBDT
    params_moe = {
        "objective": "regression",
        "boosting": "mixture",
        "verbose": -1,
        "mixture_num_experts": 2,
        "mixture_e_step_alpha": 1.0,
        "mixture_warmup_iters": 30,
        "mixture_r_smoothing": "none",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "seed": config.seed,
    }
    model_moe = lgb.train(params_moe, train_data, num_boost_round=100)
    pred_moe = model_moe.predict(X_test)
    regime_pred = model_moe.predict_regime(X_test)
    regime_proba = model_moe.predict_regime_proba(X_test)

    # Check if regime labels need inversion
    acc_normal = (regime_pred == regime_test).mean()
    acc_inverted = ((1 - regime_pred) == regime_test).mean()
    if acc_inverted > acc_normal:
        regime_pred = 1 - regime_pred
        regime_proba = regime_proba[:, ::-1]
        regime_acc = acc_inverted
    else:
        regime_acc = acc_normal

    # Calculate metrics
    rmse_std = np.sqrt(mean_squared_error(y_test, pred_std))
    rmse_moe = np.sqrt(mean_squared_error(y_test, pred_moe))

    # Create visualization (6 subplots)
    fig = plt.figure(figsize=(16, 12))
    regime_colors = ["#2ecc71", "#e74c3c"]
    regime_names = ["Regime 0 (Bull)", "Regime 1 (Bear)"]

    # 1. Actual vs Predicted Scatter
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.scatter(y_test, pred_std, alpha=0.5, s=20, label=f"Std (RMSE={rmse_std:.3f})")
    ax1.scatter(y_test, pred_moe, alpha=0.5, s=20, label=f"MoE (RMSE={rmse_moe:.3f})")
    lims = [min(y_test.min(), pred_std.min(), pred_moe.min()), max(y_test.max(), pred_std.max(), pred_moe.max())]
    ax1.plot(lims, lims, "k--", alpha=0.5)
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title("1. Actual vs Predicted")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 2. Time Series: Standard GBDT
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(t_test, y_test, "k-", alpha=0.7, label="Actual", linewidth=1)
    ax2.plot(t_test, pred_std, "b-", alpha=0.7, label="Predicted", linewidth=1)
    ax2.fill_between(t_test, y_test, pred_std, alpha=0.2, color="red")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Value")
    ax2.set_title(f"2. Standard GBDT (RMSE={rmse_std:.3f})")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # 3. Time Series: MoE GBDT
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(t_test, y_test, "k-", alpha=0.7, label="Actual", linewidth=1)
    ax3.plot(t_test, pred_moe, "g-", alpha=0.7, label="Predicted", linewidth=1)
    ax3.fill_between(t_test, y_test, pred_moe, alpha=0.2, color="red")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Value")
    ax3.set_title(f"3. MoE GBDT (RMSE={rmse_moe:.3f})")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 4. Regime Estimation
    ax4 = fig.add_subplot(2, 3, 4)
    for r in range(2):
        mask = regime_test == r
        ax4.scatter(t_test[mask], y_test[mask], c=regime_colors[r], alpha=0.6, s=15, label=f"Actual {regime_names[r]}")
    ax4.set_xlabel("Time")
    ax4.set_ylabel("Value")
    ax4.set_title(f"4. Regime Estimation (Acc: {regime_acc:.1%})")
    ax4.legend(fontsize=7, loc="upper right")
    ax4.grid(True, alpha=0.3)

    # 5. Regime Probability Over Time
    ax5 = fig.add_subplot(2, 3, 5)
    for r in range(2):
        ax5.fill_between(t_test, 0, regime_proba[:, r], alpha=0.5, color=regime_colors[r], label=regime_names[r])
    regime_changes = np.where(np.diff(regime_test) != 0)[0]
    for rc in regime_changes:
        ax5.axvline(x=t_test[rc], color="black", linestyle="--", alpha=0.5)
    ax5.set_xlabel("Time")
    ax5.set_ylabel("Probability")
    ax5.set_title("5. Gate Probabilities Over Time")
    ax5.legend(fontsize=8, loc="upper right")
    ax5.set_ylim(0, 1)
    ax5.grid(True, alpha=0.3)

    # 6. MAE by Regime
    ax6 = fig.add_subplot(2, 3, 6)
    errors_std = [np.abs(y_test[regime_test == r] - pred_std[regime_test == r]).mean() for r in range(2)]
    errors_moe = [np.abs(y_test[regime_test == r] - pred_moe[regime_test == r]).mean() for r in range(2)]
    x_pos = np.arange(2)
    width = 0.35
    ax6.bar(x_pos - width / 2, errors_std, width, label="Standard", color="steelblue", alpha=0.7)
    ax6.bar(x_pos + width / 2, errors_moe, width, label="MoE", color="forestgreen", alpha=0.7)
    ax6.set_xlabel("True Regime")
    ax6.set_ylabel("MAE")
    ax6.set_title("6. MAE by Regime")
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(["Regime 0", "Regime 1"])
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Regime-Switching Demo: Standard GBDT vs MoE GBDT", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[Regime Demo] Saved: {output_path}")
    plt.close()

    improvement = (rmse_std - rmse_moe) / rmse_std * 100
    print(f"[Regime Demo] Standard RMSE: {rmse_std:.4f}, MoE RMSE: {rmse_moe:.4f} ({improvement:+.1f}%)")
    print(f"[Regime Demo] Regime Accuracy: {regime_acc:.1%}")


def _booster_to_shap_compatible(booster):
    """Convert lightgbm_moe Booster to SHAP-compatible format.

    SHAP's TreeExplainer checks for specific class names like 'lightgbm.basic.Booster'.
    This function converts our Booster to a format SHAP can understand by saving
    to a temporary file and loading with standard lightgbm (if available) or
    creating a compatible wrapper.

    Parameters
    ----------
    booster : lightgbm_moe.Booster
        The booster to convert.

    Returns
    -------
    model : object
        A SHAP-compatible model object.
    """
    import tempfile

    # Try to use standard lightgbm if available
    try:
        import lightgbm as standard_lgb

        # Save to temp file and reload with standard lightgbm
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            model_str = booster.model_to_string(num_iteration=-1)
            f.write(model_str)
            temp_path = f.name

        try:
            return standard_lgb.Booster(model_file=temp_path)
        finally:
            import os

            os.unlink(temp_path)
    except ImportError:
        # Standard lightgbm not available, try direct approach
        # SHAP can sometimes work with the model dump directly
        pass

    # Fallback: return the booster and hope SHAP's internals handle it
    # This may not work, but we'll let the error propagate
    return booster


def create_shap_visualization(X, y, config: BenchmarkConfig, best_moe_params: dict, output_dir: str = "examples"):
    """
    Create SHAP beeswarm plots for MoE components (Gate and Experts).

    This function trains a MoE model with the optimized parameters from the benchmark
    and generates SHAP beeswarm plots for each component (gate and experts).

    Parameters
    ----------
    X : numpy array
        Feature matrix.
    y : numpy array
        Target values.
    config : BenchmarkConfig
        Configuration for training.
    best_moe_params : dict
        Best hyperparameters from Optuna optimization for MoE model.
    output_dir : str
        Directory to save output PNG files.
    """
    print("\n[SHAP] Creating SHAP beeswarm plots for MoE components...")
    print(f"[SHAP] Using optimized MoE params: num_experts={best_moe_params.get('mixture_num_experts', 2)}")

    # Build full params from optimized hyperparameters
    params_moe = {
        "objective": "regression",
        "boosting": "mixture",
        "verbose": -1,
        "num_threads": 4,
        "seed": config.seed,
    }
    params_moe.update(best_moe_params)

    train_data = lgb.Dataset(X, label=y)
    model = lgb.train(params_moe, train_data, num_boost_round=config.num_boost_round)

    # Get component boosters
    boosters = model.get_all_boosters()
    num_experts = model.num_experts()

    # Create feature names
    feature_names = [f"X{i}" for i in range(X.shape[1])]

    import shap
    # Generate individual SHAP plots
    shap_values_dict = {}

    for name, booster in boosters.items():
        print(f"[SHAP] Computing SHAP values for {name}...")

        # Convert to SHAP-compatible format
        shap_model = _booster_to_shap_compatible(booster)
        explainer = shap.TreeExplainer(shap_model)
        shap_values = explainer.shap_values(X)

        # Handle multi-output models (like gate which outputs probabilities for each expert)
        # shap_values can be:
        # - 2D array (n_samples, n_features) for single output
        # - 3D array (n_samples, n_features, n_classes) for multi-class
        # - list of 2D arrays for multi-class (older SHAP versions)
        if isinstance(shap_values, list):
            # For multi-class, use the first class for simplicity
            shap_values_for_plot = shap_values[0]
            print(f"[SHAP] {name} is multi-output ({len(shap_values)} classes), using class 0")
        elif shap_values.ndim == 3:
            # 3D array: (n_samples, n_features, n_classes)
            # Use the first class for plotting
            shap_values_for_plot = shap_values[:, :, 0]
            print(f"[SHAP] {name} is multi-output ({shap_values.shape[2]} classes), using class 0")
        else:
            shap_values_for_plot = shap_values

        shap_values_dict[name] = shap_values_for_plot

        # Create individual beeswarm plot
        # shap.summary_plot handles figure creation internally, so we close all first
        plt.close("all")
        shap.summary_plot(
            shap_values_for_plot,
            X,
            feature_names=feature_names,
            plot_type="dot",  # "dot" is the beeswarm-style plot
            show=False,
        )
        plt.gcf().set_size_inches(10, 6)
        plt.title(f"SHAP Beeswarm: {name}")
        plt.tight_layout()
        output_path = f"{output_dir}/shap_{name}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"[SHAP] Saved: {output_path}")

    # Create combined figure showing SHAP beeswarm (dot) plots for each component
    n_components = 1 + num_experts  # gate + experts
    fig, axes = plt.subplots(1, n_components, figsize=(6 * n_components, 6))

    component_names = ["gate"] + [f"expert_{k}" for k in range(num_experts)]

    for idx, name in enumerate(component_names):
        shap_vals = shap_values_dict[name]
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)

        # Sort features by importance
        sorted_idx = np.argsort(mean_abs_shap)[::-1]
        sorted_names = [feature_names[i] for i in sorted_idx]

        ax = axes[idx]

        # Create beeswarm-style dot plot
        n_features = len(feature_names)
        for feat_rank, feat_idx in enumerate(sorted_idx):
            shap_feature = shap_vals[:, feat_idx]
            feature_values = X[:, feat_idx]

            # Normalize feature values for coloring (0 to 1)
            fv_min, fv_max = feature_values.min(), feature_values.max()
            if fv_max - fv_min > 1e-10:
                fv_norm = (feature_values - fv_min) / (fv_max - fv_min)
            else:
                fv_norm = np.zeros_like(feature_values)

            # Add jitter to y-axis to create beeswarm effect
            y_jitter = np.random.normal(0, 0.15, size=len(shap_feature))
            y_pos = feat_rank + y_jitter

            # Scatter plot with color representing feature value
            scatter = ax.scatter(
                shap_feature,
                y_pos,
                c=fv_norm,
                cmap="coolwarm",
                s=8,
                alpha=0.6,
                vmin=0,
                vmax=1,
            )

        ax.set_yticks(range(n_features))
        ax.set_yticklabels(sorted_names)
        ax.invert_yaxis()
        ax.set_xlabel("SHAP value")
        ax.set_title(f"{name}")
        ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5)

    # Add colorbar to the last subplot
    cbar = plt.colorbar(scatter, ax=axes[-1], shrink=0.6)
    cbar.set_label("Feature value\n(low → high)")

    plt.suptitle("MoE Component SHAP Beeswarm", fontsize=14, fontweight="bold")
    plt.tight_layout()
    combined_path = f"{output_dir}/moe_shap_beeswarm.png"
    plt.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved combined plot: {combined_path}")

    print("[SHAP] SHAP visualization complete.")


def generate_markdown_report(all_results: dict, config: BenchmarkConfig) -> str:
    """Generate markdown report of benchmark results."""
    lines = []
    lines.append("## Benchmark Results")
    lines.append("")
    lines.append(f"- **Optuna Trials**: {config.n_trials}")
    lines.append(f"- **CV Splits**: {config.n_splits}")
    lines.append(f"- **Boosting Rounds**: {config.num_boost_round}")
    lines.append(f"- **Seed**: {config.seed}")
    lines.append("")

    # RMSE Table
    lines.append("### RMSE Comparison")
    lines.append("")
    lines.append("| Dataset | Standard | MoE | MoE-PE | Best Improvement |")
    lines.append("|---------|----------|-----|-----------|------------------|")

    for name, results in all_results.items():
        std_rmse = results["Standard"]["rmse"]
        moe_rmse = results["MoE"]["rmse"]
        moe_pe_rmse = results["MoE-PE"]["rmse"]
        best_rmse = min(moe_rmse, moe_pe_rmse)
        improvement = (std_rmse - best_rmse) / std_rmse * 100

        # Mark the best MoE variant
        rmses = {"MoE": moe_rmse, "MoE-PE": moe_pe_rmse}
        best_key = min(rmses, key=rmses.get)

        def fmt(key, val, _best_key=best_key):
            if key == _best_key:
                return f"**{val:.4f}**"
            return f"{val:.4f}"

        lines.append(
            f"| {name} | {std_rmse:.4f} | {fmt('MoE', moe_rmse)} | {fmt('MoE-PE', moe_pe_rmse)} | {improvement:+.1f}% |"
        )

    lines.append("")
    lines.append("**Legend**: MoE = Shared tree, MoE-PE = Per-Expert tree (both search routing mode)")
    lines.append("")

    # Expert Differentiation Table
    lines.append("### Expert Differentiation (Regime Separation)")
    lines.append("")
    lines.append("| Dataset | MoE Corr | MoE-PE Corr | MoE Acc | MoE-PE Acc |")
    lines.append("|---------|----------|----------------|---------|---------------|")

    for name, results in all_results.items():
        analysis_moe = results["analysis_moe"]
        analysis_ec_pe = results["analysis_moe_pe"]

        moe_corr = f"{analysis_moe['expert_corr_min']:.2f}/{analysis_moe['expert_corr_max']:.2f}"
        ec_pe_corr = f"{analysis_ec_pe['expert_corr_min']:.2f}/{analysis_ec_pe['expert_corr_max']:.2f}"
        moe_acc = analysis_moe["regime_accuracy"]
        ec_pe_acc = analysis_ec_pe["regime_accuracy"]

        lines.append(f"| {name} | {moe_corr} | {ec_pe_corr} | {moe_acc:.1%} | {ec_pe_acc:.1%} |")

    lines.append("")
    lines.append("**Notes**:")
    lines.append("- **Expert Corr (min/max)**: Min and max pairwise correlation between expert predictions")
    lines.append("  - min: Most differentiated pair (lower = better separation)")
    lines.append("  - max: Most similar pair (if ~1.0, some experts may have collapsed)")
    lines.append(
        "- **Regime Acc**: Classification accuracy of predicted regime vs true regime (with best label permutation)"
    )
    lines.append("")

    # Selected Hyperparameters Section
    lines.append("### Selected Hyperparameters")
    lines.append("")

    for name, results in all_results.items():
        lines.append(f"#### {name}")
        lines.append("")

        # Standard GBDT params
        std_params = results["Standard"]["params"]
        lines.append("**Standard GBDT:**")
        lines.append(f"- max_depth: {std_params.get('max_depth', 'N/A')}")
        lines.append(f"- num_leaves: {std_params.get('num_leaves', 'N/A')}")
        lines.append(f"- min_data_in_leaf: {std_params.get('min_data_in_leaf', 'N/A')}")
        lines.append(f"- learning_rate: {std_params.get('learning_rate', 'N/A'):.4f}")
        lines.append("")

        # MoE params (Shared tree)
        moe_params = results["MoE"]["params"]
        moe_routing = moe_params.get("mixture_routing_mode", "token_choice")
        lines.append(f"**MoE (Shared, {moe_routing}):**")
        lines.append(f"- num_experts: {moe_params.get('mixture_num_experts', 2)}")
        lines.append(f"- routing_mode: {moe_routing}")
        lines.append(f"- max_depth: {moe_params.get('max_depth', 'N/A')}")
        lines.append(f"- num_leaves: {moe_params.get('num_leaves', 'N/A')}")
        lines.append(f"- min_data_in_leaf: {moe_params.get('min_data_in_leaf', 'N/A')}")
        lines.append(f"- learning_rate: {moe_params.get('learning_rate', 'N/A'):.4f}")
        lines.append(f"- e_step_alpha: {moe_params.get('mixture_e_step_alpha', 'N/A'):.2f}")
        lines.append(f"- gate_max_depth: {moe_params.get('mixture_gate_max_depth', 'N/A')}")
        lines.append(f"- gate_num_leaves: {moe_params.get('mixture_gate_num_leaves', 'N/A')}")
        lines.append(f"- gate_learning_rate: {moe_params.get('mixture_gate_learning_rate', 'N/A'):.4f}")
        lines.append("")

        # MoE-PE params (Per-Expert tree)
        pe_params = results["MoE-PE"]["params"]
        pe_routing = pe_params.get("mixture_routing_mode", "token_choice")
        num_experts = pe_params.get("mixture_num_experts", 2)
        lines.append(f"**MoE-PE (Per-Expert, {pe_routing}):**")
        lines.append(f"- num_experts: {num_experts}")
        lines.append(f"- routing_mode: {pe_routing}")
        lines.append(f"- gate_max_depth: {pe_params.get('mixture_gate_max_depth', 'N/A')}")
        lines.append(f"- gate_num_leaves: {pe_params.get('mixture_gate_num_leaves', 'N/A')}")
        lines.append(f"- gate_learning_rate: {pe_params.get('mixture_gate_learning_rate', 'N/A'):.4f}")

        # Extract per-expert tree params
        max_depths = [pe_params.get(f"max_depth_{k}", "?") for k in range(num_experts)]
        num_leaves = [pe_params.get(f"num_leaves_{k}", "?") for k in range(num_experts)]
        min_data = [pe_params.get(f"min_data_in_leaf_{k}", "?") for k in range(num_experts)]
        roles = [pe_params.get(f"role_{k}", "?") for k in range(num_experts)]

        # Create a table for per-expert params with role names
        lines.append("")
        lines.append("| Expert | Role | max_depth | num_leaves | min_data_in_leaf |")
        lines.append("|--------|------|-----------|------------|------------------|")
        for k in range(num_experts):
            lines.append(f"| E{k} | {roles[k]} | {max_depths[k]} | {num_leaves[k]} | {min_data[k]} |")
        lines.append("")

        lines.append(f"- learning_rate: {pe_params.get('learning_rate', 'N/A'):.4f}")
        lines.append("")

    return "\n".join(lines)


def print_final_summary(all_results: dict):
    """Print final summary table with hyperparameters."""
    print("\n" + "=" * 140)
    print("FINAL SUMMARY")
    print("=" * 140)

    # Results table with expert count
    print(
        f"\n{'Dataset':<12} {'Standard':>10} {'MoE':>10} {'MoE-PE':>12} {'Best Impr':>10} "
        f"{'MoE K':>6} {'EC-PE K':>8} {'MoE Corr':>12} {'EC-PE Corr':>12} {'MoE Acc':>8} {'EC-PE Acc':>10}"
    )
    print("-" * 140)

    for name, results in all_results.items():
        std_rmse = results["Standard"]["rmse"]
        moe_rmse = results["MoE"]["rmse"]
        moe_pe_rmse = results["MoE-PE"]["rmse"]
        best_rmse = min(moe_rmse, moe_pe_rmse)
        improvement = (std_rmse - best_rmse) / std_rmse * 100
        analysis_moe = results["analysis_moe"]
        analysis_ec_pe = results["analysis_moe_pe"]

        moe_k = analysis_moe["K"]
        pe_k = analysis_ec_pe["K"]
        moe_corr = f"{analysis_moe['expert_corr_min']:.2f}/{analysis_moe['expert_corr_max']:.2f}"
        ec_pe_corr = f"{analysis_ec_pe['expert_corr_min']:.2f}/{analysis_ec_pe['expert_corr_max']:.2f}"
        moe_acc = f"{analysis_moe['regime_accuracy']:.1%}"
        ec_pe_acc = f"{analysis_ec_pe['regime_accuracy']:.1%}"

        print(
            f"{name:<12} {std_rmse:>10.4f} {moe_rmse:>10.4f} {moe_pe_rmse:>12.4f} {improvement:>+9.1f}% "
            f"{moe_k:>6} {pe_k:>8} {moe_corr:>12} {ec_pe_corr:>12} {moe_acc:>8} {ec_pe_acc:>10}"
        )

    print("\n" + "-" * 140)
    print("K: Number of experts | Corr: Expert correlation (min/max) | Acc: Regime classification accuracy")
    print("MoE: Shared tree | MoE-PE: Per-Expert tree (both search routing mode)")
    print("=" * 140)

    # Detailed hyperparameters for each dataset
    print("\nSELECTED HYPERPARAMETERS")
    print("=" * 140)

    for name, results in all_results.items():
        print(f"\n[{name}]")

        # Standard GBDT
        std_params = results["Standard"]["params"]
        print(
            f"  Standard:  depth={std_params.get('max_depth', '?')}, leaves={std_params.get('num_leaves', '?')}, "
            f"min_data={std_params.get('min_data_in_leaf', '?')}, lr={std_params.get('learning_rate', 0):.4f}"
        )

        # MoE (Shared tree)
        moe_params = results["MoE"]["params"]
        moe_k = moe_params.get("mixture_num_experts", 2)
        moe_routing = moe_params.get("mixture_routing_mode", "token_choice")
        print(
            f"  MoE:       K={moe_k}, routing={moe_routing}, depth={moe_params.get('max_depth', '?')}, "
            f"leaves={moe_params.get('num_leaves', '?')}, min_data={moe_params.get('min_data_in_leaf', '?')}, "
            f"lr={moe_params.get('learning_rate', 0):.4f}, alpha={moe_params.get('mixture_e_step_alpha', '?'):.2f}"
        )
        print(
            f"             gate: depth={moe_params.get('mixture_gate_max_depth', '?')}, "
            f"leaves={moe_params.get('mixture_gate_num_leaves', '?')}, "
            f"lr={moe_params.get('mixture_gate_learning_rate', 0):.4f}"
        )

        # MoE-PE (Per-Expert tree)
        pe_params = results["MoE-PE"]["params"]
        pe_k = pe_params.get("mixture_num_experts", 2)
        pe_routing = pe_params.get("mixture_routing_mode", "token_choice")
        depths = [pe_params.get(f"max_depth_{k}", "?") for k in range(pe_k)]
        leaves = [pe_params.get(f"num_leaves_{k}", "?") for k in range(pe_k)]
        min_data = [pe_params.get(f"min_data_in_leaf_{k}", "?") for k in range(pe_k)]
        print(
            f"  MoE-PE:    K={pe_k}, routing={pe_routing}, "
            f"lr={pe_params.get('learning_rate', 0):.4f}, alpha={pe_params.get('mixture_e_step_alpha', '?'):.2f}"
        )
        print(
            f"             gate: depth={pe_params.get('mixture_gate_max_depth', '?')}, "
            f"leaves={pe_params.get('mixture_gate_num_leaves', '?')}, "
            f"lr={pe_params.get('mixture_gate_learning_rate', 0):.4f}"
        )
        for k in range(pe_k):
            print(f"             E{k}: depth={depths[k]}, leaves={leaves[k]}, min_data={min_data[k]}")

    print("\n" + "=" * 140)


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Benchmark: Standard GBDT vs MoE GBDT")
    parser.add_argument("--trials", type=int, default=100, help="Number of Optuna trials (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--splits", type=int, default=5, help="CV splits")
    parser.add_argument("--rounds", type=int, default=100, help="Boosting rounds")
    parser.add_argument("--no-viz", action="store_true", help="Skip visualization")
    parser.add_argument("--no-demo", action="store_true", help="Skip regime demo visualization")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP beeswarm visualization")
    parser.add_argument("--output-md", type=str, help="Output markdown file path (e.g., BENCHMARK.md)")
    # Expert collapse stopper options
    parser.add_argument(
        "--collapse-stopper", action="store_true", help="Enable expert collapse early stopping for MoE models"
    )
    parser.add_argument(
        "--corr-threshold",
        type=float,
        default=0.7,
        help="Expert correlation threshold for collapse detection (default: 0.7)",
    )
    parser.add_argument(
        "--min-expert-ratio", type=float, default=0.05, help="Minimum expert utilization ratio (default: 0.05 = 5%%)"
    )
    parser.add_argument(
        "--check-every", type=int, default=20, help="Check for collapse every N iterations (default: 20)"
    )
    parser.add_argument(
        "--min-iters", type=int, default=50, help="Minimum iterations before collapse checking (default: 50)"
    )
    args = parser.parse_args()

    config = BenchmarkConfig(
        n_trials=args.trials,
        n_splits=args.splits,
        num_boost_round=args.rounds,
        seed=args.seed,
    )

    print("=" * 70)
    print("Benchmark: Standard vs MoE (Shared) vs MoE-PE (Per-Expert)")
    print("=" * 70)
    print(f"Trials: {config.n_trials}, CV Splits: {config.n_splits}, Boost Rounds: {config.num_boost_round}")

    # Collapse stopper settings
    collapse_stopper_kwargs = {
        "corr_threshold": args.corr_threshold,
        "min_expert_ratio": args.min_expert_ratio,
        "check_every": args.check_every,
        "min_iters": args.min_iters,
        "verbose": True,
    }
    if args.collapse_stopper:
        print("Expert Collapse Stopper: ENABLED")
        print(f"  corr_threshold={args.corr_threshold}, min_expert_ratio={args.min_expert_ratio}")
        print(f"  check_every={args.check_every}, min_iters={args.min_iters}")

    all_results = {}
    synthetic_data = None  # Store for regime demo

    for name, dataset_info in DATASETS.items():
        generator = dataset_info["generator"]
        params = dataset_info["params"]
        params["seed"] = config.seed

        X, y, regime = generator(**params)
        all_results[name] = run_benchmark(
            name,
            X,
            y,
            regime,
            config,
            use_collapse_stopper=args.collapse_stopper,
            collapse_stopper_kwargs=collapse_stopper_kwargs,
        )

        # Store Synthetic data for regime demo
        if name == "Synthetic":
            synthetic_data = (X, y, regime)

    print_final_summary(all_results)

    if not args.no_viz:
        create_visualization(all_results, "examples/benchmark_results.png")

    # Regime demo on Synthetic data
    if not args.no_demo and synthetic_data is not None:
        X, y, regime = synthetic_data
        create_regime_demo(X, y, regime, config, "examples/regime_demo.png")

    # SHAP visualization on Synthetic data using optimized MoE params
    if not args.no_shap and synthetic_data is not None and "Synthetic" in all_results:
        X, y, regime = synthetic_data
        best_moe_params = all_results["Synthetic"]["MoE"]["params"]
        create_shap_visualization(X, y, config, best_moe_params, output_dir="examples")

    if args.output_md:
        md_content = generate_markdown_report(all_results, config)
        with open(args.output_md, "w") as f:
            f.write(md_content)
        print(f"\nMarkdown report saved: {args.output_md}")

    print("\nDone!")


if __name__ == "__main__":
    main()
