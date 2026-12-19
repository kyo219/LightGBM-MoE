"""Shared benchmark datasets and experiment settings."""

from dataclasses import dataclass

import numpy as np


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
