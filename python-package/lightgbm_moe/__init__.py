# coding: utf-8
"""LightGBM-MoE for residual expert regression and probabilistic regime switching.

Based on LightGBM, Light Gradient Boosting Machine.
Original contributors: https://github.com/lightgbm-org/LightGBM/graphs/contributors.
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# .basic is intentionally loaded as early as possible, to dlopen() lib_lightgbm.{dll,dylib,so}
# and its dependencies as early as possible
from .basic import Booster, Dataset, EvalResult, Sequence, register_logger
from .callback import EarlyStopException, early_stopping, log_evaluation, record_evaluation, reset_parameter
from .engine import CVBooster, cv, train
from .residual import ExpertRegressor, fit_experts

try:
    from .sklearn import LGBMClassifier, LGBMModel, LGBMRanker, LGBMRegressor
except ImportError:
    pass
try:
    from .plotting import create_tree_digraph, plot_importance, plot_metric, plot_split_value_histogram, plot_tree
except ImportError:
    pass
try:
    from .dask import DaskLGBMClassifier, DaskLGBMRanker, DaskLGBMRegressor
except ImportError:
    pass

from ._adaptive import AdaptiveStream
from ._monitor import ExpertMonitor
from ._regime_growth import fit_adaptive_regimes
from ._regime_model import AdaptiveRegimeFilter, AdaptiveRegimeRegressor
from ._regimes import fit_regimes
from ._switching import PredictiveDistribution, SwitchingFilter, SwitchingRegressor
from .auto_k import select_num_experts
from .diagnostics import diagnose_moe

try:
    from .viz import RegimeEvolutionRecorder
except ImportError:
    # matplotlib only required when actually plotting
    pass

_version_path = Path(__file__).resolve().parent / "VERSION.txt"
if _version_path.is_file():
    __version__ = _version_path.read_text(encoding="utf-8").strip()
else:
    try:
        __version__ = version("lightgbm-moe")
    except PackageNotFoundError:
        __version__ = "unknown"

__all__ = [
    "Dataset",
    "Booster",
    "CVBooster",
    "Sequence",
    "register_logger",
    "train",
    "fit_experts",
    "fit_regimes",
    "fit_adaptive_regimes",
    "AdaptiveRegimeRegressor",
    "AdaptiveRegimeFilter",
    "ExpertRegressor",
    "ExpertMonitor",
    "AdaptiveStream",
    "PredictiveDistribution",
    "SwitchingRegressor",
    "SwitchingFilter",
    "cv",
    "LGBMModel",
    "LGBMRegressor",
    "LGBMClassifier",
    "LGBMRanker",
    "DaskLGBMRegressor",
    "DaskLGBMClassifier",
    "DaskLGBMRanker",
    "log_evaluation",
    "record_evaluation",
    "reset_parameter",
    "early_stopping",
    "EarlyStopException",
    "EvalResult",
    "plot_importance",
    "plot_split_value_histogram",
    "plot_metric",
    "plot_tree",
    "create_tree_digraph",
    "diagnose_moe",
    "select_num_experts",
    "RegimeEvolutionRecorder",
]


# Optional integrations are unavailable in a minimal NumPy/SciPy install.
__all__ = [name for name in __all__ if name in globals()]
