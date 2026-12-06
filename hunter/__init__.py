"""Research-grade TESS Exoplanet Discovery & Vetting Suite."""

import os as _os

_mpl_dir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), ".mplconfig")
_os.makedirs(_mpl_dir, exist_ok=True)
_os.environ.setdefault("MPLCONFIGDIR", _mpl_dir)

__version__ = "2.0.0"

from .config import DEFAULT_CONFIG, SURVEY_PRESETS, WIDEN_BOUNDS, build_config

__all__ = [
    "__version__",
    "DEFAULT_CONFIG",
    "SURVEY_PRESETS",
    "WIDEN_BOUNDS",
    "build_config",
]
