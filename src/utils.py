"""
Utility functions for the ETF trend classification replication.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Global random seed
RANDOM_SEED = 42


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    """
    Set global random seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.
    """
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.debug(f"Set global random seed to {seed}.")


def save_json(data: Any, path: Path) -> None:
    """
    Save data as JSON, converting numpy types to Python native types.

    Parameters
    ----------
    data : Any
        Data to serialize.
    path : Path
        Output file path.
    """
    def convert(obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Series):
            return obj.tolist()
        return obj

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj: Any) -> Any:
            return convert(obj)

    with open(path, "w") as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)
    logger.debug(f"Saved JSON to {path}.")


def load_json(path: Path) -> Any:
    """Load JSON from file."""
    with open(path) as f:
        return json.load(f)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a standard format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def results_dir() -> Path:
    """Return the results directory path."""
    return Path(__file__).parent.parent / "results"


def data_dir() -> Path:
    """Return the data directory path."""
    return Path(__file__).parent.parent / "data"
