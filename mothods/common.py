"""Shared input loading and helpers for the project methods."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


def load_binding():
    matrix = pd.read_csv(DATA / "binding_matrix.csv", index_col="timestamp", parse_dates=["timestamp"])
    intervals = pd.read_csv(DATA / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
    if not matrix.index.equals(intervals.index) or matrix.index.has_duplicates:
        raise ValueError("Binding matrix and interval timestamps must match uniquely")
    if not matrix.dtypes.eq(bool).all() or not intervals.duration_hours.isin([1., .25]).all():
        raise ValueError("Expected boolean bindings and hourly/quarter-hourly durations")
    return matrix, intervals.duration_hours


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, cumulative[-1] / 2)]
