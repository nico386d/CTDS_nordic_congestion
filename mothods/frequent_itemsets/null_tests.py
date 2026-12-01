"""Helpers for the chance tests: a 15-minute grid, time-weighted quantiles and circular time shifts."""
import numpy as np

QUARTERS_PER_DAY = 96


def grid_index(duration):
    """For each row of a 15-minute grid, the index of the market interval it comes from (hourly intervals appear 4 times).

    On this grid a plain average is the time-weighted support, and shifting by k rows shifts by k quarter-hours.
    """
    units = np.rint(np.asarray(duration, float)*4).astype(int)
    if not np.isin(units, [1, 4]).all():
        raise ValueError("Durations must be 0.25 or 1 hour")
    return np.repeat(np.arange(len(units)), units)


def month_blocks(timestamps, grid):
    """Grid rows of each UTC calendar month, in time order."""
    months = timestamps[grid].strftime("%Y-%m").to_numpy()
    return [np.flatnonzero(months == month) for month in dict.fromkeys(months)]


def time_weighted_quantile(values, weights, q):
    order = np.argsort(values)
    return values[order][np.searchsorted(np.cumsum(weights[order])/weights.sum(), q)]


def shift_whole_period(X, min_days, rng):
    """Circular shift of all rows by one random offset, at least min_days from either end."""
    low = min_days*QUARTERS_PER_DAY
    return np.roll(X, int(rng.integers(low, len(X)-low+1)), axis=0)


def shift_within_month(X, blocks, min_days, rng, per_column=False):
    """Circular shift inside each calendar month, so every column keeps its monthly count.

    With per_column each column gets its own offset, which breaks the alignment between columns. The offset is at least
    min_days, or a quarter of the month if the month is shorter.
    """
    shifted = np.empty_like(X)
    for block in blocks:
        n = len(block)
        low = min(min_days*QUARTERS_PER_DAY, n//4)
        if not per_column:
            shifted[block] = np.roll(X[block], int(rng.integers(low, n-low+1)), axis=0)
            continue
        offsets = rng.integers(low, n-low+1, size=X.shape[1])
        rows = (np.arange(n)[:, None] + offsets[None, :]) % n
        shifted[block] = np.take_along_axis(X[block], rows, axis=0)
    return shifted


def empirical_p(exceed, reps):
    """p-value when `exceed` of `reps` shifted copies reached the observed value (the observed value counts as one more copy)."""
    return (1 + np.asarray(exceed))/(1 + reps)
