"""Helpers for chance tests on binding data: a 15-minute grid, time-weighted quantiles and circular time shifts."""
import numpy as np

QUARTERS_PER_DAY = 96


def grid_index(duration):
    """Row i of the 15-minute grid -> market interval it comes from. An hourly interval becomes 4 identical rows.

    A plain average over the grid is then the time-weighted support, and a shift by k rows is an exact shift in time.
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
    """Circular shift of all rows by one random offset of at least min_days from either end."""
    low = min_days*QUARTERS_PER_DAY
    return np.roll(X, int(rng.integers(low, len(X)-low+1)), axis=0)


def shift_within_month(X, blocks, min_days, rng, per_column=False):
    """Circular shift inside each calendar month; the month's counts per column stay unchanged.

    With per_column every column gets its own offset, which breaks the alignment between columns. Offsets are at least
    min_days, or a quarter of a short month.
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
    """p-value of a statistic that reached its observed value in `exceed` of `reps` shifted copies (the observed one counts once)."""
    return (1 + np.asarray(exceed))/(1 + reps)
