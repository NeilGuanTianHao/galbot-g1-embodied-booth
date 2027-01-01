"""Dimensionless validation scalar for legacy metric consumers. Raw errors stay per axis."""
import numpy as np

SCALE = "quantile_normalized_active_v1"


def normalized_mae(data, predicted, expert):
    axes = data.axes["actions"] if data.axes else list(range(data.meta["action_dim"]))
    error = np.abs(np.asarray(predicted, dtype=np.float32)[..., axes]
                   - np.asarray(expert, dtype=np.float32)[..., axes])
    if not error.size or not np.isfinite(error).all():
        raise FloatingPointError("Invalid active action errors")
    return error.mean(axis=(1, 2))

