"""Applying shifts without interpolation.

Interpolating shifts (``scipy.ndimage.shift``) spread NaN into the voxels next to it, which removes the grain
outline and whole thin volumes; label volumes must not be interpolated at all. Hence exact integer shifts.
Convention (as ``scipy.ndimage.shift``): ``out[p] = volume[p - shift]``.
"""

import numpy as np


def apply_shift(volume, shift, fill=np.nan):
    """Integer shift of the leading ``len(shift)`` axes of ``volume`` (trailing axes, e.g. channels, untouched);
    voxels shifted in from outside get ``fill``. ``shift`` is rounded to integers."""
    volume = np.asarray(volume)
    shift = [int(round(s)) for s in shift]
    if np.issubdtype(volume.dtype, np.integer) and isinstance(fill, float) and np.isnan(fill):
        fill = 0
    out = np.full_like(volume, fill)
    src, dst = [], []
    for s, n in zip(shift, volume.shape):
        if abs(s) >= n:
            return out
        src.append(slice(max(-s, 0), n - max(s, 0)))
        dst.append(slice(max(s, 0), n + min(s, 0)))
    out[tuple(dst)] = volume[tuple(src)]
    return out


def apply_layer_shifts(volume, shifts_yx, fill=np.nan):
    """Shift every layer of a (Z, H, W[, C]) volume in-plane by its own integer (dy, dx) (``shifts_yx``: (Z, 2))."""
    return np.stack([apply_shift(layer, s, fill) for layer, s in zip(volume, np.asarray(shifts_yx))])


def pad_layers(volume, n_layers, fill=np.nan):
    """Append ``fill`` layers so the volume has ``n_layers`` layers (steps with different layer counts can then be
    stacked); also returns the number of layers added."""
    volume = np.asarray(volume)
    extra = n_layers - volume.shape[0]
    if extra < 0:
        raise ValueError(f"volume has {volume.shape[0]} layers, more than {n_layers}")
    pad = np.full((extra,) + volume.shape[1:], fill, dtype=np.result_type(volume, type(fill)))
    return np.concatenate([volume, pad]), extra
