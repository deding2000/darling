"""Applying shifts, by default without interpolation.

Interpolating shifts (``scipy.ndimage.shift``) spread NaN into the voxels next to it, which removes the grain
outline and whole thin volumes; label volumes must not be interpolated at all. Hence exact integer shifts.
The in-plane shifts of single layers are often below a pixel; for those :func:`apply_layer_shifts` has an optional
sub-pixel mode, which interpolates float maps only and avoids the spreading NaN.
Convention (as ``scipy.ndimage.shift``): ``out[p] = volume[p - shift]``.
"""

import numpy as np
from scipy import ndimage as ndi

from ._features import nearest_fill


def apply_shift(volume, shift, fill=np.nan):
    """Integer shift of the leading ``len(shift)`` axes of ``volume`` (trailing axes, e.g. channels, untouched);
    voxels shifted in from outside get ``fill``. ``shift`` is rounded to integers.

    The default fill NaN only exists for float (and complex) volumes. For volumes that cannot hold NaN it is
    replaced by "empty": 0 for integer volumes (e.g. labels) and False for boolean volumes (e.g. masks).
    Without this, NaN would be cast by numpy, and ``bool(nan)`` is True: the shifted-in voxels of a mask would
    be marked as inside."""
    volume = np.asarray(volume)
    shift = [int(round(s)) for s in shift]
    if isinstance(fill, float) and np.isnan(fill):
        if volume.dtype == bool:
            fill = False
        elif np.issubdtype(volume.dtype, np.integer):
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


def _apply_sub_pixel_shift(image, shift, fill, order):
    """Sub-pixel (dy, dx) shift of a float (H, W) map. The gaps are filled with the nearest valid voxel before the
    interpolation, and the valid region itself is moved by whole pixels, so NaN neither spreads nor leaks in."""
    valid = np.isfinite(image)
    if not valid.any() or np.all(np.asarray(shift) == np.round(shift)):
        return apply_shift(image, shift, fill)
    moved = ndi.shift(nearest_fill(image, valid), shift, order=order, mode="nearest")
    return np.where(apply_shift(valid, shift), moved, np.asarray(fill, image.dtype))


def apply_layer_shifts(volume, shifts_yx, fill=np.nan, subpixel=False, order=1):
    """Shift every layer of a (Z, H, W[, C]) volume in-plane by its own (dy, dx) (``shifts_yx``: (Z, 2)).

    By default the shifts are rounded to whole pixels and the values are copied exactly. ``subpixel=True`` applies
    the fractional part too, by spline interpolation of the given ``order`` (1 = linear, 3 = cubic):

    - only for float volumes of continuous quantities (chi, mu, a share, ...). Boolean and integer volumes (masks,
      labels) still move by whole pixels;
    - voxels that are NaN stay out of the interpolation, and the outline moves by whole pixels, so it is the same as
      without ``subpixel`` and agrees with a mask shifted by the same call;
    - interpolation smooths, most for half-pixel shifts and for linear interpolation, hence differently from layer to
      layer. Quantities sensitive to this (KAM) are lowered. Shift the orientations first and compute the KAM from
      the result, and interpolate only once: add up several shifts instead of applying them one after the other.
    """
    volume, shifts_yx = np.asarray(volume), np.asarray(shifts_yx)
    if len(shifts_yx) != len(volume):
        raise ValueError(f"{len(shifts_yx)} shifts for {len(volume)} layers")
    if not subpixel or not np.issubdtype(volume.dtype, np.floating):
        return np.stack([apply_shift(layer, s, fill) for layer, s in zip(volume, shifts_yx)])
    out = np.empty_like(volume)
    for z, s in enumerate(shifts_yx):
        for c in np.ndindex(volume.shape[3:]):
            out[(z, ..., *c)] = _apply_sub_pixel_shift(volume[(z, ..., *c)], s, fill, order)
    return out


def pad_layers(volume, n_layers, fill=np.nan):
    """Append ``fill`` layers so the volume has ``n_layers`` layers (steps with different layer counts can then be
    stacked); also returns the number of layers added."""
    volume = np.asarray(volume)
    extra = n_layers - volume.shape[0]
    if extra < 0:
        raise ValueError(f"volume has {volume.shape[0]} layers, more than {n_layers}")
    pad = np.full((extra,) + volume.shape[1:], fill, dtype=np.result_type(volume, type(fill)))
    return np.concatenate([volume, pad]), extra
