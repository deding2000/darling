"""Per-layer registration features from darling property maps.

- ``intensity_share``: S0 / (S0 + S1) of the two strongest peaks (``sum_intensity`` of ``darling.properties.peaks``);
  it marks the regions where a second orientation component is strong, and is smooth inside the grain.
- ``kam_per_layer``: 2D KAM of every layer (``darling.transforms.kam``), with the outside of the grain filled by the
  nearest valid value first so the grain outline does not show up as a ring of high KAM.
- ``layer_features``: what :func:`register_steps` needs: log KAM, the grain interior and the mean-subtracted log
  KAM inside it per layer, and the share (0 outside the grain).

Volumes are stacks of 2D maps: (Z, H, W) for scalars, (Z, H, W, C) for vector properties (e.g. chi, mu).
NaN marks voxels outside the grain / without signal.
"""

import numpy as np
from scipy import ndimage as ndi

from darling.transforms import kam as _kam


def intensity_share(sum_intensity, eps=1e-9):
    """S0 / (S0 + S1) of the two strongest peaks, from a ``sum_intensity`` peak feature of shape (..., n_peaks),
    n_peaks >= 2. NaN in the input counts as 0 intensity."""
    s = np.nan_to_num(np.asarray(sum_intensity, float)[..., :2])
    return s[..., 0] / np.maximum(s[..., 0] + s[..., 1], eps)


def intensity_share_all_peaks(sum_intensity, eps=1e-9):
    """S0 / (S0 + S1 + ...) from a ``sum_intensity`` peak feature of shape (..., n_peaks), n_peaks >= 2.
    NaN in the input counts as 0 intensity."""
    s = np.nan_to_num(np.asarray(sum_intensity, float))
    return s[..., 0] / np.maximum(np.sum(s, axis=-1), eps)


def valid_mask(volume):
    """True where every channel is finite: (Z, H, W) from (Z, H, W[, C])."""
    v = np.asarray(volume)
    return np.isfinite(v) if v.ndim == 3 else np.all(np.isfinite(v), axis=-1)


def nearest_fill(image, mask):
    """``image`` with the voxels outside ``mask`` replaced by the nearest voxel inside it."""
    idx = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return image[tuple(idx)]


def kam_per_layer(volume, mask=None, size=(3, 3), min_px=100):
    """2D KAM of every layer of a (Z, H, W[, C]) property volume, NaN outside ``mask`` and for layers with fewer
    than ``min_px`` valid voxels. ``size`` is the (y, x) kernel; for anisotropic pixels choose it so the kernel
    is roughly square in microns (grain 149: (3, 9) for 0.33 x 0.11 um pixels)."""
    volume = np.asarray(volume, float)
    if volume.ndim == 3:
        volume = volume[..., None]
    mask = valid_mask(volume) if mask is None else np.asarray(mask, bool)
    out = np.full(mask.shape, np.nan)
    for z in range(mask.shape[0]):
        if mask[z].sum() < min_px:
            continue
        filled = np.stack([nearest_fill(volume[z, ..., c], mask[z]) for c in range(volume.shape[-1])], axis=-1)
        k = _kam(filled if filled.shape[-1] > 1 else filled[..., 0], size=size)
        out[z] = np.where(mask[z], k, np.nan)
    return out


def layer_features(volume, share=None, mask=None, inner_px=5, kam_size=(3, 3), min_px=2000, kam_floor=1e-4,
                   extra_fields=None):
    """Per-layer inputs for :func:`register_steps`.

    Args:
        volume: (Z, H, W[, C]) property volume (e.g. median-filtered mean chi, mu); NaN outside the grain.
        share: (Z, H, W) intensity share (or None: then the in-plane step registration uses the grain mask).
        mask: (Z, H, W) grain mask; default: finite voxels of ``volume``.
        inner_px: the interior is the mask eroded by this many pixels (drops the outline from the z matching).
        kam_size: KAM kernel (y, x).
        min_px: layers with a smaller interior get ``feat = None`` and are skipped.
        kam_floor: KAM values below this are raised to it before the log.
        extra_fields: optional dict name -> (Z, H, W) map, e.g.
            ``{"share_all": intensity_share_all_peaks(sum_intensity)}``; added to "fields" (NaN outside the grain)
            so :func:`register_steps` can use them as ``z_field`` / ``inplane_field``.

    Returns:
        dict with
            "fields": {name: (Z, H, W) map, NaN outside the grain} with "kam", "logkam", "share" (if given),
                "mask" (the grain mask as 0 / 1) and the extra fields: the maps :func:`register_steps` can use,
            "mask" (Z, H, W) bool grain mask, "inner" (Z, H, W) bool interior, "min_px",
            and, as before, "logkam" (Z, H, W), "feat" (list of 2D arrays or None: mean-subtracted log KAM in the
            interior, 0 elsewhere) and "share0" (Z, H, W; share or mask, 0 outside the grain).
    """
    mask = valid_mask(volume) if mask is None else np.asarray(mask, bool)
    kam = kam_per_layer(volume, mask, kam_size)
    logkam = np.log(np.maximum(kam, kam_floor))
    inner = np.stack([ndi.binary_erosion(m, iterations=inner_px) if inner_px > 0 else m for m in mask])
    feat = [np.where(inner[z], logkam[z] - np.nanmean(logkam[z][inner[z]]), 0.0) if inner[z].sum() >= min_px
            else None for z in range(mask.shape[0])]
    base = mask.astype(float) if share is None else np.nan_to_num(np.asarray(share, float))
    fields = {"kam": kam, "logkam": logkam, "mask": np.where(mask, 1.0, np.nan)}
    if share is not None:
        fields["share"] = np.where(mask, np.asarray(share, float), np.nan)
    for name, v in (extra_fields or {}).items():
        v = np.asarray(v, float)
        if v.shape != mask.shape:
            raise ValueError(f"extra field {name!r} has shape {v.shape}, expected {mask.shape}")
        fields[name] = np.where(mask, v, np.nan)
    return {"fields": fields, "mask": mask, "inner": inner, "min_px": min_px,
            "logkam": logkam, "feat": feat, "share0": np.where(mask, base, 0.0)}
