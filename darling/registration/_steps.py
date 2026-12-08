"""Registration of layered DFXM volumes: between strain steps (z offset + in-plane shift) and, optionally,
between the layers of one step.

Between steps (:func:`register_steps`, the method used for grain 149):

- z: every layer keeps its stage z. Every layer pair (i of the fixed step, j of the moving step) is aligned
  in-plane by phase correlation of the interior log KAM and scored by the normalised cross-correlation (NCC)
  on the overlap. The mean score as a function of the stage-z difference z_j - z_i peaks where the same
  material is seen; a parabola through the peak gives a sub-layer offset dz (um), so steps may have different
  layer spacings.
- in-plane: every fixed layer is paired with the moving layer nearest to z_i + dz, the pair is registered on
  the intensity share (0 outside the grain) and the median shift is used.

Alternative z estimate (:func:`layer_match_matrix` + :func:`best_z_offset`): the integer layer offset with the
highest mean phase-correlation peak over the overlapping layers (no stage z needed, equal spacing assumed).

Within one step (:func:`register_layers`): in-plane shift of every layer onto a reference layer. Optional; for
grain 149 the layers were left as measured, since the estimated shifts were dominated by the grain outline.
"""

import numpy as np

from ._phasecorr import masked_ncc, phase_cross_correlation, prepare, similarity


def layer_match_matrix(vol_a, vol_b, channel=None, window=True):
    """M[k, j] = phase-correlation peak (:func:`similarity`) of layer k of ``vol_a`` and layer j of ``vol_b``.
    Volumes are (Z, H, W) or (Z, H, W, C); ``channel`` picks one channel of the latter."""
    if channel is not None:
        vol_a, vol_b = vol_a[..., channel], vol_b[..., channel]
    return np.array([[similarity(a, b, window=window) for b in vol_b] for a in vol_a])


def best_z_offset(match, min_overlap=3):
    """Integer offset d (layer k of A <-> layer k + d of B) with the highest mean of ``match`` over the
    overlapping layer pairs, among offsets with at least ``min_overlap`` pairs.
    Returns d and {offset: mean score}."""
    n_a, n_b = match.shape
    scores = {}
    for d in range(-(n_a - min_overlap), n_b - min_overlap + 1):
        vals = [match[k, k + d] for k in range(n_a) if 0 <= k + d < n_b]
        if len(vals) >= min_overlap:
            scores[d] = float(np.mean(vals))
    if not scores:
        raise ValueError(f"no offset with {min_overlap} overlapping layers ({n_a} vs {n_b} layers)")
    return max(scores, key=scores.get), scores


def _parabola_peak(x, y, k):
    """Sub-bin position and height of the maximum y[k] from a parabola through bins k-1, k, k+1."""
    if 0 < k < len(x) - 1:
        c = np.polyfit(x[k - 1:k + 2], y[k - 1:k + 2], 2)
        if c[0] < 0:
            xp = float(np.clip(-c[1] / (2 * c[0]), x[k - 1], x[k + 1]))
            return xp, float(np.polyval(c, xp))
    return float(x[k]), float(y[k])


def register_steps(fixed, moving, z_fixed, z_moving, dz_bin=0.05, min_px=2000, upsample_factor=4):
    """Register strain step ``moving`` onto step ``fixed``.

    Args:
        fixed, moving: :func:`layer_features` dicts of the two steps.
        z_fixed, z_moving: stage z per layer (um; NaN for padding layers).
        dz_bin: bin width (um) of the stage-z differences when averaging the pair scores.
        min_px: minimum overlap (px) for a pair score.
        upsample_factor: sub-pixel precision of the per-pair in-plane shifts.

    Returns:
        dict with
            "dz_um": the same material is at z_moving = z_fixed + dz_um,
            "z_offset_layers": integer d (fixed layer k <-> moving layer k + d),
            "inplane_shift_yx": (dy, dx); shifting the moving layers by it lands them on the fixed ones
                (``scipy.ndimage.shift`` / :func:`apply_shift` convention),
            "transform": (-d, dy, dx) rounded, ready for :func:`apply_shift` on the moving volume,
            "ncc_peak", "ncc_all_pairs_median", "ncc_by_dz_um", "matched_layer_pairs", "inplane_shift_per_pair".
    """
    z_fixed, z_moving = np.asarray(z_fixed, float), np.asarray(z_moving, float)
    dz_pairs, scores = [], []
    for i, fi in enumerate(fixed["feat"]):
        if fi is None or not np.isfinite(z_fixed[i]):
            continue
        for j, fj in enumerate(moving["feat"]):
            if fj is None or not np.isfinite(z_moving[j]):
                continue
            s, _ = phase_cross_correlation(fi, fj)
            scores.append(masked_ncc(fixed["logkam"][i], moving["logkam"][j], fixed["inner"][i],
                                     moving["inner"][j], s, min_px=min_px))
            dz_pairs.append(z_moving[j] - z_fixed[i])
    dz_pairs, scores = np.array(dz_pairs), np.array(scores)
    ok = np.isfinite(scores)
    if not ok.any():
        raise ValueError("no layer pair with a valid overlap score")
    bins = np.round(dz_pairs[ok] / dz_bin) * dz_bin
    x = np.unique(bins)
    y = np.array([scores[ok][bins == v].mean() for v in x])
    dz_um, peak = _parabola_peak(x, y, int(np.argmax(y)))

    # in-plane: each fixed layer with the moving layer nearest in material z (within half a layer spacing)
    spacing = np.nanmedian(np.abs(np.diff(z_moving))) if np.isfinite(z_moving).sum() > 1 else 1.0
    shifts, pairs = [], []
    for i, fi in enumerate(fixed["feat"]):
        if fi is None or not np.isfinite(z_fixed[i]):
            continue
        dist = np.abs(z_moving - (z_fixed[i] + dz_um))
        if not np.isfinite(dist).any():
            continue
        j = int(np.nanargmin(dist))
        if dist[j] > 0.5 * spacing or moving["feat"][j] is None:
            continue
        shifts.append(phase_cross_correlation(fixed["share0"][i], moving["share0"][j],
                                              upsample_factor=upsample_factor)[0])
        pairs.append((i, j))
    if not shifts:
        raise ValueError(f"no layer pairs within half a layer of the z offset {dz_um:.2f} um")
    shifts = np.array(shifts)
    yx = np.median(shifts, axis=0)
    d = int(np.median([j - i for i, j in pairs]))
    return {"dz_um": dz_um, "z_offset_layers": d, "inplane_shift_yx": yx,
            "transform": np.array([-d, np.round(yx[0]), np.round(yx[1])]),
            "ncc_peak": peak, "ncc_all_pairs_median": float(np.nanmedian(scores)),
            "ncc_by_dz_um": dict(zip(x.tolist(), y.tolist())),
            "matched_layer_pairs": pairs, "inplane_shift_per_pair": shifts}


def register_layers(volume, reference=None, channel=None, mask=None, upsample_factor=1, chained=False,
                    min_px=100, window=True):
    """In-plane shifts that register every layer of one step onto a reference layer (not applied; use
    :func:`apply_layer_shifts`).

    Args:
        volume: (Z, H, W) feature (e.g. log KAM, the share, chi) or (Z, H, W, C) with ``channel``.
        reference: index of the reference layer (default: the middle layer, Z // 2).
        mask: (Z, H, W) voxels to use (default: finite voxels); masking keeps the grain outline from dominating.
        chained: True = register each layer onto its neighbour towards the reference and accumulate the shifts
            (better when the structure changes along z); False = every layer directly onto the reference.
        min_px: layers with fewer valid voxels get a zero shift.
        window: multiply by a Hann window before correlating. Needed when the maps fill the frame: the FFT treats
            them as periodic, and the jump between opposite edges, the same in every layer, gives a strong false
            peak at zero shift.

    Returns:
        shifts (Z, 2) float (dy, dx) and peaks (Z,) phase-correlation peak per estimate (NaN where skipped).
    """
    v = np.asarray(volume, float)
    if channel is not None:
        v = v[..., channel]
    Z = v.shape[0]
    ref = Z // 2 if reference is None else reference
    mask = np.isfinite(v) if mask is None else (np.asarray(mask, bool) & np.isfinite(v))
    imgs = [prepare(v[z], mask[z], window=window) if mask[z].sum() >= min_px else None for z in range(Z)]
    shifts, peaks = np.zeros((Z, 2)), np.full(Z, np.nan)
    if imgs[ref] is None:
        raise ValueError(f"reference layer {ref} has fewer than {min_px} valid voxels")
    for direction in (-1, 1):
        prev = ref
        for z in range(ref + direction, -1 if direction < 0 else Z, direction):
            if imgs[z] is None:
                continue
            target = prev if chained else ref
            s, p = phase_cross_correlation(imgs[target], imgs[z], upsample_factor=upsample_factor)
            shifts[z] = s + (shifts[target] if chained else 0)
            peaks[z] = p
            prev = z
    return shifts, peaks
