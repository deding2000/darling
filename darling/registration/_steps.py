"""Registration of layered DFXM volumes: between strain steps (z offset + in-plane shift) and, optionally,
between the layers of one step.

Between steps (:func:`register_steps`, the method used for grain 149):

- z: every layer keeps its stage z. Every layer pair (i of the fixed step, j of the moving step) is aligned
  in-plane by phase correlation of the interior log KAM (``z_field``) and scored by the normalised
  cross-correlation (NCC) on the overlap. The mean score as a function of the stage-z difference z_j - z_i
  peaks where the same material is seen; a parabola through the peak gives a sub-layer offset dz (um), so
  steps may have different layer spacings.
- in-plane: every fixed layer is paired with the moving layer nearest to z_i + dz, the pair is registered on
  the intensity share (``inplane_field``; 0 outside the grain) and the median shift is used.

Alternative z estimate (:func:`layer_match_matrix` + :func:`best_z_offset`): the integer layer offset with the
highest mean phase-correlation peak over the overlapping layers (no stage z needed, equal spacing assumed).

Within one step: :func:`register_volume` registers every layer onto its neighbour with a bounded, masked
NCC and separates the accumulated shifts into a linear drift (which can be real, inclined structure) and the
layer-to-layer jitter. :func:`register_layers` is the older, phase-correlation version; it needs neighbouring layers
that are nearly identical, and gives false shifts on grain 149 (layers 1 um apart).
"""

import warnings

import numpy as np

from ._phasecorr import masked_ncc, masked_ncc_shift, phase_cross_correlation, prepare, similarity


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


def _field(features, name, role):
    """The (Z, H, W) map ``name`` of a :func:`layer_features` dict (NaN outside the grain)."""
    fields = features.get("fields")
    if fields is None:                       # dict from an older layer_features: only the original fields
        fields = {"logkam": features["logkam"]}
        if "share0" in features:
            fields["share"] = features["share0"]
    if name not in fields:
        raise KeyError(f"{role} {name!r} is not in the layer features; available: {sorted(fields)} "
                       f"(add it with layer_features(..., extra_fields={{{name!r}: ...}}))")
    return fields[name]


def _z_features(features, name, min_px):
    """Per layer: the field minus its interior mean, 0 outside the interior; None for layers whose interior has
    fewer than ``min_px`` valid voxels (for "logkam" the same as layer_features' "feat")."""
    v, inner = _field(features, name, "z_field"), features["inner"]
    out = []
    for z in range(v.shape[0]):
        ok = inner[z] & np.isfinite(v[z])
        out.append(np.where(ok, v[z] - v[z][ok].mean(), 0.0) if ok.sum() >= min_px else None)
    return out


def _inplane_maps(features, name):
    """The field with 0 outside the grain (for "share" the same as layer_features' "share0")."""
    v = _field(features, name, "inplane_field")
    mask = features.get("mask")
    if mask is None:                         # older dict: "share0" is already 0 outside the grain
        return np.nan_to_num(v)
    return np.where(mask, np.nan_to_num(v), 0.0)


def register_steps(fixed, moving, z_fixed, z_moving, dz_bin=0.05, min_px=2000, upsample_factor=4,
                   z_field="logkam", inplane_field="share", min_ncc=0.35):
    """Register strain step ``moving`` onto step ``fixed``.

    Args:
        fixed, moving: :func:`layer_features` dicts of the two steps.
        z_fixed, z_moving: stage z per layer (um; NaN for padding layers). ``moving`` may be a single layer.
        dz_bin: bin width (um) of the stage-z differences when averaging the pair scores.
        min_px: minimum overlap (px) for a pair score.
        upsample_factor: sub-pixel precision of the per-pair in-plane shifts.
        z_field: field of the z search (a key of ``layer_features(...)["fields"]``: "logkam" (default), "kam",
            "share" or an extra field). Each layer pair is aligned on the mean-subtracted field in the interior 
            and scored by its NCC on the overlapping interiors.
        min_ncc: a best NCC below this is flagged ("ncc_low") and warned about: the match is probably accidental,
            e.g. because the material lies outside the fixed volume. The default is for single layers and log KAM on
            grain 149 (correct matches >= 0.42, accidental ones <= 0.30); 0 switches the check off.
        inplane_field: field of the in-plane step ("share" by default), correlated with 0 outside the grain,
             so the grain outline contributes.

    Returns:
        dict with
            "dz_um": the same material is at z_moving = z_fixed + dz_um,
            "z_offset_layers": integer d (fixed layer k <-> moving layer k + d),
            "inplane_shift_yx": (dy, dx); shifting the moving layers by it lands them on the fixed ones
                (``scipy.ndimage.shift`` / :func:`apply_shift` convention),
            "transform": (-d, dy, dx) rounded, ready for :func:`apply_shift` on the moving volume,
            "z_at_edge": True if the best dz is the first or last one covered by the layers (also warned about): the
                peak is not enclosed, so dz_um is not interpolated and the material may lie outside the fixed volume,
            "ncc_low": True if "ncc_peak" < ``min_ncc`` (also warned about); do not use the result,
            "ncc_peak", "ncc_all_pairs_median", "ncc_by_dz_um", "matched_layer_pairs", "inplane_shift_per_pair",
            "z_field", "inplane_field".
    """
    z_fixed, z_moving = np.asarray(z_fixed, float), np.asarray(z_moving, float)
    # layers are skipped by the size of their interior, as in layer_features (its min_px, else this one)
    feat_f = _z_features(fixed, z_field, fixed.get("min_px", min_px))
    feat_m = _z_features(moving, z_field, moving.get("min_px", min_px))
    A, B = _field(fixed, z_field, "z_field"), _field(moving, z_field, "z_field")
    if inplane_field == "share" and "share" not in fixed.get("fields", {"share": None}):
        inplane_field = "mask"               # no share given to layer_features: the grain mask is used instead
    P, Q = _inplane_maps(fixed, inplane_field), _inplane_maps(moving, inplane_field)
    dz_pairs, scores = [], []
    for i, fi in enumerate(feat_f):
        if fi is None or not np.isfinite(z_fixed[i]):
            continue
        for j, fj in enumerate(feat_m):
            if fj is None or not np.isfinite(z_moving[j]):
                continue
            s, _ = phase_cross_correlation(fi, fj)
            scores.append(masked_ncc(A[i], B[j], fixed["inner"][i], moving["inner"][j], s, min_px=min_px))
            dz_pairs.append(z_moving[j] - z_fixed[i])
    dz_pairs, scores = np.array(dz_pairs), np.array(scores)
    ok = np.isfinite(scores)
    if not ok.any():
        raise ValueError(f"no layer pair with a valid overlap score (z_field {z_field!r})")
    bins = np.round(dz_pairs[ok] / dz_bin) * dz_bin
    x = np.unique(bins)
    y = np.array([scores[ok][bins == v].mean() for v in x])
    k = int(np.argmax(y))
    dz_um, peak = _parabola_peak(x, y, k)
    z_at_edge = k in (0, len(x) - 1)
    if z_at_edge:
        warnings.warn(f"the best z offset ({dz_um:.2f} um) is at the end of the range covered by the layers: the "
                      "material may lie outside the fixed volume", stacklevel=2)

    ncc_low = bool(peak < min_ncc)
    if ncc_low:
        warnings.warn(f"the best NCC ({peak:.2f}) is below {min_ncc}: probably no real match, the material may lie "
                      "outside the fixed volume", stacklevel=2)

    # in-plane: each fixed layer with the moving layer nearest in material z (within half a layer spacing); a single
    # moving layer has no spacing and is paired with the nearest fixed layer, however far apart the fixed layers are
    if np.isfinite(z_moving).sum() > 1:
        max_dist = 0.5 * np.nanmedian(np.abs(np.diff(z_moving)))
    else:
        usable = [i for i, fi in enumerate(feat_f) if fi is not None and np.isfinite(z_fixed[i])]
        max_dist = np.nanmin(np.abs(np.nanmax(z_moving) - (z_fixed[usable] + dz_um))) + 1e-9
    shifts, pairs = [], []
    for i, fi in enumerate(feat_f):
        if fi is None or not np.isfinite(z_fixed[i]):
            continue
        dist = np.abs(z_moving - (z_fixed[i] + dz_um))
        if not np.isfinite(dist).any():
            continue
        j = int(np.nanargmin(dist))
        if dist[j] > max_dist or feat_m[j] is None:
            continue
        shifts.append(phase_cross_correlation(P[i], Q[j], upsample_factor=upsample_factor)[0])
        pairs.append((i, j))
    if not shifts:
        raise ValueError(f"no layer pairs within half a layer of the z offset {dz_um:.2f} um")
    shifts = np.array(shifts)
    yx = np.median(shifts, axis=0)
    d = int(np.median([j - i for i, j in pairs]))
    return {"dz_um": dz_um, "z_offset_layers": d, "inplane_shift_yx": yx,
            "transform": np.array([-d, np.round(yx[0]), np.round(yx[1])]),
            "z_at_edge": z_at_edge, "ncc_low": ncc_low, "ncc_peak": peak, "ncc_all_pairs_median": float(np.nanmedian(scores)),
            "ncc_by_dz_um": dict(zip(x.tolist(), y.tolist())),
            "matched_layer_pairs": pairs, "inplane_shift_per_pair": shifts,
            "z_field": z_field, "inplane_field": inplane_field}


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


def register_volume(features, field="logkam", max_shift=(10, 30), min_px=None, keep_drift=True, reference=None):
    """In-plane (x-y) registration of the layers within one volume (not applied; use :func:`apply_layer_shifts`
    with the returned "transform_yx", or with "transform_subpixel_yx" and ``subpixel=True``).

    Every layer is registered onto its neighbour with :func:`masked_ncc_shift` on the grain interior, and the shifts
    are accumulated over the stack. The accumulated shifts are then split into

    - a drift, linear in the layer index. Structure that is inclined to the stacking direction (walls, the grain
      boundary) moves steadily from layer to layer and looks exactly like this, so one volume cannot tell it from a
      real shear of the stack;
    - the jitter: the deviations from the drift, i.e. layers displaced with respect to the trend.

    By default only the jitter is corrected. Curved structure also ends up in the jitter.

    Args:
        features: :func:`layer_features` dict.
        field: key of ``features["fields"]`` to register on, e.g. "logkam" (default) or "share".
        max_shift: largest shift between neighbouring layers, in pixels (y, x). Choose it similar in um along both
            axes: the default is 3.3 x 3.2 um for the 0.33 x 0.11 um pixels of grain 149.
        min_px: minimum overlap (px), and minimum interior for a layer to be used (default: that of ``features``).
        keep_drift: True = correct the jitter only; False = also remove the drift, which makes inclined structure
            upright. Use False only if the drift is known to be an artefact.
        reference: layer with zero accumulated shift (default: the middle layer). Only affects "shifts_yx" and, for
            ``keep_drift=False``, the transform.

    Returns:
        dict with (all shifts (dy, dx) per layer, ``scipy.ndimage.shift`` convention)
            "transform_yx": (Z, 2) int, ready for :func:`apply_layer_shifts`,
            "transform_subpixel_yx": the same before rounding, for ``apply_layer_shifts(..., subpixel=True)``,
            "shifts_yx": (Z, 2) accumulated shifts onto the reference layer, "drift_yx" and "jitter_yx": their two
                parts (shifts = drift + jitter; the jitter has zero mean),
            "drift_per_layer_yx": slope of the drift (px / layer),
            "neighbour_ncc": (Z,) NCC with the neighbour each layer was registered onto (NaN for the first usable
                layer and for skipped layers, whose shifts are interpolated),
            "at_limit": (Z,) bool, best shift on the border of the search range (unreliable; also warned about),
            "field".
    """
    v, inner = _field(features, field, "field"), features["inner"]
    min_px = features.get("min_px", 2000) if min_px is None else min_px
    Z = v.shape[0]
    usable = [z for z in range(Z) if (inner[z] & np.isfinite(v[z])).sum() >= max(min_px, 1)]
    if not usable:
        raise ValueError(f"no layer has an interior of at least {min_px} px")
    ref = Z // 2 if reference is None else range(Z)[reference]
    ncc, at_limit = np.full(Z, np.nan), np.zeros(Z, bool)
    chain = [np.zeros(2)]
    for prev, z in zip(usable[:-1], usable[1:]):
        s, ncc[z], at_limit[z] = masked_ncc_shift(v[prev], v[z], inner[prev], inner[z], max_shift, min_px)
        if not np.isfinite(s).all():
            raise ValueError(f"layers {prev} and {z} do not overlap by {min_px} px within max_shift {max_shift}")
        chain.append(chain[-1] + s)
    if at_limit.any():
        warnings.warn(f"the shift of layer(s) {np.flatnonzero(at_limit).tolist()} is at the search limit "
                      f"{max_shift} px and unreliable", stacklevel=2)
    chain, index = np.array(chain), np.arange(Z)
    shifts = np.stack([np.interp(index, usable, chain[:, k]) for k in range(2)], axis=-1)
    shifts = shifts - shifts[ref]
    if len(usable) > 2:
        slope, offset = np.polyfit(usable, shifts[usable], 1)
    else:                                    # two layers: no way to tell jitter from drift
        slope = (shifts[usable[-1]] - shifts[usable[0]]) / max(usable[-1] - usable[0], 1)
        offset = shifts[usable[0]] - slope * usable[0]
    drift = offset + index[:, None] * slope
    jitter = shifts - drift
    transform = jitter if keep_drift else shifts
    return {"transform_yx": np.round(transform).astype(int), "transform_subpixel_yx": transform.copy(),
            "shifts_yx": shifts, "drift_yx": drift, "jitter_yx": jitter, "drift_per_layer_yx": slope, "neighbour_ncc": ncc,
            "at_limit": at_limit, "field": field}
