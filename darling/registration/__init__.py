"""Registration of layered DFXM property volumes (draft of a ``darling.registration`` module).

A layered scan gives a stack of 2D property maps (Z, H, W[, C]), one per stage-z position. Between strain steps
the sample drifts, so the same material appears at a different stage z and in-plane position; this module
estimates that offset from the maps themselves.

Typical use (between two strain steps):

.. code-block:: python

    import numpy as np
    from darling import registration as reg

    # orientation maps (Z, H, W, 2), NaN outside the grain; peak sum_intensity (Z, H, W, n_peaks); stage z (um)
    fa = reg.layer_features(ori_a, share=reg.intensity_share(sumI_a), kam_size=(3, 9))
    fb = reg.layer_features(ori_b, share=reg.intensity_share(sumI_b), kam_size=(3, 9))
    r = reg.register_steps(fa, fb, z_a_um, z_b_um)
    ori_b_on_a = reg.apply_shift(ori_b, r["transform"])        # (layers, y, x) integer shift, NaN fill

Modules:
    _phasecorr  numpy phase correlation (as skimage.registration.phase_cross_correlation), overlap NCC
    _features   intensity share, per-layer KAM, register_steps inputs
    _steps      register_steps (z offset + in-plane shift between steps), layer matching, register_layers
    _shift      exact integer shifts (no interpolation; safe for NaN and label volumes)
"""

from ._features import intensity_share, kam_per_layer, layer_features, nearest_fill, valid_mask
from ._phasecorr import masked_ncc, overlap, phase_cross_correlation, prepare, similarity
from ._shift import apply_layer_shifts, apply_shift, pad_layers
from ._steps import best_z_offset, layer_match_matrix, register_layers, register_steps

__all__ = [
    "phase_cross_correlation",
    "prepare",
    "similarity",
    "overlap",
    "masked_ncc",
    "intensity_share",
    "valid_mask",
    "nearest_fill",
    "kam_per_layer",
    "layer_features",
    "register_steps",
    "layer_match_matrix",
    "best_z_offset",
    "register_layers",
    "apply_shift",
    "apply_layer_shifts",
    "pad_layers",
]
