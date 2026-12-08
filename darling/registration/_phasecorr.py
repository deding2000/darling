"""Phase correlation and overlap scores for 2D (or n-D) maps, numpy only.

``phase_cross_correlation`` follows the algorithm of ``skimage.registration.phase_cross_correlation``
(Guizar-Sicairos et al., Opt. Lett. 33, 156 (2008)): the integer peak of the phase-normalised cross power
spectrum, optionally refined to 1 / upsample_factor of a pixel by a matrix-multiply DFT around the peak.
Sign convention (as skimage and ``scipy.ndimage.shift``): shifting ``moving`` by the returned shift registers
it onto ``reference``.
"""

import numpy as np


def _upsampled_dft(data, region_size, upsample_factor, offsets):
    """Upsampled inverse DFT of ``data`` on a ``region_size``^ndim grid starting at ``offsets`` (in upsampled
    pixels), without zero-padding the whole array."""
    for n, off in list(zip(data.shape, offsets))[::-1]:
        kernel = (np.arange(region_size) - off)[:, None] * np.fft.fftfreq(n, upsample_factor)
        kernel = np.exp(-2j * np.pi * kernel)
        data = np.tensordot(kernel, data, axes=(1, -1))   # rolls the processed axis to the front
    return data


def phase_cross_correlation(reference, moving, upsample_factor=1, normalization="phase"):
    """Translation that registers ``moving`` onto ``reference``.

    Args:
        reference, moving (:obj:`numpy array`): real arrays of the same shape, finite values only (replace
            NaN before calling, e.g. with :func:`prepare`).
        upsample_factor (int): 1 = integer shift; k = shift to 1 / k of a pixel.
        normalization (str or None): "phase" (phase correlation; the peak is in [0, 1], 1 = identical up to a
            shift) or None (plain cross-correlation).

    Returns:
        shift (:obj:`numpy array`): float shift per axis.
        peak (float): height of the correlation peak (for "phase": a similarity score).
    """
    reference, moving = np.asarray(reference, float), np.asarray(moving, float)
    if reference.shape != moving.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {moving.shape}")
    product = np.fft.fftn(reference) * np.conj(np.fft.fftn(moving))
    if normalization == "phase":
        product /= np.maximum(np.abs(product), 100 * np.finfo(float).eps)
    elif normalization is not None:
        raise ValueError("normalization must be 'phase' or None")
    cc = np.abs(np.fft.ifftn(product))
    peak_idx = np.unravel_index(np.argmax(cc), cc.shape)
    peak = float(cc[peak_idx])
    shape = np.array(cc.shape)
    shift = np.array(peak_idx, float)
    wrap = shift > np.fix(shape / 2)
    shift[wrap] -= shape[wrap]

    if upsample_factor > 1:
        shift = np.round(shift * upsample_factor) / upsample_factor
        region = int(np.ceil(upsample_factor * 1.5))
        centre = np.fix(region / 2.0)
        offsets = centre - shift * upsample_factor
        ucc = np.abs(np.conj(_upsampled_dft(np.conj(product), region, upsample_factor, offsets)))
        up_idx = np.unravel_index(np.argmax(ucc), ucc.shape)
        shift = shift + (np.array(up_idx, float) - centre) / upsample_factor
        peak = float(ucc[up_idx]) / product.size
    return shift, peak


def prepare(image, mask=None, window=False):
    """Mean-subtracted copy of ``image`` with NaN (and voxels outside ``mask``) set to 0, optionally multiplied
    by a Hann window to suppress the edges in the periodic FFT."""
    a = np.asarray(image, float).copy()
    valid = np.isfinite(a) if mask is None else (np.asarray(mask, bool) & np.isfinite(a))
    if valid.any():
        a -= a[valid].mean()
    a[~valid] = 0.0
    if window:
        for ax, n in enumerate(a.shape):
            shape = [1] * a.ndim
            shape[ax] = n
            a = a * np.hanning(n).reshape(shape)
    return a


def similarity(a, b, window=True):
    """Phase-correlation peak between two maps (NaN-safe): ~1 = the same map up to a shift, ~0 = unrelated."""
    return phase_cross_correlation(prepare(a, window=window), prepare(b, window=window))[1]


def overlap(A, B, shift):
    """The parts ``A[p + s]`` and ``B[p]`` that overlap for an integer 2D shift ``s = (dy, dx)``."""
    H, W = A.shape[:2]
    dy, dx = int(round(shift[0])), int(round(shift[1]))
    return (A[max(0, dy):min(H, H + dy), max(0, dx):min(W, W + dx)],
            B[max(0, -dy):min(H, H - dy), max(0, -dx):min(W, W - dx)])


def masked_ncc(A, B, mask_A, mask_B, shift, min_px=2000):
    """Normalised cross-correlation of A and B on the voxels inside both masks after the integer shift
    (``overlap`` convention); NaN when fewer than ``min_px`` voxels overlap."""
    a, b = overlap(A, B, shift)
    ma, mb = overlap(mask_A, mask_B, shift)
    ok = ma & mb & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_px:
        return np.nan
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denom) if denom > 0 else np.nan
