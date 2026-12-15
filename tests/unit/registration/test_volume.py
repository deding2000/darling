import unittest
import warnings

import numpy as np
from scipy import ndimage as ndi

from darling.registration import (
    apply_layer_shifts,
    apply_shift,
    layer_features,
    masked_ncc,
    masked_ncc_shift,
    register_volume,
)


def _grain(shape, ry=0.36, rx=0.36):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return ((yy - shape[0] / 2) / (ry * shape[0])) ** 2 + ((xx - shape[1] / 2) / (rx * shape[1])) ** 2 <= 1


class TestMaskedNccShift(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.a = ndi.gaussian_filter(rng.normal(size=(70, 90)), 2)
        self.b = ndi.gaussian_filter(rng.normal(size=(70, 90)), 2)
        self.mask = _grain(self.a.shape)

    def test_whole_pixel_shift(self):
        a = np.where(self.mask, self.a, np.nan)
        s, ncc, at_limit = masked_ncc_shift(a, apply_shift(a, (3, -7)), max_shift=(8, 12), min_px=200)
        np.testing.assert_allclose(s, (-3, 7), atol=0.1)
        self.assertAlmostEqual(ncc, 1.0, places=6)
        self.assertFalse(at_limit)

    def test_sub_pixel_shift(self):
        moving = ndi.shift(self.a, (1.3, -2.4), order=3, mode="nearest")
        s, _, _ = masked_ncc_shift(self.a, moving, self.mask, self.mask, (6, 6), 200)
        np.testing.assert_allclose(s, (-1.3, 2.4), atol=0.1)

    def test_equals_brute_force(self):
        # unrelated maps and masks, so that every term of the normalisation matters
        mb = np.roll(self.mask, (4, -5), (0, 1))
        best = max(((masked_ncc(self.a, self.b, self.mask, mb, (y, x), min_px=200), y, x)
                    for y in range(-5, 6) for x in range(-6, 7)))
        s, ncc, _ = masked_ncc_shift(self.a, self.b, self.mask, mb, (5, 6), 200)
        self.assertAlmostEqual(ncc, best[0], places=8)
        np.testing.assert_allclose(s, best[1:], atol=0.5)

    def test_search_limit_is_flagged(self):
        moving = apply_shift(np.where(self.mask, self.a, np.nan), (0, 4))
        s, _, at_limit = masked_ncc_shift(self.a, moving, self.mask, None, (3, 3), 200)
        self.assertTrue(at_limit)
        self.assertLessEqual(np.abs(s).max(), 3.5)

    def test_too_small_or_constant(self):
        for args in ((self.a, self.b, np.zeros_like(self.mask)), (np.ones_like(self.a), self.b)):
            s, ncc, _ = masked_ncc_shift(*args, max_shift=3, min_px=10)
            self.assertTrue(np.isnan(s).all() and np.isnan(ncc))


class TestRegisterVolume(unittest.TestCase):
    """Layers of one map (upright structure), displaced by a known drift plus jitter."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        shape = (90, 110)
        ori = np.stack([ndi.gaussian_filter(rng.normal(size=shape), 3) for _ in range(2)], -1)
        share = ndi.gaussian_filter(rng.normal(size=shape), 2)
        grain = _grain(shape, 0.3, 0.3)
        ori[~grain] = np.nan
        index = np.arange(9)
        cls.jitter = np.zeros((9, 2), int)
        cls.jitter[3], cls.jitter[6] = (3, -4), (-2, 5)
        cls.displaced = cls.jitter + np.outer(index - 4, (0, 2))
        cls.ori = apply_layer_shifts(np.repeat(ori[None], 9, 0), cls.displaced)
        cls.share = apply_layer_shifts(np.repeat(share[None], 9, 0), cls.displaced)
        cls.feat = layer_features(cls.ori, share=cls.share, inner_px=2, min_px=500)

    def test_recovers_displacement(self):
        for field in ("logkam", "share"):
            with self.subTest(field=field):
                r = register_volume(self.feat, field=field, keep_drift=False, max_shift=12)
                np.testing.assert_array_equal(r["transform_yx"], -self.displaced)
                np.testing.assert_allclose(r["shifts_yx"], r["drift_yx"] + r["jitter_yx"], atol=1e-9)
                aligned = apply_layer_shifts(self.ori, r["transform_yx"])
                np.testing.assert_allclose(aligned, np.repeat(aligned[4][None], 9, 0))

    def test_drift_is_kept_by_default(self):
        r = register_volume(self.feat, max_shift=12)
        # the linear fit to the known displacements
        fit = np.stack([np.polyval(np.polyfit(np.arange(9), self.displaced[:, k], 1), np.arange(9)) for k in (0, 1)], -1)
        np.testing.assert_allclose(r["jitter_yx"], -(self.displaced - fit), atol=0.15)
        np.testing.assert_allclose(r["jitter_yx"].mean(0), 0, atol=1e-9)
        np.testing.assert_array_equal(r["transform_yx"], np.round(r["jitter_yx"]))

    def test_sub_pixel_correction(self):
        # smooth layers displaced by sub-pixel amounts: the sub-pixel transform must align them clearly better
        rng = np.random.default_rng(3)
        base = ndi.gaussian_filter(rng.normal(size=(90, 110)), 3)
        base /= base.std()
        d = rng.uniform(-1.5, 1.5, (9, 2))
        d[4] = 0
        grain = _grain(base.shape, 0.3, 0.3)
        v = np.stack([np.where(grain, ndi.shift(base, s, order=3, mode="nearest"), np.nan) for s in d])
        r = register_volume(layer_features(v, share=v, inner_px=2, min_px=500), "share", 6, keep_drift=False)
        np.testing.assert_allclose(r["transform_subpixel_yx"], -d, atol=0.2)
        np.testing.assert_array_equal(r["transform_yx"], np.round(r["transform_subpixel_yx"]))
        core = _grain(base.shape, 0.24, 0.24)

        def error(aligned):
            return np.sqrt(np.mean((aligned - base)[:, core] ** 2))

        whole = error(apply_layer_shifts(v, r["transform_yx"]))
        sub = error(apply_layer_shifts(v, r["transform_subpixel_yx"], subpixel=True))
        self.assertLess(sub, 0.5 * whole)

    def test_skips_small_layers(self):
        ori = self.ori.copy()
        ori[5] = np.nan
        feat = layer_features(ori, share=self.share, inner_px=2, min_px=500)
        r = register_volume(feat, keep_drift=False, max_shift=14)
        keep = np.arange(9) != 5
        self.assertTrue(np.isnan(r["neighbour_ncc"][5]))
        np.testing.assert_array_equal(r["transform_yx"][keep], -self.displaced[keep])

    def test_warns_at_search_limit(self):
        with self.assertWarns(UserWarning):
            r = register_volume(self.feat, max_shift=3)
        self.assertTrue(r["at_limit"].any())

    def test_single_layer_and_errors(self):
        one = layer_features(self.ori[:1], inner_px=2, min_px=500)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_array_equal(register_volume(one)["transform_yx"], [[0, 0]])
        with self.assertRaises(KeyError):
            register_volume(self.feat, field="nope")
        with self.assertRaises(ValueError):
            register_volume(self.feat, min_px=10**6)


if __name__ == "__main__":
    unittest.main()
