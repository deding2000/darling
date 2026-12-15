import unittest
import warnings

import numpy as np
from scipy import ndimage as ndi

from darling.registration import intensity_share_all_peaks, layer_features, register_steps


def _phantom(seed=0, shape=(16, 80, 96)):
    """A smooth random orientation volume (chi, mu) with sharp sub-grain walls inside an elliptical grain (NaN
    outside), an intensity share and a 4-peak sum_intensity, all with structure that changes along z."""
    rng = np.random.default_rng(seed)
    ori = np.stack([ndi.gaussian_filter(rng.normal(size=shape), (1.0, 3, 3)) for _ in range(2)], axis=-1)
    walls = ndi.gaussian_filter(rng.normal(size=shape), (1.0, 2, 2)) > 0.15
    ori = ori + 0.5 * walls[..., None] * rng.normal(size=2)
    share = 0.5 + 0.5 / (1 + np.exp(-10 * ndi.gaussian_filter(rng.normal(size=shape), (1.0, 3, 3))))
    sum_i = np.abs(np.stack([ndi.gaussian_filter(rng.normal(size=shape), (1.0, 3, 3)) for _ in range(4)], -1))
    sum_i[..., 0] += 1.0
    # an elliptical grain, NaN outside (as real maps). Without an outline, maps that fill the whole frame lock
    # onto the frame edges in the (unwindowed) phase correlation and give a false zero shift.
    yy, xx = np.mgrid[:shape[1], :shape[2]]
    grain = ((yy - shape[1] / 2) / (0.3 * shape[1])) ** 2 + ((xx - shape[2] / 2) / (0.31 * shape[2])) ** 2 <= 1
    ori[:, ~grain] = np.nan
    return ori, share, sum_i


def _crop(v, z0, y0, x0, shape):
    return v[z0:z0 + shape[0], y0:y0 + shape[1], x0:x0 + shape[2]]


class TestRegisterStepsFields(unittest.TestCase):
    """Two crops of one phantom, offset by 3 layers and (-4, 6) px: every field recovers the offset."""

    @classmethod
    def setUpClass(cls):
        ori, share, sum_i = _phantom()
        shape = (10, 64, 80)
        a = (2, 8, 4)                 # fixed crop origin (z, y, x)
        b = (5, 4, 10)                # moving crop origin: 3 layers up, 4 px up, 6 px right
        kw = dict(inner_px=2, kam_size=(3, 3), min_px=500)
        cls.fa = layer_features(_crop(ori, *a, shape), share=_crop(share, *a, shape),
                                extra_fields={"share_all": intensity_share_all_peaks(_crop(sum_i, *a, shape))}, **kw)
        cls.fb = layer_features(_crop(ori, *b, shape), share=_crop(share, *b, shape),
                                extra_fields={"share_all": intensity_share_all_peaks(_crop(sum_i, *b, shape))}, **kw)
        cls.z = np.arange(shape[0], dtype=float) * 0.5          # 0.5 um layers
        # the same material: fixed index = global - a, moving index = global - b, so fixed layer k <-> moving
        # layer k + (a0 - b0) = k - 3 (z_moving = z_fixed - 1.5 um), and shifting the moving step by b - a in-plane
        # (scipy.ndimage.shift convention) lands it on the fixed one
        cls.expected_d = a[0] - b[0]                         # -3
        cls.expected_dz = cls.expected_d * 0.5               # -1.5 um
        cls.expected_yx = (b[1] - a[1], b[2] - a[2])         # (-4, +6): moving shifted by this lands on fixed

    def _check(self, z_field, inplane_field):
        r = register_steps(self.fa, self.fb, self.z, self.z, min_px=500, z_field=z_field,
                           inplane_field=inplane_field)
        self.assertEqual(r["z_field"], z_field)
        self.assertEqual(r["inplane_field"], inplane_field)
        self.assertEqual(r["z_offset_layers"], self.expected_d)
        self.assertAlmostEqual(r["dz_um"], self.expected_dz, delta=0.1)
        np.testing.assert_allclose(r["inplane_shift_yx"], self.expected_yx, atol=0.5)
        np.testing.assert_array_equal(r["transform"], [-self.expected_d, *self.expected_yx])

    def test_default_fields(self):
        r = register_steps(self.fa, self.fb, self.z, self.z, min_px=500)
        self.assertEqual((r["z_field"], r["inplane_field"]), ("logkam", "share"))
        self.assertEqual(r["z_offset_layers"], self.expected_d)
        np.testing.assert_allclose(r["inplane_shift_yx"], self.expected_yx, atol=0.5)

    def test_each_field(self):
        for f in ("logkam", "kam", "share", "share_all"):
            with self.subTest(field=f):
                self._check(f, f)

    def test_mixed_fields(self):
        self._check("logkam", "share_all")
        self._check("share", "logkam")

    def test_default_matches_original_features(self):
        # z on "logkam" uses the same per-layer features as layer_features' "feat"
        r_new = register_steps(self.fa, self.fb, self.z, self.z, min_px=500)
        old_a = {k: self.fa[k] for k in ("logkam", "inner", "feat", "share0")}
        old_b = {k: self.fb[k] for k in ("logkam", "inner", "feat", "share0")}
        r_old = register_steps(old_a, old_b, self.z, self.z, min_px=500)
        self.assertEqual(r_new["dz_um"], r_old["dz_um"])
        np.testing.assert_array_equal(r_new["inplane_shift_yx"], r_old["inplane_shift_yx"])

    def _single(self, j, z_fixed=None):
        ori, share, _ = _phantom()
        crop = (slice(5 + j, 6 + j), slice(4, 68), slice(10, 90))       # layer j of the moving crop
        one = layer_features(ori[crop], share=share[crop], inner_px=2, kam_size=(3, 3), min_px=500)
        return register_steps(self.fa, one, self.z if z_fixed is None else z_fixed, self.z[j:j + 1], min_px=500)

    def test_single_moving_layer(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = self._single(4)                                          # = fixed layer 7
        self.assertFalse(r["z_at_edge"])
        self.assertEqual(r["matched_layer_pairs"], [(7, 0)])
        self.assertAlmostEqual(r["dz_um"], self.expected_dz, delta=0.1)
        np.testing.assert_allclose(r["inplane_shift_yx"], self.expected_yx, atol=0.5)

    def test_single_layer_in_coarse_volume(self):
        # 4 um between the fixed layers: the nearest one is still used for the in-plane shift
        r = register_steps(self.fa, {**self.fb, "fields": {k: v[4:5] for k, v in self.fb["fields"].items()},
                                     "mask": self.fb["mask"][4:5], "inner": self.fb["inner"][4:5]},
                           self.z * 8, [7 * 4.0 + 1.5], min_px=500)
        self.assertEqual(r["matched_layer_pairs"], [(7, 0)])
        self.assertAlmostEqual(r["dz_um"], 1.5, delta=0.8)

    def test_match_at_the_edge_is_flagged(self):
        with self.assertWarns(UserWarning):
            r = self._single(6)                                          # = fixed layer 9, the last one
        self.assertTrue(r["z_at_edge"])

    def test_no_share_uses_mask_in_plane(self):
        fa = dict(self.fa, fields={k: v for k, v in self.fa["fields"].items() if k != "share"})
        fb = dict(self.fb, fields={k: v for k, v in self.fb["fields"].items() if k != "share"})
        r = register_steps(fa, fb, self.z, self.z, min_px=500)
        self.assertEqual(r["inplane_field"], "mask")

    def test_unknown_field(self):
        with self.assertRaises(KeyError):
            register_steps(self.fa, self.fb, self.z, self.z, min_px=500, z_field="chi")
        with self.assertRaises(KeyError):
            register_steps(self.fa, self.fb, self.z, self.z, min_px=500, inplane_field="nope")

    def test_extra_field_shape_checked(self):
        ori, share, _ = _phantom(shape=(4, 20, 20))
        with self.assertRaises(ValueError):
            layer_features(ori, share=share, extra_fields={"bad": np.zeros((4, 10, 10))}, min_px=10)


if __name__ == "__main__":
    unittest.main()
