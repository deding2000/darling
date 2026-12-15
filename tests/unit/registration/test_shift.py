import unittest

import numpy as np

from darling.registration import apply_layer_shifts, apply_shift


class TestApplyShift(unittest.TestCase):
    def test_float_fill_is_nan(self):
        v = np.arange(16, dtype=float).reshape(4, 4)
        out = apply_shift(v, (1, -1))
        self.assertTrue(np.all(np.isnan(out[0, :])))
        self.assertTrue(np.all(np.isnan(out[:, -1])))
        np.testing.assert_array_equal(out[1:, :-1], v[:-1, 1:])

    def test_integer_fill_is_zero(self):
        labels = np.arange(1, 17, dtype=np.int32).reshape(4, 4)
        out = apply_shift(labels, (2, 0))
        self.assertEqual(out.dtype, labels.dtype)
        np.testing.assert_array_equal(out[:2], 0)
        np.testing.assert_array_equal(out[2:], labels[:2])

    def test_bool_fill_is_false(self):
        # regression: the default NaN fill was cast to True for boolean masks
        mask = np.zeros((4, 4), bool)
        mask[1:3, 1:3] = True
        out = apply_shift(mask, (2, 0))
        self.assertEqual(out.dtype, bool)
        expected = np.zeros((4, 4), bool)
        expected[3, 1:3] = True
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(out.sum(), 2)

    def test_bool_volume_layer_shift(self):
        # a (layers, y, x) step transform: the padding layers and edge bands must be empty
        mask = np.ones((5, 6, 7), bool)
        out = apply_shift(mask, (-2, 1, -3))
        self.assertFalse(out[-2:].any())
        self.assertFalse(out[:, 0].any())
        self.assertFalse(out[:, :, -3:].any())
        self.assertEqual(out.sum(), 3 * 5 * 4)

    def test_bool_shift_out_of_range_is_empty(self):
        mask = np.ones((3, 3), bool)
        self.assertFalse(apply_shift(mask, (5, 0)).any())

    def test_explicit_fill_is_kept(self):
        mask = np.zeros((3, 3), bool)
        out = apply_shift(mask, (1, 0), fill=True)
        self.assertTrue(out[0].all())
        self.assertFalse(out[1:].any())

    def test_layer_shifts_bool(self):
        mask = np.ones((2, 4, 4), bool)
        out = apply_layer_shifts(mask, [(1, 0), (0, -1)])
        self.assertFalse(out[0, 0].any())
        self.assertFalse(out[1, :, -1].any())
        self.assertEqual(out.sum(), 12 + 12)

    def test_mask_matches_shifted_float_volume(self):
        # the mask shifted on its own must agree with the finite voxels of the shifted float volume
        rng = np.random.default_rng(0)
        v = rng.random((4, 8, 9))
        v[:, :2] = np.nan
        out_v = apply_shift(v, (-1, 2, 3))
        out_m = apply_shift(np.isfinite(v), (-1, 2, 3))
        np.testing.assert_array_equal(out_m, np.isfinite(out_v))


class TestSubPixelLayerShifts(unittest.TestCase):
    def setUp(self):
        self.yy, self.xx = np.mgrid[:40, :50].astype(float)
        self.shifts = np.array([(0.4, -1.3), (-2.25, 0.5), (1.0, 3.0)])

    def test_linear_ramp_is_exact(self):
        # value at p must be volume[p - shift]; a ramp is reproduced exactly by linear and cubic interpolation
        ramp = 2 * self.yy + 3 * self.xx
        for order in (1, 3):
            out = apply_layer_shifts(np.stack([ramp] * 3), self.shifts, subpixel=True, order=order)
            for layer, (dy, dx) in zip(out, self.shifts):
                np.testing.assert_allclose(layer[12:-12, 12:-12], (ramp - 2 * dy - 3 * dx)[12:-12, 12:-12], atol=1e-3)

    def test_channels_and_dtype(self):
        v = np.stack([np.stack([self.yy, self.xx], -1)] * 3).astype(np.float32)
        out = apply_layer_shifts(v, self.shifts, subpixel=True)
        self.assertEqual((out.shape, out.dtype), (v.shape, v.dtype))
        for c in range(2):
            np.testing.assert_array_equal(out[..., c], apply_layer_shifts(v[..., c], self.shifts, subpixel=True))

    def test_outline_is_that_of_the_whole_pixel_shift(self):
        # NaN must not spread, nor the outside leak into the grain
        mask = np.stack([(self.yy - 20) ** 2 + (self.xx - 25) ** 2 < 12**2] * 3)
        out = apply_layer_shifts(np.where(mask, 7.0, np.nan), self.shifts, subpixel=True)
        np.testing.assert_array_equal(np.isfinite(out), apply_layer_shifts(mask, self.shifts, subpixel=True))
        np.testing.assert_allclose(out[np.isfinite(out)], 7.0)

    def test_whole_pixel_shifts_copy_values(self):
        v = np.random.default_rng(0).random((3, 40, 50))
        v[:, :5] = np.nan
        s = np.round(self.shifts)
        np.testing.assert_array_equal(apply_layer_shifts(v, s, subpixel=True, order=3), apply_layer_shifts(v, s))

    def test_masks_and_labels_are_not_interpolated(self):
        labels = np.random.default_rng(0).integers(0, 9, (3, 40, 50))
        for v in (labels, labels > 4):
            out = apply_layer_shifts(v, self.shifts, subpixel=True)
            self.assertEqual(out.dtype, v.dtype)
            np.testing.assert_array_equal(out, apply_layer_shifts(v, self.shifts))

    def test_empty_layer_and_wrong_number_of_shifts(self):
        v = np.full((3, 40, 50), np.nan)
        self.assertTrue(np.isnan(apply_layer_shifts(v, self.shifts, subpixel=True)).all())
        with self.assertRaises(ValueError):
            apply_layer_shifts(v, self.shifts[:2])


if __name__ == "__main__":
    unittest.main()
