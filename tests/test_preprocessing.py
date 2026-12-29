import unittest
import numpy as np
import cv2

from quillpair.preprocessing.image_loader import load_image
from quillpair.preprocessing.grayscale import to_grayscale
from quillpair.preprocessing.denoise import denoise
from quillpair.preprocessing.threshold import threshold_image
from quillpair.preprocessing.crop import crop_signature
from quillpair.preprocessing.normalize import normalize_signature
from quillpair.preprocessing.pipeline import preprocess_signature


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        self.path = "examples/test_signature.png"
        self.image = load_image(self.path)
        self.gray = to_grayscale(self.image)
        self.binary = threshold_image(self.gray)

    def test_loading(self):
        self.assertEqual(self.image.shape, (200, 600, 3))

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_image("missing_signature.png")

    def test_grayscale(self):
        self.assertEqual(self.gray.ndim, 2)

    def test_dtype(self):
        self.assertEqual(self.gray.dtype, np.uint8)

    def test_denoise(self):
        self.assertEqual(denoise(self.gray).shape, self.gray.shape)

    def test_invalid_kernel(self):
        with self.assertRaises(ValueError):
            denoise(self.gray, 4)

    def test_global(self):
        result = threshold_image(self.gray, "global")
        self.assertTrue(np.any(result))

    def test_otsu(self):
        result = threshold_image(self.gray, "otsu")
        self.assertTrue(np.any(result))

    def test_adaptive(self):
        result = threshold_image(self.gray, "adaptive")
        self.assertTrue(np.any(result))

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            threshold_image(self.gray, "invalid")

    def test_binary_values(self):
        self.assertTrue(np.isin(self.binary, [0, 255]).all())

    def test_crop(self):
        result = crop_signature(self.binary)
        self.assertLess(result.size, self.binary.size)

    def test_crop_preserves_ink(self):
        result = crop_signature(self.binary)
        self.assertEqual(
            np.count_nonzero(result),
            np.count_nonzero(self.binary)
        )

    def test_empty_crop(self):
        with self.assertRaises(ValueError):
            crop_signature(np.zeros((100, 100), dtype=np.uint8))

    def test_normalize(self):
        result = normalize_signature(self.binary)
        self.assertEqual(result.shape, (128, 256))

    def test_pipeline(self):
        result = preprocess_signature(self.path)
        self.assertEqual(result.shape, (128, 256))
        self.assertTrue(np.any(result))

    def test_pipeline_denoising(self):
        result = preprocess_signature(
            self.path, apply_denoise=True
        )
        self.assertEqual(result.shape, (128, 256))

    def test_reproducibility(self):
        first = preprocess_signature(self.path)
        second = preprocess_signature(self.path)
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
