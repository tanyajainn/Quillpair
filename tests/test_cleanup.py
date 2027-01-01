import hashlib
import unittest

import numpy as np
from PIL import Image, ImageDraw
from quillpair.preprocessing.denoise import adaptive_denoise
from quillpair.studio.engine import Encoder, pack


def fixture(width, seed=42, hairline=False):
    image = Image.new("L", (600, 200), 255)
    draw = ImageDraw.Draw(image)
    draw.line([(50,150),(120,40),(180,130),(250,60),(320,140),
               (450,80),(550,110)], fill=0, width=width)
    if hairline:
        draw.line([(100, 175), (500, 169)], fill=0, width=1)
    clean = np.asarray(image)
    noisy = clean.copy()
    rng = np.random.default_rng(seed).random(clean.shape)
    noisy[rng < .025] = 0
    noisy[rng > .975] = 255
    return clean, noisy


class Cleanup(unittest.TestCase):
    def test_thin_and_mixed(self):
        for width, mixed in ((1,False),(2,False),(7,True)):
            for seed in range(10):
                _, noisy = fixture(width, seed, mixed)
                before = noisy.copy()
                result, why = adaptive_denoise(noisy)
                self.assertEqual(why, "thin")
                np.testing.assert_array_equal(result, before)

    def test_clean_noop(self):
        for width in (1,2,3,4,5,7):
            clean, _ = fixture(width)
            np.testing.assert_array_equal(adaptive_denoise(clean)[0], clean)

    def test_impulse_noise(self):
        clean, noisy = fixture(4)
        filtered, why = adaptive_denoise(noisy)
        self.assertEqual(why, "median3")
        self.assertLess(np.mean(filtered != clean), np.mean(noisy != clean)*.1)
        self.assertGreater(np.mean(filtered[clean == 0] == 0), .97)

    def test_previous_fingerprint(self):
        _, noisy = fixture(4)
        engine = Encoder()
        old = hashlib.sha256(engine.normalize(noisy).tobytes()).hexdigest()
        record, why = engine.scan(pack(noisy), {old})
        self.assertEqual((why,record["fingerprint"]), ("legacy",old))
        new, why = engine.scan(pack(noisy))
        self.assertEqual(why, "median3")
        self.assertNotEqual(old,new["fingerprint"])

    def test_invalid(self):
        for invalid in (np.zeros((2,0), np.uint8), np.zeros((4,4,3), np.uint8),
                        np.ones((10,10),np.float32)):
            with self.assertRaises(ValueError):
                adaptive_denoise(invalid)
