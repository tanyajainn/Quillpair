from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
from quillpair.evaluation.cleanup_validation import measure, paired
from quillpair.studio.engine import Encoder


class CleanupComparison(TestCase):
    def test_raw_alignment(self):
        gray = np.full((110,240),255,np.uint8)
        gray[20:91,30:34] = 0
        gray[20:24,30:180] = 0
        model = Encoder()
        expected = model.normalize(gray)
        old,new,_ = paired(model,gray,expected)
        np.testing.assert_array_equal(old,new)
        with self.assertRaisesRegex(ValueError,"frozen mask"):
            paired(model,gray,255-expected)

    def test_paired_rotations(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            samples = {}
            wanted = {}
            for w in range(41):
                name = f"M{w:04}"
                (root/"validation"/name).mkdir(parents=True)
                for i in range(6):
                    key = f"validation/{name}/{i:02}.png"
                    wanted[key] = name
                    pixels = np.zeros((16,32),np.uint8)
                    pixels.flat[w] = 255
                    Image.fromarray(pixels).save(root/key)
                    samples[key] = pixels
            with patch('quillpair.evaluation.cleanup_validation.paired',
                       side_effect=lambda engine,g,e:(g,g,"clean")):
                result = measure(Encoder(),root,wanted,samples.items())
                self.assertEqual(result["before"],result["after"])
                self.assertEqual(result["after"]["unknown_queries"],41*6*5)
                self.assertEqual(result["after"]["correct"],1)
                self.assertEqual(result["changed_masks"],0)
                samples.popitem()
                with self.assertRaisesRegex(ValueError,"Incomplete"):
                    measure(Encoder(),root,wanted,samples.items())

    def test_filter_can_change_mask(self):
        gray = np.full((110,240),255,np.uint8)
        gray[20:91,30:38] = 0
        gray[20:28,30:180] = 0
        gray[4,4] = 0
        filtered = gray.copy()
        filtered[4,4] = 255
        model = Encoder()
        with patch("quillpair.evaluation.cleanup_validation.adaptive_denoise",
                   return_value=(filtered, "median3")):
            old,new,decision = paired(model,gray,model.normalize(gray))
        self.assertEqual(decision, "median3")
        self.assertFalse(np.array_equal(old,new))
