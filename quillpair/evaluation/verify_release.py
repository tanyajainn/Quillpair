"""Run from the repository root. Only the optional OCR check may skip."""
import unittest

REQUIRED = {
    "test_demo_model.PublicModel.test_load_and_encode",
    "test_demo_model.PublicModel.test_bad_archive",
    "test_demo_model.PublicModel.test_ranking",
    "test_demo_model.PublicModel.test_unseen_families_and_ties",
    "test_spatial.Spatial.test_parity",
    "test_spatial.Spatial.test_smoke",
    "test_spatial.Spatial.test_review",
    "test_spatial.Spatial.test_upgrade",
    "test_spatial.Spatial.test_frozen_policy",
    "test_studio.Studio.test_training_path",
}


class Results(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = set()

    def addSuccess(self, test):
        self.passed.add(unittest.TestCase.id(test))
        super().addSuccess(test)


def main():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("CNN unchecked. Install CPU PyTorch using README.md.") from exc
    print("PyTorch", torch.__version__, flush=True)
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(verbosity=2, resultclass=Results).run(suite)
    missing = REQUIRED - result.passed
    blocked = {unittest.TestCase.id(test) for test, _ in result.skipped} - {"test_studio.Studio.test_local_ocr"}
    if missing or blocked or not result.wasSuccessful():
        for name in sorted(missing | blocked):
            print("Required test did not pass:", name)
        raise SystemExit("Release verification failed.")
    print(f"CNN checks passed: {len(REQUIRED)}/{len(REQUIRED)}. Optional skips: {len(result.skipped)}.")


if __name__ == "__main__":
    main()
