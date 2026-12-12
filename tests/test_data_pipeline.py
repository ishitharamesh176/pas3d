
import unittest
import numpy as np
from pathlib import Path

from core.io_loader import load_volume
from core.validation import validate_volume


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


class TestPAS3DDataPipeline(unittest.TestCase):

    def test_real_mri_loading_and_validation(self):
        path = DATA_DIR / "PASD_00001_1_image.nii.gz"

        vol, spacing, affine, meta = load_volume(str(path))

        self.assertEqual(vol.shape, (60, 640, 640))
        self.assertEqual(vol.dtype, np.float32)
        self.assertTrue(np.isfinite(vol).all())

        report = validate_volume(vol, spacing, affine)

        self.assertTrue(
            report["all_passed"],
            "MRI validation failed"
        )

    def test_mask_geometry_and_binary_values(self):
        mri_path = DATA_DIR / "PASD_00001_1_image.nii.gz"
        mask_path = DATA_DIR / "mask.nii.gz"

        mri, mri_spacing, mri_affine, _ = load_volume(str(mri_path))
        mask, mask_spacing, mask_affine, _ = load_volume(str(mask_path))

        self.assertEqual(mri.shape, mask.shape)

        self.assertTrue(
            np.allclose(mri_spacing, mask_spacing, atol=1e-4)
        )

        self.assertTrue(
            np.allclose(mri_affine, mask_affine, atol=1e-4)
        )

        self.assertTrue(
            np.isin(np.unique(mask), [0, 1]).all()
        )

    def test_synthetic_volume_loading(self):
        path = DATA_DIR / "synthetic.nii.gz"

        vol, spacing, affine, meta = load_volume(str(path))

        self.assertEqual(vol.shape, (40, 128, 128))
        self.assertTrue(np.isfinite(vol).all())

        report = validate_volume(vol, spacing, affine)

        self.assertTrue(
            report["all_passed"],
            "Synthetic volume validation failed"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
