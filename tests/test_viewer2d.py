
import unittest
import numpy as np

from core.viewer2d import get_slice, get_slice_count


class TestViewer2D(unittest.TestCase):

    def setUp(self):
        self.volume = np.random.rand(40, 128, 128).astype(np.float32)

    def test_axial_view(self):
        image = get_slice(self.volume, "axial", 0)
        self.assertEqual(image.shape, (128, 128))
        self.assertEqual(get_slice_count(self.volume, "axial"), 40)

    def test_coronal_view(self):
        image = get_slice(self.volume, "coronal", 0)
        self.assertEqual(image.shape, (40, 128))
        self.assertEqual(get_slice_count(self.volume, "coronal"), 128)

    def test_sagittal_view(self):
        image = get_slice(self.volume, "sagittal", 0)
        self.assertEqual(image.shape, (40, 128))
        self.assertEqual(get_slice_count(self.volume, "sagittal"), 128)


if __name__ == "__main__":
    unittest.main(verbosity=2)
