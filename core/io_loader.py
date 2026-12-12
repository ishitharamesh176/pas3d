import os
import tempfile
import zipfile
import numpy as np
import SimpleITK as sitk

NIFTI_EXTS = (".nii", ".nii.gz")

def _affine_from_image(img):
    spacing_xyz = np.array(img.GetSpacing())
    direction = np.array(img.GetDirection()).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = direction * spacing_xyz[None, :]
    affine[:3, 3] = np.array(img.GetOrigin())
    return affine

def _read_nifti(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    sx, sy, sz = img.GetSpacing()
    meta = {"source": os.path.basename(path), "format": "NIfTI",
            "size_xyz": img.GetSize(), "pixel_type": img.GetPixelIDTypeAsString()}
    return arr, (sz, sy, sx), _affine_from_image(img), meta

def _read_dicom_folder(folder):
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(folder)
    if not files:
        raise ValueError(f"No DICOM series found in {folder}")
    reader.SetFileNames(files)
    img = reader.Execute()
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    sx, sy, sz = img.GetSpacing()
    meta = {"source": folder, "format": "DICOM", "num_files": len(files)}
    return arr, (sz, sy, sx), _affine_from_image(img), meta

def load_volume(paths):
    """Returns (vol[Z,Y,X] float32, spacing_mm (z,y,x), affine 4x4, metadata dict)."""
    if isinstance(paths, str):
        paths = [paths]
    if not paths:
        raise ValueError("No input paths given")
    path = paths[0]
    if os.path.isdir(path):
        return _read_dicom_folder(path)
    if path.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp()
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp)
        return _read_dicom_folder(tmp)
    if path.lower().endswith(NIFTI_EXTS):
        return _read_nifti(path)
    raise ValueError(f"Unsupported file type: {path}")
