
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk


NIFTI_EXTS = (".nii", ".nii.gz")


def _affine_from_image(img):
    """
    Create a 4x4 affine in SimpleITK's LPS physical coordinate convention.
    Array order: Z,Y,X
    Physical coordinate order: X,Y,Z
    """
    spacing_xyz = np.asarray(img.GetSpacing(), dtype=np.float64)
    direction = np.asarray(
        img.GetDirection(), dtype=np.float64
    ).reshape(3, 3)

    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction @ np.diag(spacing_xyz)
    affine[:3, 3] = np.asarray(img.GetOrigin(), dtype=np.float64)

    return affine


def _metadata(img, source, image_format, **extra):
    return {
        "source": str(source),
        "format": image_format,
        "size_xyz": tuple(img.GetSize()),
        "spacing_xyz": tuple(img.GetSpacing()),
        "origin_lps": tuple(img.GetOrigin()),
        "direction": tuple(img.GetDirection()),
        "pixel_type": img.GetPixelIDTypeAsString(),
        **extra,
    }


def _read_image(img, source, image_format, **extra):
    if img.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D image, got {img.GetDimension()}D"
        )

    arr = sitk.GetArrayFromImage(img).astype(np.float32)

    if arr.size == 0:
        raise ValueError("Loaded image is empty")

    if not np.isfinite(arr).all():
        raise ValueError("Image contains NaN or infinite values")

    sx, sy, sz = img.GetSpacing()

    return (
        arr,
        (float(sz), float(sy), float(sx)),
        _affine_from_image(img),
        _metadata(img, source, image_format, **extra),
    )


def _read_nifti(path):
    try:
        img = sitk.ReadImage(str(path))
    except Exception as exc:
        raise ValueError(f"Could not read NIfTI file: {exc}") from exc

    return _read_image(
        img,
        Path(path).name,
        "NIfTI",
    )


def _find_dicom_series(folder):
    """
    Search the folder and nested folders for DICOM series.
    """
    found = []

    for root, dirs, files in os.walk(folder):
        try:
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(root)

            if series_ids:
                for series_id in series_ids:
                    series_files = (
                        sitk.ImageSeriesReader
                        .GetGDCMSeriesFileNames(root, series_id)
                    )

                    if series_files:
                        found.append((root, series_id, series_files))

        except Exception:
            continue

    return found


def _read_dicom_folder(folder):
    series = _find_dicom_series(folder)

    if not series:
        raise ValueError(
            "No valid DICOM series found in the supplied folder"
        )

    if len(series) > 1:
        raise ValueError(
            f"Found {len(series)} DICOM series. "
            "Please select one series before loading."
        )

    root, series_id, files = series[0]

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)

    try:
        img = reader.Execute()
    except Exception as exc:
        raise ValueError(f"DICOM loading failed: {exc}") from exc

    return _read_image(
        img,
        root,
        "DICOM",
        num_files=len(files),
        series_id=str(series_id),
    )


def _extract_zip_safely(zip_path, destination):
    """
    Extract ZIP contents while preventing path traversal.
    """
    destination = Path(destination).resolve()

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            name = member.filename

            if not name:
                continue

            target = (destination / name).resolve()

            if not target.is_relative_to(destination):
                raise ValueError(
                    f"Unsafe ZIP entry detected: {name}"
                )

            # Reject symbolic links.
            mode = member.external_attr >> 16
            if (mode & 0o170000) == 0o120000:
                raise ValueError(
                    f"Symbolic links are not allowed: {name}"
                )

        archive.extractall(destination)


def load_volume(paths):
    """
    Load a 3D medical image.

    Parameters
    ----------
    paths : str or list
        NIfTI file, DICOM folder, or DICOM ZIP file.

    Returns
    -------
    volume : numpy.ndarray
        Float32 volume in Z,Y,X order.
    spacing : tuple
        Voxel spacing in Z,Y,X order, in mm.
    affine : numpy.ndarray
        4x4 affine in LPS physical coordinates.
    metadata : dict
        Image geometry and source information.
    """

    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]

    if not paths:
        raise ValueError("No input paths given")

    if len(paths) != 1:
        raise ValueError(
            "Provide exactly one NIfTI file, DICOM folder, "
            "or DICOM ZIP file per call."
        )

    path = Path(paths[0])

    if not path.exists():
        raise FileNotFoundError(f"Input does not exist: {path}")

    if path.is_dir():
        return _read_dicom_folder(path)

    lower_name = path.name.lower()

    if lower_name.endswith(NIFTI_EXTS):
        return _read_nifti(path)

    if lower_name.endswith(".zip"):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                _extract_zip_safely(path, tmp)
                return _read_dicom_folder(tmp)
        except zipfile.BadZipFile as exc:
            raise ValueError("Invalid DICOM ZIP file") from exc

    raise ValueError(
        f"Unsupported file type: {path.name}"
    )
