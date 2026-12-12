
import numpy as np


def get_slice(volume, view="axial", slice_index=None):
    """
    Extract a 2D slice from a 3D volume.

    Volume format: (Z, Y, X)
    Views: axial, coronal, sagittal
    """
    volume = np.asarray(volume)

    if volume.ndim != 3:
        raise ValueError("Input volume must be 3D")

    z, y, x = volume.shape

    if view == "axial":
        if slice_index is None:
            slice_index = z // 2
        if not 0 <= slice_index < z:
            raise IndexError("Axial slice index out of range")
        return volume[slice_index, :, :]

    elif view == "coronal":
        if slice_index is None:
            slice_index = y // 2
        if not 0 <= slice_index < y:
            raise IndexError("Coronal slice index out of range")
        return volume[:, slice_index, :]

    elif view == "sagittal":
        if slice_index is None:
            slice_index = x // 2
        if not 0 <= slice_index < x:
            raise IndexError("Sagittal slice index out of range")
        return volume[:, :, slice_index]

    else:
        raise ValueError(
            "Invalid view. Choose axial, coronal, or sagittal."
        )


def get_slice_count(volume, view="axial"):
    """Return the number of available slices for a view."""
    if np.asarray(volume).ndim != 3:
        raise ValueError("Input volume must be 3D")

    z, y, x = volume.shape

    counts = {
        "axial": z,
        "coronal": y,
        "sagittal": x
    }

    if view not in counts:
        raise ValueError("Invalid view")

    return counts[view]


def normalize_slice(image):
    """Normalize a 2D image to the range 0–1 for display."""
    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("Input image must be 2D")

    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values")

    min_value = float(np.min(image))
    max_value = float(np.max(image))

    if max_value == min_value:
        return np.zeros_like(image, dtype=np.float32)

    return (image - min_value) / (max_value - min_value)


def get_mask_slice(mask, view="axial", slice_index=None):
    """Extract a corresponding 2D mask slice."""
    mask_slice = get_slice(mask, view, slice_index)
    return (mask_slice > 0).astype(np.uint8)


def create_overlay(image_slice, mask_slice):
    """
    Create an RGB overlay.
    Mask-positive pixels are highlighted in red.
    """
    image_slice = normalize_slice(image_slice)
    mask_slice = np.asarray(mask_slice)

    if image_slice.shape != mask_slice.shape:
        raise ValueError("Image and mask slice dimensions do not match")

    rgb = np.stack([image_slice] * 3, axis=-1)

    mask_binary = mask_slice > 0

    rgb[mask_binary, 0] = 1.0
    rgb[mask_binary, 1] = 0.0
    rgb[mask_binary, 2] = 0.0

    return rgb
