
import streamlit as st
import numpy as np
from PIL import Image

from core.viewer2d import get_slice, get_slice_count


# Equal display canvas for all three views
CANVAS_WIDTH = 420
CANVAS_HEIGHT = 420


def resize_slice(image, spacing_z, spacing_in_plane, resampling):
    """Correct image proportions using physical voxel spacing."""

    image = np.asarray(image, dtype=np.float32)

    height, width = image.shape

    new_height = max(
        1,
        round(height * spacing_z / spacing_in_plane)
    )

    pil_image = Image.fromarray(image)

    resized = pil_image.resize(
        (width, new_height),
        resample=resampling
    )

    return np.asarray(resized, dtype=np.float32)


def make_overlay(image, mask):
    """Display segmentation foreground in red."""

    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask) > 0

    if image.shape != mask.shape:
        raise ValueError("MRI and mask dimensions do not match.")

    rgb = np.stack([image, image, image], axis=-1)

    red = np.array([1.0, 0.0, 0.0])

    rgb[mask] = 0.45 * rgb[mask] + 0.55 * red

    return np.clip(rgb, 0.0, 1.0)


def fit_to_canvas(image, width=CANVAS_WIDTH, height=CANVAS_HEIGHT):
    """Fit an image inside a fixed canvas without stretching it."""

    image = np.asarray(image)

    original_height, original_width = image.shape[:2]

    scale = min(
        width / original_width,
        height / original_height
    )

    new_width = max(1, round(original_width * scale))
    new_height = max(1, round(original_height * scale))

    pil_image = Image.fromarray(
        image.astype(np.float32)
    ) if image.ndim == 2 else Image.fromarray(
        (np.clip(image, 0, 1) * 255).astype(np.uint8)
    )

    resampling = (
        Image.Resampling.BILINEAR
        if image.ndim == 2
        else Image.Resampling.BILINEAR
    )

    pil_image = pil_image.resize(
        (new_width, new_height),
        resample=resampling
    )

    if image.ndim == 2:
        canvas = np.zeros((height, width), dtype=np.float32)
    else:
        canvas = np.zeros((height, width, 3), dtype=np.float32)

    y = (height - new_height) // 2
    x = (width - new_width) // 2

    canvas[y:y + new_height, x:x + new_width] = np.asarray(
        pil_image,
        dtype=np.float32
    ) / (255.0 if image.ndim == 3 else 1.0)

    return canvas


def render():

    st.header("PAS-3D — 2D Medical Image Viewer")

    if "vol" not in st.session_state:
        st.warning("Please load an MRI volume from the Upload page first.")
        return

    vol = st.session_state["vol"]

    spacing_z, spacing_y, spacing_x = st.session_state["spacing"]

    mask = st.session_state.get("mask")

    if mask is not None and mask.shape != vol.shape:
        st.warning("Mask dimensions do not match MRI. Overlay disabled.")
        mask = None

    st.caption(
        f"Volume dimensions: {vol.shape} | "
        f"Spacing (Z,Y,X): {st.session_state['spacing']} mm"
    )

    if mask is not None:
        show_mask = st.checkbox(
            "Show segmentation overlay",
            value=True
        )
    else:
        show_mask = False
        st.info("No matching segmentation mask is available.")

    st.subheader("Display Settings")

    volume_min = float(np.min(vol))
    volume_max = float(np.max(vol))

    if volume_max > volume_min:
        low, high = st.slider(
            "MRI intensity window",
            min_value=volume_min,
            max_value=volume_max,
            value=(volume_min, volume_max)
        )
    else:
        low = volume_min
        high = volume_max

    st.divider()

    views = [
        ("Axial", "axial"),
        ("Coronal", "coronal"),
        ("Sagittal", "sagittal")
    ]

    columns = st.columns(3)

    for column, (title, view) in zip(columns, views):

        with column:

            st.subheader(title)

            count = get_slice_count(vol, view)

            index = st.slider(
                f"{title} slice",
                min_value=0,
                max_value=count - 1,
                value=count // 2,
                key=f"{view}_slice"
            )

            image_slice = get_slice(vol, view, index)

            if np.count_nonzero(image_slice) == 0:
                st.info("No image data in this slice.")
                continue

            display = np.clip(image_slice, low, high)

            if high > low:
                display = (display - low) / (high - low)
            else:
                display = np.zeros_like(display)

            mask_slice = None

            if mask is not None and show_mask:
                mask_slice = get_slice(mask, view, index)

            # Preserve physical proportions
            if view == "coronal":
                display = resize_slice(
                    display,
                    spacing_z,
                    spacing_x,
                    Image.Resampling.BILINEAR
                )

                if mask_slice is not None:
                    mask_slice = resize_slice(
                        mask_slice,
                        spacing_z,
                        spacing_x,
                        Image.Resampling.NEAREST
                    )

            elif view == "sagittal":
                display = resize_slice(
                    display,
                    spacing_z,
                    spacing_y,
                    Image.Resampling.BILINEAR
                )

                if mask_slice is not None:
                    mask_slice = resize_slice(
                        mask_slice,
                        spacing_z,
                        spacing_y,
                        Image.Resampling.NEAREST
                    )

            if mask_slice is not None:
                final_image = make_overlay(display, mask_slice)
            else:
                final_image = display

            # All three views use the same canvas dimensions
            final_image = fit_to_canvas(final_image)

            st.image(
                final_image,
                clamp=True,
                use_container_width=True,
                caption=f"{title} — Slice {index + 1} of {count}"
            )

    if mask is not None:
        st.caption(
            "Red indicates foreground voxels in the supplied segmentation "
            "mask. Anatomical correctness has not yet been established."
        )
