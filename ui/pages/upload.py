import os
import tempfile
import numpy as np
import streamlit as st

from core.io_loader import load_volume
from core.validation import validate_volume

DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data")
)


def render():
    st.header("Upload MRI Volume")

    uploaded = st.file_uploader(
        "Upload MRI volume (NIfTI or zipped DICOM)",
        type=["nii", "gz", "zip"]
    )

    available_items = []

    if os.path.isdir(DATA_DIR):
        available_items = sorted(
            item for item in os.listdir(DATA_DIR)
            if item.endswith((".nii", ".nii.gz", ".zip"))
            or os.path.isdir(os.path.join(DATA_DIR, item))
        )

    selected = st.selectbox(
        "Or select an existing dataset",
        ["-"] + available_items
    )

    if st.button("Load Volume", type="primary"):

        try:
            if uploaded is not None:

                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, uploaded.name)

                    with open(path, "wb") as file:
                        file.write(uploaded.getbuffer())

                    vol, spacing, affine, meta = load_volume(path)

            elif selected != "-":

                path = os.path.join(DATA_DIR, selected)

                vol, spacing, affine, meta = load_volume(path)

            else:
                st.warning("Please upload or select a dataset.")
                return

            # Validate MRI
            report = validate_volume(vol, spacing, affine)

            if not report["all_passed"]:
                st.error("MRI validation failed.")

                for check in report["checks"]:
                    status = "PASS" if check["passed"] else "FAIL"
                    st.write(f"{status}: {check['name']} — {check['message']}")

                return

            # Store MRI
            st.session_state["vol"] = vol
            st.session_state["spacing"] = spacing
            st.session_state["affine"] = affine
            st.session_state["meta"] = meta

            # Clear previous mask before loading a new one
            st.session_state.pop("mask", None)

            # Automatically load local PASD mask for the matching MRI
            if os.path.basename(meta["source"]) == "PASD_00001_1_image.nii.gz":

                mask_path = os.path.join(DATA_DIR, "mask.nii.gz")

                if os.path.exists(mask_path):

                    mask, mask_spacing, mask_affine, mask_meta = load_volume(
                        mask_path
                    )

                    # Validate mask geometry against MRI
                    geometry_matches = (
                        mask.shape == vol.shape
                        and np.allclose(
                            affine,
                            mask_affine,
                            atol=1e-4
                        )
                        and np.allclose(
                            spacing,
                            mask_spacing,
                            atol=1e-4
                        )
                    )

                    if geometry_matches:
                        mask_values = np.unique(mask)

                        if np.isin(mask_values, [0, 1]).all():
                            st.session_state["mask"] = mask
                            st.success("Matching binary segmentation mask loaded!")
                        else:
                            st.warning(
                                "Mask is not binary. Overlay was not enabled."
                            )
                    else:
                        st.warning(
                            "Mask geometry does not match MRI. "
                            "Overlay was not enabled."
                        )
                else:
                    st.warning("No matching mask.nii.gz found.")

            st.success("MRI loaded and validated successfully!")

            st.write("**Volume shape:**", vol.shape)
            st.write("**Voxel spacing (Z,Y,X):**", spacing)
            st.write("**Format:**", meta.get("format", "Unknown"))

            if "mask" in st.session_state:
                st.write(
                    "**Mask foreground voxels:**",
                    int(np.count_nonzero(st.session_state["mask"]))
                )

            st.info("Open the 2D Viewer from the sidebar.")

        except Exception as error:
            st.error(f"Unable to load volume: {error}")