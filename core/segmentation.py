
"""
Person B: PAS-3D segmentation module.

Includes:
1. Seeded region growing
2. Morphological cleanup
3. 3D U-Net sliding-window inference

Input and output volume order: (Z, Y, X).
"""

import numpy as np
import SimpleITK as sitk
import torch

from monai.inferers import sliding_window_inference


def load_image(path: str) -> sitk.Image:
    return sitk.ReadImage(path, sitk.sitkFloat32)


def region_grow_mask(
    image: sitk.Image,
    seeds,
    lower: float,
    upper: float,
    cleanup_radius: int = 2
) -> np.ndarray:

    image = sitk.Cast(image, sitk.sitkFloat32)

    seed_list = [
        tuple(int(v) for v in seed)
        for seed in seeds
    ]

    seg = sitk.ConnectedThreshold(
        image,
        seedList=seed_list,
        lower=float(lower),
        upper=float(upper)
    )

    radius = [int(cleanup_radius)] * 3

    seg = sitk.BinaryMorphologicalOpening(seg, radius)
    seg = sitk.BinaryMorphologicalClosing(seg, radius)
    seg = sitk.BinaryFillhole(seg)

    components = sitk.ConnectedComponent(seg)

    components = sitk.RelabelComponent(
        components,
        sortByObjectSize=True
    )

    seg = sitk.Cast(
        components == 1,
        sitk.sitkUInt8
    )

    return sitk.GetArrayFromImage(seg).astype(bool)


def sliding_window_mask(
    volume: np.ndarray,
    model: torch.nn.Module,
    roi_size=(64, 64, 32),
    sw_batch_size=1,
    device=None
) -> np.ndarray:
    """
    Perform sliding-window inference on a 3D MRI volume.

    Args:
        volume: MRI numpy array in (Z, Y, X) order.
        model: Trained 3D U-Net.
        roi_size: Inference patch dimensions.
        sw_batch_size: Number of windows processed together.
        device: CPU or CUDA device.

    Returns:
        Boolean segmentation mask in original (Z, Y, X) shape.
    """

    volume = np.asarray(volume, dtype=np.float32)

    if volume.ndim != 3:
        raise ValueError(
            "Expected a 3D MRI volume in (Z, Y, X) order."
        )

    if not np.isfinite(volume).all():
        raise ValueError("MRI volume contains invalid values.")

    if device is None:
        device = next(model.parameters()).device

    device = torch.device(device)

    # Normalize MRI intensities
    minimum = volume.min()
    maximum = volume.max()

    if maximum > minimum:
        volume = (volume - minimum) / (maximum - minimum)
    else:
        volume = np.zeros_like(volume)

    # Convert to [Batch, Channel, Z, Y, X]
    image_tensor = torch.from_numpy(
        np.ascontiguousarray(volume)
    ).unsqueeze(0).unsqueeze(0).to(device)

    model.eval()

    with torch.no_grad():

        logits = sliding_window_inference(
            inputs=image_tensor,
            roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            predictor=model
        )

        prediction = torch.argmax(
            logits,
            dim=1
        )

    # Return boolean mask in original volume dimensions
    mask = prediction.squeeze(0).cpu().numpy().astype(bool)

    if mask.shape != volume.shape:
        raise RuntimeError(
            "Prediction shape does not match original MRI volume."
        )

    return mask
