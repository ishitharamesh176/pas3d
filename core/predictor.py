
"""Person B: Model loading and prediction interface."""

from pathlib import Path

import torch

from core.model_unet import build_unet
from core.segmentation import sliding_window_mask


def load_trained_model(
    weights_path="models/best_model_full.pth",
    device=None
):
    """Load trained U-Net weights and return a ready-to-use model."""

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    weights_path = Path(weights_path)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    model = build_unet(
        in_channels=1,
        out_channels=2
    )

    state_dict = torch.load(
        weights_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def predict_mask(volume, model, device=None):
    """Return a Boolean segmentation mask in (Z, Y, X) order."""

    return sliding_window_mask(
        volume=volume,
        model=model,
        device=device
    )
