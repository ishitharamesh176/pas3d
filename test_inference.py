
import numpy as np
import torch

from core.model_unet import build_unet
from core.segmentation import sliding_window_mask


print("Building U-Net...")

model = build_unet(
    in_channels=1,
    out_channels=2
)

print("Loading test volume...")

volume = np.random.rand(55, 560, 560).astype(np.float32)

print("Original volume shape:", volume.shape)

print("\nRunning sliding-window inference...")

mask = sliding_window_mask(
    volume=volume,
    model=model,
    roi_size=(64, 64, 32),
    sw_batch_size=1,
    device="cpu"
)

print("\nInference completed!")

print("Mask shape:", mask.shape)
print("Mask data type:", mask.dtype)
print("Boolean mask:", mask.dtype == np.bool_)
print("Original shape preserved:", mask.shape == volume.shape)

assert mask.shape == volume.shape
assert mask.dtype == np.bool_

print("\nALL INFERENCE TESTS PASSED!")
