
import numpy as np
import torch

from core.model_unet import build_unet
from core.predictor import predict_mask

device = torch.device("cpu")

print("Building temporary U-Net...")
model = build_unet().to(device)
model.eval()

print("\nTEST 1: Valid MRI input")

volume = np.random.rand(40, 64, 64).astype(np.float32)
mask = predict_mask(volume, model, device=device)

assert mask.shape == volume.shape
assert mask.dtype == np.bool_

print("PASSED: Correct Boolean mask returned.")

print("\nTEST 2: Invalid 2D input")

try:
    predict_mask(np.random.rand(64, 64), model, device=device)
    raise AssertionError("2D input was not rejected.")
except ValueError:
    print("PASSED: 2D input rejected.")

print("\nTEST 3: Input containing NaN")

invalid_volume = np.random.rand(40, 64, 64).astype(np.float32)
invalid_volume[0, 0, 0] = np.nan

try:
    predict_mask(invalid_volume, model, device=device)
    raise AssertionError("NaN input was not rejected.")
except ValueError:
    print("PASSED: NaN input rejected.")

print("\nTEST 4: Input containing infinity")

invalid_volume = np.random.rand(40, 64, 64).astype(np.float32)
invalid_volume[0, 0, 0] = np.inf

try:
    predict_mask(invalid_volume, model, device=device)
    raise AssertionError("Infinite input was not rejected.")
except ValueError:
    print("PASSED: Infinite input rejected.")

print("\nALL PREDICTOR TESTS PASSED!")
