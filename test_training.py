
import torch
import torch.nn as nn

from monai.data import Dataset, list_data_collate
from torch.utils.data import DataLoader
from monai.losses import DiceLoss

from train import (
    find_cases,
    get_train_transforms,
    DEVICE
)

from core.model_unet import build_unet


print("Finding one MRI case...")

cases = find_cases("train")

dataset = Dataset(
    data=cases[:1],
    transform=get_train_transforms()
)

loader = DataLoader(
    dataset,
    batch_size=1,
    collate_fn=list_data_collate,
    num_workers=0
)

batch = next(iter(loader))

image = batch["image"].to(DEVICE)
label = batch["label"].long().to(DEVICE)

print("Image shape:", image.shape)
print("Mask shape:", label.shape)

print("\nBuilding U-Net...")

model = build_unet(
    in_channels=1,
    out_channels=2
).to(DEVICE)

print("U-Net created successfully!")

print("\nTesting forward pass...")

model.train()

logits = model(image)

print("Output shape:", logits.shape)

print("\nTesting loss calculation...")

dice_loss = DiceLoss(
    to_onehot_y=True,
    softmax=True
)

cross_entropy = nn.CrossEntropyLoss()

loss = (
    dice_loss(logits, label)
    + cross_entropy(logits, label.squeeze(1))
)

print("Loss:", loss.item())

print("\nTesting backward pass...")

loss.backward()

print("Backward pass successful!")

print("\nALL TESTS PASSED!")
