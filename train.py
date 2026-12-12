
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from monai.data import Dataset, list_data_collate
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    ScaleIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
)
from monai.losses import DiceLoss
from monai.inferers import sliding_window_inference

from core.model_unet import build_unet


# -----------------------------
# SETTINGS
# -----------------------------

DATA_DIR = Path("../data")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROI_SIZE = (64, 64, 32)
BATCH_SIZE = 1
EPOCHS = 1
LEARNING_RATE = 1e-4
SEED = 42


# -----------------------------
# REPRODUCIBILITY
# -----------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# -----------------------------
# FIND DATASET FILES
# -----------------------------

def find_cases():

    cases = []

    for image_path in DATA_DIR.rglob("*_image.nii.gz"):

        case_folder = image_path.parent
        mask_path = case_folder / "mask.nii.gz"

        if mask_path.exists():

            cases.append({
                "image": str(image_path),
                "label": str(mask_path),
                "case_id": case_folder.name
            })

    return sorted(cases, key=lambda x: x["case_id"])


# -----------------------------
# PATIENT-LEVEL DATA SPLIT
# -----------------------------

def split_cases(cases):

    if len(cases) < 10:
        raise ValueError(
            f"Only {len(cases)} cases found. "
            "At least 10 cases are required."
        )

    train_cases, remaining_cases = train_test_split(
        cases,
        test_size=0.2,
        random_state=SEED
    )

    val_cases, test_cases = train_test_split(
        remaining_cases,
        test_size=0.5,
        random_state=SEED
    )

    print("\nDATASET SPLIT")
    print("----------------------")
    print("Training:", len(train_cases))
    print("Validation:", len(val_cases))
    print("Testing:", len(test_cases))

    return train_cases, val_cases, test_cases


# -----------------------------
# TRAINING TRANSFORMS
# -----------------------------

def get_train_transforms():

    return Compose([

        LoadImaged(keys=["image", "label"]),

        EnsureChannelFirstd(
            keys=["image", "label"]
        ),

        ScaleIntensityd(
            keys=["image"]
        ),

        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=ROI_SIZE,
            pos=1,
            neg=1,
            num_samples=2,
            image_key="image",
            image_threshold=0
        ),

        RandFlipd(
            keys=["image", "label"],
            prob=0.5,
            spatial_axis=0
        ),

        EnsureTyped(
            keys=["image", "label"]
        )
    ])


# -----------------------------
# VALIDATION TRANSFORMS
# -----------------------------

def get_eval_transforms():

    return Compose([

        LoadImaged(keys=["image", "label"]),

        EnsureChannelFirstd(
            keys=["image", "label"]
        ),

        ScaleIntensityd(
            keys=["image"]
        ),

        EnsureTyped(
            keys=["image", "label"]
        )
    ])


# -----------------------------
# DICE SCORE
# -----------------------------

def calculate_dice(prediction, target):

    prediction = prediction.bool()
    target = target.bool()

    intersection = (
        prediction & target
    ).sum().item()

    denominator = (
        prediction.sum().item()
        + target.sum().item()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
    ) / denominator


# -----------------------------
# VALIDATION
# -----------------------------

def evaluate(model, loader):

    model.eval()

    scores = []

    with torch.no_grad():

        for batch in loader:

            image = batch["image"].to(DEVICE)
            label = batch["label"].to(DEVICE)

            logits = sliding_window_inference(
                image,
                ROI_SIZE,
                1,
                model
            )

            prediction = torch.argmax(
                logits,
                dim=1,
                keepdim=True
            )

            dice = calculate_dice(
                prediction,
                label > 0
            )

            scores.append(dice)

    return float(np.mean(scores)) if scores else 0.0


# -----------------------------
# TRAINING FUNCTION
# -----------------------------

def train():

    cases = find_cases()[:10]

    if not cases:

        raise FileNotFoundError(
            "No MRI cases found. Check the data folder."
        )

    print(f"\nTotal cases found: {len(cases)}")

    train_cases, val_cases, test_cases = split_cases(cases)

    train_dataset = Dataset(
        data=train_cases,
        transform=get_train_transforms()
    )

    val_dataset = Dataset(
        data=val_cases,
        transform=get_eval_transforms()
    )

    test_dataset = Dataset(
        data=test_cases,
        transform=get_eval_transforms()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=list_data_collate
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    print("\nUsing device:", DEVICE)

    # Build 3D U-Net
    model = build_unet(
        in_channels=1,
        out_channels=2
    ).to(DEVICE)

    # Dice + Cross Entropy loss
    dice_loss = DiceLoss(
        to_onehot_y=True,
        softmax=True
    )

    cross_entropy = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_dice = -1.0

    # -------------------------
    # EPOCH LOOP
    # -------------------------

    for epoch in range(EPOCHS):

        model.train()

        epoch_loss = 0.0

        for batch in train_loader:

            image = batch["image"].to(DEVICE)

            label = batch["label"].long().to(DEVICE)

            optimizer.zero_grad()

            logits = model(image)

            loss = (
                dice_loss(logits, label)
                + cross_entropy(
                    logits,
                    label.squeeze(1)
                )
            )

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()

        average_loss = (
            epoch_loss / max(len(train_loader), 1)
        )

        val_dice = evaluate(
            model,
            val_loader
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f} "
            f"| Validation Dice: {val_dice:.4f}"
        )

        # Save best model
        if val_dice > best_dice:

            best_dice = val_dice

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_model.pth"
            )

            print("Best model saved!")

    # -------------------------
    # FINAL TEST EVALUATION
    # -------------------------

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "best_model.pth",
            map_location=DEVICE
        )
    )

    test_dice = evaluate(
        model,
        test_loader
    )

    metrics = {
        "best_validation_dice": best_dice,
        "test_dice": test_dice,
        "train_cases": len(train_cases),
        "validation_cases": len(val_cases),
        "test_cases": len(test_cases)
    }

    with open(
        MODEL_DIR / "metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nTRAINING COMPLETED")
    print("----------------------")
    print("Best validation Dice:", best_dice)
    print("Test Dice:", test_dice)
    print("Model saved in models/best_model.pth")
    print("Metrics saved in models/metrics.json")


# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":
    train()
