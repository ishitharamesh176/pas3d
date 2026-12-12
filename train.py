
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split

from monai.data import Dataset, DataLoader, list_data_collate
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    EnsureTyped,
)
from monai.losses import DiceLoss
from monai.inferers import sliding_window_inference

from core.model_unet import build_unet


# -----------------------------
# CONFIGURATION
# -----------------------------

SEED = 42

DATA_DIR = Path("../data")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROI_SIZE = (64, 64, 32)

BATCH_SIZE = 1
EPOCHS = 3

LEARNING_RATE = 1e-4


# -----------------------------
# REPRODUCIBILITY
# -----------------------------

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# FIND DATASET FILES
# -----------------------------

def find_cases(folder):

    cases = []

    folder_path = DATA_DIR / folder

    if not folder_path.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder_path}"
        )

    for image_path in folder_path.rglob("*_image.nii.gz"):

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
            f"Only {len(cases)} training cases found."
        )

    labels = [
        case["case_id"].rsplit("_", 1)[-1]
        for case in cases
    ]

    train_cases, val_cases = train_test_split(
        cases,
        test_size=0.2,
        random_state=SEED,
        stratify=labels
    )

    print("\nDATASET SPLIT")
    print("----------------------")
    print("Training:", len(train_cases))
    print("Validation:", len(val_cases))

    return train_cases, val_cases


# -----------------------------
# TRAINING TRANSFORMS
# -----------------------------

def get_train_transforms():

    return Compose([

        LoadImaged(
            keys=["image", "label"]
        ),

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
            num_samples=2
        ),

        RandFlipd(
            keys=["image", "label"],
            prob=0.5,
            spatial_axis=0
        ),

        RandFlipd(
            keys=["image", "label"],
            prob=0.5,
            spatial_axis=1
        ),

        EnsureTyped(
            keys=["image", "label"]
        )

    ])


# -----------------------------
# VALIDATION / TEST TRANSFORMS
# -----------------------------

def get_eval_transforms():

    return Compose([

        LoadImaged(
            keys=["image", "label"]
        ),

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

    intersection = torch.logical_and(
        prediction, target
    ).sum().float()

    denominator = (
        prediction.sum().float()
        + target.sum().float()
    )

    if denominator.item() == 0:
        return 1.0

    return (
        (2.0 * intersection) / denominator
    ).item()


# -----------------------------
# MODEL EVALUATION
# -----------------------------

def evaluate(model, loader):

    model.eval()

    scores = []

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            outputs = sliding_window_inference(
                inputs=images,
                roi_size=ROI_SIZE,
                sw_batch_size=1,
                predictor=model
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            targets = labels[:, 0].long()

            for i in range(predictions.shape[0]):

                dice = calculate_dice(
                    predictions[i],
                    targets[i]
                )

                scores.append(dice)

    return float(np.mean(scores)) if scores else 0.0


# -----------------------------
# TRAINING FUNCTION
# -----------------------------

def train():

    set_seed()

    # Load official training and test folders separately

    train_val_cases = find_cases("train")
    test_cases = find_cases("test")

    if not train_val_cases or not test_cases:

        raise FileNotFoundError(
            "Training or test MRI cases not found."
        )

    print("\nDATASET INFORMATION")
    print("----------------------")

    print(
        "Training + validation cases:",
        len(train_val_cases)
    )

    print(
        "Official test cases:",
        len(test_cases)
    )

    # Split only the official training folder

    train_cases, val_cases = split_cases(
        train_val_cases
    )

    # Create datasets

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

    # Create data loaders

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

    # Build model

    print("\nBuilding U-Net...")

    model = build_unet(
        in_channels=1,
        out_channels=2
    ).to(DEVICE)

    print("U-Net created successfully!")

    # Loss functions

    dice_loss = DiceLoss(
        to_onehot_y=True,
        softmax=True
    )

    cross_entropy = nn.CrossEntropyLoss()

    # Optimizer

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_dice = 0.0

    best_model_path = MODEL_DIR / "best_model_full.pth"

    # -----------------------------
    # TRAINING LOOP
    # -----------------------------

    print("\nStarting training...")
    print("Using device:", DEVICE)

    for epoch in range(EPOCHS):

        model.train()

        epoch_loss = 0.0

        for batch in train_loader:

            images = batch["image"].to(DEVICE)

            labels = batch["label"].to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            dice = dice_loss(
                outputs,
                labels
            )

            ce = cross_entropy(
                outputs,
                labels[:, 0].long()
            )

            loss = dice + ce

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()

        average_loss = (
            epoch_loss / max(len(train_loader), 1)
        )

        # Validation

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

        if val_dice > best_val_dice:

            best_val_dice = val_dice

            torch.save(
                model.state_dict(),
                best_model_path
            )

            print("Best model saved!")

    # -----------------------------
    # FINAL TEST EVALUATION
    # -----------------------------

    print("\nLoading best model...")

    if not best_model_path.exists():

        raise FileNotFoundError(
            "Best model weights were not saved."
        )

    model.load_state_dict(
        torch.load(
            best_model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    print("\nEvaluating on official test dataset...")

    test_dice = evaluate(
        model,
        test_loader
    )

    # -----------------------------
    # SAVE METRICS
    # -----------------------------

    metrics = {

        "training_cases": len(train_cases),

        "validation_cases": len(val_cases),

        "test_cases": len(test_cases),

        "epochs": EPOCHS,

        "best_validation_dice": best_val_dice,

        "test_dice": test_dice,

        "device": str(DEVICE)

    }

    metrics_path = MODEL_DIR / "metrics_full.json"

    with open(metrics_path, "w") as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # -----------------------------
    # FINAL OUTPUT
    # -----------------------------

    print("\nTRAINING COMPLETED")
    print("----------------------")

    print(
        "Best validation Dice:",
        best_val_dice
    )

    print(
        "Official test Dice:",
        test_dice
    )

    print(
        "Model saved:",
        best_model_path
    )

    print(
        "Metrics saved:",
        metrics_path
    )


# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":

    train()
