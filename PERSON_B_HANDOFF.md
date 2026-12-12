
# Person B - Segmentation and Model Handoff

## 1. Responsibilities
Person B implemented:
- 3D U-Net model using MONAI.
- MRI segmentation utilities.
- Region-growing segmentation.
- Sliding-window model inference.
- Training and validation pipeline.
- Model loading and prediction interface.

## 2. Important Files

| File | Purpose |
|---|---|
| core/model_unet.py | Builds the 3D U-Net |
| core/segmentation.py | Region growing and sliding-window inference |
| core/predictor.py | Loads trained weights and predicts masks |
| train.py | Model training pipeline |
| test_training.py | Training smoke test |
| test_inference.py | Inference test |
| test_predictor.py | Predictor and invalid-input tests |
| test_integration.py | Integration checks |

## 3. Prediction Interface

Import:

    from core.predictor import load_trained_model, predict_mask

Load trained model:

    model = load_trained_model("models/best_model_full.pth")

Generate segmentation:

    mask = predict_mask(volume, model)

Input:
- MRI volume as a 3D NumPy array.
- Expected axis order: (Z, Y, X).

Output:
- Boolean NumPy mask.
- Same shape as the input MRI volume.

## 4. Training Configuration

- Architecture: 3D U-Net
- Framework: PyTorch and MONAI
- Input channels: 1
- Output classes: 2
- Optimizer: Adam
- Loss: Dice Loss + Cross Entropy
- Dataset split: Patient-level 80/20 training/validation split
- Official test set: Preserved separately

## 5. Verification Completed

- Python syntax compilation passed.
- U-Net forward and backward smoke tests passed.
- Sliding-window inference test passed.
- Predictor output shape and Boolean type verified.
- Invalid 2D, NaN and infinite inputs rejected.
- MRI loading and validation integration test passed.
- 2D viewer compatibility checked.

## 6. Important Limitations

- Full GPU training and evaluation have not been completed.
- Synthetic inference tests verify software functionality, not clinical segmentation accuracy.
- Model performance must be evaluated using trained weights and the held-out test dataset.
- This is a research and visualization prototype, not an autonomous clinical diagnostic system.

## 7. Integration Notes for Person C

Person C can use `load_trained_model()` and `predict_mask()` to obtain a segmentation mask.

The returned mask uses (Z, Y, X) ordering and Boolean values.

Ensure the MRI volume and mask have matching dimensions before 3D reconstruction.
