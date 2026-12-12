
from pathlib import Path

import numpy as np

from io_loader import load_pasd_case
from validation import validate_volume
from viewer2d import render_slice


def main():
    print("PAS-3D integration test")
    print("-" * 40)

    # Find one available training case
    data_dir = Path("../data/train")

    cases = sorted(
        folder for folder in data_dir.iterdir()
        if folder.is_dir()
    )

    if not cases:
        raise FileNotFoundError(
            "No PASD cases found in ../data/train"
        )

    case_path = cases[0]
    print("Selected case:", case_path.name)

    # 1. Load MRI and ground-truth mask
    print("\n1. Testing MRI loading...")

    case = load_pasd_case(str(case_path))
    volume = case["volume"]
    mask = case["mask"]

    image = volume["array"]

    print("MRI shape:", image.shape)
    print("MRI dtype:", image.dtype)
    print("Spacing:", volume["spacing"])

    assert image.ndim == 3
    print("MRI loading PASSED")

    # 2. Validate MRI
    print("\n2. Testing volume validation...")

    result = validate_volume(volume)

    for check in result["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status}: {check['name']} - {check['message']}")

    if not result["passed"]:
        raise RuntimeError("Volume validation failed")

    print("Volume validation PASSED")

    # 3. Check mask compatibility
    print("\n3. Testing mask compatibility...")

    if mask is not None:
        print("Mask shape:", mask.shape)
        assert mask.shape == image.shape
        print("Mask shape compatibility PASSED")
    else:
        print("No ground-truth mask available for this case.")

    # 4. Test 2D viewer
    print("\n4. Testing 2D slice rendering...")

    index = image.shape[0] // 2

    low, high = np.percentile(image, [5, 95])
    window = max(float(high - low), 1e-6)
    level = float((high + low) / 2)

    rendered = render_slice(
        image,
        plane="axial",
        index=index,
        window=window,
        level=level,
        mask=mask
    )

    print("Rendered image shape:", rendered.shape)
    print("Rendered image dtype:", rendered.dtype)

    assert rendered.ndim == 3
    assert rendered.shape[2] == 3
    assert rendered.dtype == np.uint8

    print("2D viewer PASSED")

    print("\n" + "=" * 40)
    print("ALL INTEGRATION TESTS PASSED!")
    print("=" * 40)


if __name__ == "__main__":
    main()
