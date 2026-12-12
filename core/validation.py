
import numpy as np

MIN_SLICES = 16
MIN_SPACING_MM = 0.3
MAX_SPACING_MM = 10.0


def _check(name, passed, message):
    return {
        "name": name,
        "passed": bool(passed),
        "message": message
    }


def validate_volume(vol, spacing, affine=None) -> dict:
    checks = []
    vol = np.asarray(vol)

    # 1. Check 3D shape
    valid_shape = (
        vol.ndim == 3
        and vol.size > 0
        and all(d > 0 for d in vol.shape)
    )

    checks.append(
        _check("3D shape", valid_shape, f"shape={vol.shape}")
    )

    if not valid_shape:
        return {"checks": checks, "all_passed": False}

    # 2. Check finite values
    finite = bool(np.isfinite(vol).all())

    checks.append(
        _check(
            "Finite values",
            finite,
            "All voxels are finite" if finite else "NaN or inf found"
        )
    )

    # 3. Check intensity range
    if finite:
        vmin = float(np.min(vol))
        vmax = float(np.max(vol))
        valid_intensity = vmax > vmin

        checks.append(
            _check(
                "Intensity range",
                valid_intensity,
                f"min={vmin:.2f}, max={vmax:.2f}"
            )
        )

    # 4. Check voxel spacing
    try:
        spacing = np.asarray(spacing, dtype=np.float64)
        valid_spacing = (
            spacing.shape == (3,)
            and np.isfinite(spacing).all()
            and np.all(spacing >= MIN_SPACING_MM)
            and np.all(spacing <= MAX_SPACING_MM)
        )
        spacing_message = f"spacing (Z,Y,X)={tuple(spacing)} mm"
    except (TypeError, ValueError):
        valid_spacing = False
        spacing_message = "Invalid spacing information"

    checks.append(
        _check("Voxel spacing", valid_spacing, spacing_message)
    )

    # 5. Check slice count
    nz = vol.shape[0]

    checks.append(
        _check(
            "Slice count",
            nz >= MIN_SLICES,
            f"{nz} slices; minimum required={MIN_SLICES}"
        )
    )

    # 6. Check affine geometry when provided
    if affine is not None:
        try:
            affine = np.asarray(affine, dtype=np.float64)

            valid_affine = (
                affine.shape == (4, 4)
                and np.isfinite(affine).all()
                and np.allclose(
                    affine[3],
                    [0, 0, 0, 1],
                    atol=1e-6
                )
                and abs(np.linalg.det(affine[:3, :3])) > 1e-8
            )
        except (TypeError, ValueError, np.linalg.LinAlgError):
            valid_affine = False

        checks.append(
            _check(
                "Affine geometry",
                valid_affine,
                "Valid 4x4 affine" if valid_affine else "Invalid affine geometry"
            )
        )

        if valid_affine:
            matrix = affine[:3, :3]
            lengths = np.linalg.norm(matrix, axis=0)

            directions = matrix / lengths
            orthogonal = np.allclose(
                directions.T @ directions,
                np.eye(3),
                atol=1e-3
            )

            checks.append(
                _check(
                    "Orientation geometry",
                    orthogonal,
                    "Orientation axes are orthogonal"
                    if orthogonal
                    else "Orientation axes are not orthogonal"
                )
            )

    all_passed = all(check["passed"] for check in checks)

    return {
        "checks": checks,
        "all_passed": all_passed
    }
