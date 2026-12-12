import numpy as np

MIN_SLICES = 16
MIN_SPACING_MM = 0.3
MAX_SPACING_MM = 10.0

def _check(name, passed, message):
    return {"name": name, "passed": bool(passed), "message": message}

def validate_volume(vol, spacing) -> dict:
    """Returns {'checks': [{'name','passed','message'}], 'all_passed': bool}."""
    checks = []
    vol = np.asarray(vol)

    checks.append(_check("3D shape", vol.ndim == 3 and vol.size > 0,
                         f"shape={vol.shape}"))

    finite = bool(np.isfinite(vol).all()) if vol.size else False
    checks.append(_check("Finite values", finite,
                         "all voxels are finite" if finite else "NaN or inf found"))

    vmin = float(np.min(vol)) if vol.size else 0.0
    vmax = float(np.max(vol)) if vol.size else 0.0
    checks.append(_check("Intensity range", vmax > vmin,
                         f"min={vmin:.2f}, max={vmax:.2f}"))

    spacing = tuple(float(s) for s in spacing)
    ok_spacing = all(MIN_SPACING_MM <= s <= MAX_SPACING_MM for s in spacing)
    checks.append(_check("Voxel spacing", ok_spacing,
                         f"spacing (z,y,x)={spacing} mm, expected {MIN_SPACING_MM} to {MAX_SPACING_MM}"))

    nz = vol.shape[0] if vol.ndim == 3 else 0
    checks.append(_check("Slice count", nz >= MIN_SLICES,
                         f"{nz} slices, minimum {MIN_SLICES}"))

    all_passed = all(c["passed"] for c in checks)
    return {"checks": checks, "all_passed": all_passed}
