"""Strict calibrated stitching: every declared tile must be used."""

from pathlib import Path
import cv2
import numpy as np
from .artifacts import write_json
from .image_io import tiff_info, read_image, write_image
from .storage import is_sidecar


def read_pixel_size(path):
    info = tiff_info(path)
    if not np.isclose(info["pixel_size_x_um"], info["pixel_size_y_um"]):
        raise ValueError("Scalar calibration requested for anisotropic pixels")
    return info["pixel_size_x_um"]


def tile_paths(directory):
    return sorted(
        p
        for p in Path(directory).rglob("*")
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff") and not is_sidecar(p.as_posix())
    )


def to_uint8(img):
    """uint8 passes through; 12-bit data in a uint16 container is shifted down by 4 bits."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        if img.max() > 4095:
            raise ValueError("uint16 tile exceeds the 12-bit range; scaling is unverified")
        return (img >> 4).astype(np.uint8)
    raise ValueError(f"Unsupported tile dtype: {img.dtype}")


def stitch(tile_dir, out_path="mosaic.ome.tif", *, paths=None, max_input_gb=2.0, provenance=None):
    paths = list(paths) if paths is not None else tile_paths(tile_dir)
    if not paths:
        raise ValueError("No TIFF tiles supplied")
    infos = [tiff_info(p) for p in paths]
    scales = [(i["pixel_size_x_um"], i["pixel_size_y_um"]) for i in infos]
    if any(not np.allclose(s, scales[0], rtol=1e-6, atol=0) for s in scales):
        raise ValueError("Tiles have inconsistent physical calibration")
    if not np.isclose(*scales[0], rtol=1e-6, atol=0):
        raise ValueError("Stitching anisotropic pixels needs a calibrated resampling step")
    if any(i["dtype"] not in ("uint8", "uint16") or len(i["shape"]) != 3 for i in infos):
        raise ValueError("Stitching requires single-plane uint8 or 12-bit uint16 RGB TIFFs")
    decoded_bytes = sum(int(np.prod(i["shape"])) for i in infos)
    if decoded_bytes > max_input_gb * 1e9:
        raise MemoryError(
            f"Tiles alone need {decoded_bytes / 1e9:.2f} GB; input limit is {max_input_gb} GB. "
            "Choose a smaller pilot or explicitly raise the limit on a profiled machine."
        )
    images = [to_uint8(read_image(p)[0]) for p in paths]
    coverage = {
        "expected": [p.name for p in paths],
        "input_files": [str(p) for p in paths],
        "used": [],
        "excluded": [],
        "complete": False,
        "transforms": [],
    }
    if len(images) == 1:
        mosaic = images[0]
        used = [0]
    else:
        st = cv2.Stitcher.create(cv2.Stitcher_SCANS)
        st.setCompositingResol(-1)  # do not silently downsample at rendering time
        status, mosaic = st.stitch(images)
        used = list(map(int, st.component())) if status == cv2.Stitcher_OK else []
        for cam in st.cameras() if status == cv2.Stitcher_OK else []:
            matrix = np.asarray(cam.R)
            coverage["transforms"].append({"R": matrix.tolist(), "K": cam.K().tolist()})
            singular = np.linalg.svd(matrix[:2, :2], compute_uv=False)
            coverage["transforms"][-1]["singular_values"] = singular.tolist()
        bad = [
            i
            for i, t in enumerate(coverage["transforms"])
            if not np.allclose(t["singular_values"], 1.0, atol=0.01, rtol=0)
        ]
        if bad:
            coverage["scale_check_failed_cameras"] = bad
            coverage["used"] = [paths[i].name for i in used]
            coverage["excluded"] = [paths[i].name for i in range(len(paths)) if i not in used]
            write_json(Path(out_path).with_name("coverage.json"), coverage)
            raise ValueError(
                f"Registration changes physical scale by more than 1% for {len(bad)} cameras; "
                "review tile transforms"
            )
        if status != cv2.Stitcher_OK:
            write_json(Path(out_path).with_name("coverage.json"), coverage)
            raise RuntimeError(f"Stitching failed with status code {status}")
    coverage["used"] = [paths[i].name for i in used]
    coverage["excluded"] = [paths[i].name for i in range(len(paths)) if i not in used]
    coverage["complete"] = len(used) == len(paths)
    write_json(Path(out_path).with_name("coverage.json"), coverage)
    if not coverage["complete"]:
        raise ValueError(f"Incomplete mosaic: excluded tiles {coverage['excluded']}")
    write_image(out_path, mosaic, scales[0], provenance)
    return coverage
