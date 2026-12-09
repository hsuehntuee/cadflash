"""Track B's own image payload: the same dict as ``cadflash.core.events.image_payload``
(``{"kind": "image", "w", "h", "encoding": "png-b64", "data"}``) but encoded by OpenCV.

The shared encoder runs zlib level 6 over the raw rows in Python (about 9 ms for a
256 x 256 RGB error map); OpenCV at compression 1 with filter "none" takes well under a
millisecond and the output still decodes with ``cadflash.core.events.decode_image``
(which only accepts PNG filter type 0).
"""
from __future__ import annotations

import base64

import cv2
import numpy as np

PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 1]
if hasattr(cv2, "IMWRITE_PNG_FILTER") and hasattr(cv2, "IMWRITE_PNG_FILTER_NONE"):
    PNG_PARAMS += [cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_NONE]


def encode_png(img: np.ndarray) -> bytes:
    """PNG bytes of a uint8 HxW (gray) or HxWx3 (RGB) image."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if a.ndim == 3 and a.shape[2] == 3:
        a = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2BGR)  # OpenCV writes BGR
    elif a.ndim == 2:
        a = np.ascontiguousarray(a)
    else:
        raise ValueError("image must be HxW or HxWx3")
    ok, buf = cv2.imencode(".png", a, PNG_PARAMS)
    if not ok:
        raise ValueError("cv2.imencode failed")
    return buf.tobytes()


def image_payload(img: np.ndarray) -> dict:
    a = np.asarray(img)
    return {"kind": "image", "w": int(a.shape[1]), "h": int(a.shape[0]), "encoding": "png-b64",
            "data": base64.b64encode(encode_png(a)).decode("ascii")}


def decode_payload(p: dict) -> np.ndarray:
    """Inverse of :func:`image_payload` (RGB or gray), for tests and tools."""
    buf = np.frombuffer(base64.b64decode(p["data"]), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("not a PNG")
    return img[:, :, ::-1] if img.ndim == 3 else img
