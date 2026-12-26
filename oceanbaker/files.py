"""Reads and writes displacement maps as EXR."""

import os
import numpy as np


def read_exr(path):
    """Channels by name."""
    try:
        import OpenEXR
    except ImportError:
        raise ImportError("EXR files need the OpenEXR package:  python -m pip install OpenEXR")
    with OpenEXR.File(os.fspath(path), separate_channels=True) as f:
        return {k: np.asarray(v.pixels, np.float32) for k, v in f.channels().items()}


def write_exr(path, channels, half=False):
    """channels: name to a 2D array. Full floats by default: height maps show steps in half floats."""
    import OpenEXR

    kind = np.float16 if half else np.float32
    with OpenEXR.File(
        {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
        {k: np.ascontiguousarray(v, kind) for k, v in channels.items()},
    ) as f:
        f.write(os.fspath(path))


def read_push(path, order="rgb", scale=1.0, flip=False):
    """push_x, lift, push_z from an EXR. order: which channel holds which, "rgb" for x in red, height in green, z in blue; "rbg" when
    height is in blue.  flip: the picture's top row is the far side (+v up), as some packages write it."""
    c = read_exr(path)
    by = {k.split(".")[-1].lower(): v for k, v in c.items()}
    if not all(q in by for q in "rgb"):
        raise ValueError(f"{path} holds channels {sorted(c)}, not R, G and B")
    x, h, z = [by[q].astype(float) * scale for q in order]
    return (x[::-1], h[::-1], z[::-1]) if flip else (x, h, z)
