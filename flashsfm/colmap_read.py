"""Minimal COLMAP model reader (numpy only) and a robust similarity fit, for comparisons."""

import struct, os, numpy as np
from .evalpose_math import align

NP = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}


def read_poses(p):
    """name without extension -> (R, t, fx / image width, fy / image height)"""
    b = open(p + "/cameras.bin", "rb").read()
    o = 8
    C = {}
    for _ in range(struct.unpack_from("<Q", b)[0]):
        i, m, w, h = struct.unpack_from("<iiQQ", b, o)
        o += 24
        x, y = struct.unpack_from("<2d", b, o)
        C[i] = x / w, (y if m in (1, 4, 5, 6) else x) / h
        o += 8 * NP[m]
    b = open(p + "/images.bin", "rb").read()
    o = 8
    P = {}
    for _ in range(struct.unpack_from("<Q", b)[0]):
        v = struct.unpack_from("<I7dI", b, o)
        o += 64
        e = b.index(b"\0", o)
        n = os.path.splitext(b[o:e].decode())[0]
        o = e + 1
        o += 8 + 24 * struct.unpack_from("<Q", b, o)[0]
        w, x, y, z = np.array(v[1:5]) / np.linalg.norm(v[1:5])
        P[n] = (
            np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            ),
            np.array(v[5:8]),
            *C[v[8]],
        )
    return P


def robust_align(a, b):
    return align(a, b)[:3]
