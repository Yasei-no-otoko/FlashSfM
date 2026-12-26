"""Similarity alignment of camera centres"""

import numpy as np


def umeyama(a, b, w=None):  # b ~ s R a + t
    w = np.ones(len(a)) if w is None else w
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    A, Bm = a - ma, b - mb
    U, D, Vt = np.linalg.svd((Bm * w[:, None]).T @ A)
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / (w @ (A**2).sum(1))
    return s, R, mb - s * R @ ma


def align(c, cg, it=20):
    w = np.ones(len(c))
    for _ in range(it):
        s, R, t = umeyama(c, cg, w)
        e = np.linalg.norm(s * c @ R.T + t - cg, axis=1)
        w = 1 / np.maximum(e, 1e-3 * np.median(np.linalg.norm(cg - np.median(cg, 0), axis=1)))
    return s, R, t, e
