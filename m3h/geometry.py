"""Alignment and skinning helpers (NumPy, Python 3.8 compatible)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


# ----------------------------------------------------------------------------- alignment
def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity transform with dst ~= s * R @ src + t (Umeyama 1991).

    Returns (s, R, t). R is a proper rotation (det = +1).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = (xs ** 2).sum() / len(src)
        s = float(np.trace(np.diag(D) @ S) / var_s)
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return s * (np.asarray(points) @ R.T) + t


def icp_similarity(src: np.ndarray, dst: np.ndarray, iters: int = 50, init=None):
    """Point-to-point ICP with scale, used only when no vertex correspondences exist."""
    if init is None:
        s = np.ptp(dst[:, 1]) / max(np.ptp(src[:, 1]), 1e-8)
        init = (s, np.eye(3), dst.mean(0) - s * src.mean(0))
    s, R, t = init
    tree = cKDTree(dst)
    for _ in range(iters):
        cur = apply_sim(src, s, R, t)
        _, idx = tree.query(cur)
        s, R, t = umeyama(src, dst[idx])
    return s, R, t


# ----------------------------------------------------------------------------- skinning
def nn_skinning(query: np.ndarray, body_verts: np.ndarray, k: int = 3):
    """ECON avatarizer's transfer rule: k=3 nearest body vertices, weights exp(-d^2), d in metres.

    Returns (idx (N,k), w (N,k)) to blend any per-body-vertex quantity.
    """
    d, idx = cKDTree(body_verts).query(query, k=k)
    w = np.exp(-(d ** 2))
    w /= w.sum(1, keepdims=True)
    return idx, w


def blend(per_body: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Blend a per-body-vertex array (V, ...) to query points with (idx, w)."""
    return (per_body[idx] * w.reshape(w.shape + (1,) * (per_body.ndim - 1))).sum(1)


def repose_points(points_world, lbs_w, A_src, A_tgt, pose_off_src, pose_off_tgt,
                  transl_src, transl_tgt, G_src=None, G_tgt=None):
    """Move points from the source pose to the target pose with linear blend skinning.

    points_world : (N,3) points in the dataset/world frame at the source pose
    lbs_w        : (N,J) skinning weights of each point
    A_src, A_tgt : (J,4,4) SMPL-X joint transforms (from batch_rigid_transform) for each pose
    pose_off_*   : (N,3) pose-corrective offsets transferred to the points (zeros to disable)
    transl_*     : (3,) SMPL-X translation of each pose
    G_*          : optional (4,4) rigid map model-frame -> world-frame for each frame
    """
    def to_h(x):
        return np.concatenate([x, np.ones((len(x), 1))], 1)

    x = np.asarray(points_world, dtype=np.float64)
    if G_src is not None:
        x = (to_h(x) @ np.linalg.inv(G_src).T)[:, :3]
    T_src = np.einsum("nj,jab->nab", lbs_w, A_src)
    T_tgt = np.einsum("nj,jab->nab", lbs_w, A_tgt)
    x = x - transl_src
    x_c = np.einsum("nab,nb->na", np.linalg.inv(T_src), to_h(x))[:, :3] - pose_off_src
    y = np.einsum("nab,nb->na", T_tgt, to_h(x_c + pose_off_tgt))[:, :3] + transl_tgt
    if G_tgt is not None:
        y = (to_h(y) @ G_tgt.T)[:, :3]
    return y


def edge_stretch(faces: np.ndarray, verts_before: np.ndarray, verts_after: np.ndarray,
                 thresholds=(1.5, 2.0)):
    """Fraction (%) of unique edges whose length grew by more than each threshold."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    l0 = np.linalg.norm(verts_before[e[:, 0]] - verts_before[e[:, 1]], axis=1)
    l1 = np.linalg.norm(verts_after[e[:, 0]] - verts_after[e[:, 1]], axis=1)
    ratio = l1 / np.maximum(l0, 1e-8)
    return {f"stretch>{t}x_pct": float(100.0 * (ratio > t).mean()) for t in thresholds}
