"""Shared pieces of the Track C (re-posing) evaluation: weight variants, skinning, metrics."""
from __future__ import annotations

import numpy as np
import trimesh

from . import skin_transfer as st


def parse_configs(spec: str):
    """'0.03:0.05,0.02:0.05' -> [(0.03, 0.05), (0.02, 0.05)]  (sigma, ell in metres)."""
    out = []
    for item in spec.split(","):
        if item.strip():
            s, l = item.split(":")
            out.append((float(s), float(l)))
    return out


def method_name(sigma, ell):
    return "econ_knn" if sigma <= 0 or ell <= 0 else f"ours_s{sigma * 100:g}cm_l{ell * 100:g}cm"


ROBUST = "robust_inpaint"


def weight_variants(V, F, body_V, body_W, body_F, configs, robust=True, only=None):
    """{name: (N,J) weights}: ECON's k-NN weights, the robust-inpainting baseline
    (Abdrashitov et al. 2023) and ours for every (sigma, ell). `only`: names to compute."""
    W0 = st.knn_weights(V, body_V, body_W)
    out = {"econ_knn": W0}
    if robust and (only is None or ROBUST in only):
        out[ROBUST] = st.robust_inpaint_weights(V, F, body_V, body_F, body_W)
    d = None
    for sigma, ell in configs:
        if sigma <= 0 or ell <= 0 or (only is not None and method_name(sigma, ell) not in only):
            continue
        if d is None:
            d = st.distance_to_body(V, body_V, body_F)
        out[method_name(sigma, ell)] = st.diffused_weights(V, F, body_V, body_W, body_F, sigma=sigma,
                                                           ell=ell, W_anchor=W0, dist=d)
    return out


# ----------------------------------------------------------------------------- penetration
def signed_distance_to_body(P, body_V, body_F):
    """Approximate signed distance (m) of points to the body: negative = inside.

    Sign from the normal of the closest body triangle (standard approximation).
    Uses PyTorch3D's CUDA kernel when available, else trimesh.
    """
    P = np.asarray(P, np.float64)
    bv = np.asarray(body_V, np.float64)
    bf = np.asarray(body_F, np.int64)
    if st.signed_volume(bv, bf) < 0:          # make face normals point outwards
        bf = bf[:, [0, 2, 1]]
    tri = bv[bf]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    fid = None
    try:
        import torch

        if torch.cuda.is_available():
            from pytorch3d import _C

            dev = torch.device("cuda")
            p = torch.as_tensor(P, dtype=torch.float32, device=dev)
            t = torch.as_tensor(tri, dtype=torch.float32, device=dev)
            z = torch.zeros(1, dtype=torch.int64, device=dev)
            d2, idx = _C.point_face_dist_forward(p, z, t, z, len(p), 1e-10)
            dist, fid = d2.clamp_min(0).sqrt().cpu().numpy(), idx.cpu().numpy()
    except Exception:
        fid = None
    if fid is None:
        closest, dist, fid = trimesh.proximity.closest_point(trimesh.Trimesh(bv, bf, process=False), P)
    sign = np.sign(((P - tri[fid, 0]) * n[fid]).sum(1))
    sign[sign == 0] = 1
    return sign * dist


def penetration_pct(V, body_V, body_F, tol=0.005):
    """% of clothed-mesh vertices more than `tol` metres inside the body."""
    return float(100.0 * (signed_distance_to_body(V, body_V, body_F) < -tol).mean())


def body_joint_proxies(body_V, body_W, thr=0.3, min_count=10):
    """Joint locations from the skin alone: centroid of the vertices shared by two bones
    (both weights > thr), i.e. the blend zone around each articulation."""
    M = (body_W > thr).astype(np.float64)
    C = M.T @ M
    out = []
    J = body_W.shape[1]
    for a in range(J):
        for b in range(a + 1, J):
            if C[a, b] >= min_count:
                m = (M[:, a] > 0) & (M[:, b] > 0)
                out.append(body_V[m].mean(0))
    return np.array(out)
