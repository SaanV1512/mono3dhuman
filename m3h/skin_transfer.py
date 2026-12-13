"""Skinning-weight transfer from a fitted body (SMPL / SMPL-X) to a clothed mesh, and skinning.

Two ways to give every vertex of a clothed mesh skinning weights:

* ``knn_weights``      : ECON's rule. Average the weights of the k=3 nearest body vertices in 3D
                         (exp(-d^2) blending, d in metres). "Nearest" is measured straight through
                         space, so a coat tail or a skirt between the legs can take the weights of a
                         limb it is not attached to.
* ``diffused_weights`` : ours. Keep the body's weights only where the cloth is close to the body
                         and let them spread along the clothed surface everywhere else:

        min_W  sum_i m_i c_i ||w_i - w~_i||^2  +  lambda * tr(W^T L W),   lambda = ell^2

    w~_i  : ECON's k-NN weights at vertex i (the "anchor" values)
    c_i   : anchor confidence max(exp(-(d_i / sigma)^2), eps), d_i = distance to the body surface
    m_i   : lumped vertex area (barycentric), so the energy does not depend on mesh resolution
    L     : cotangent Laplacian of the *clothed* mesh with negative cotangents clamped to 0
    ell   : smoothing length (metres), sigma: anchor radius (metres)

    Closed form: (M C + ell^2 L) W = M C W~  (one sparse factorisation, all bones at once).
    With non-negative cotangent weights, A = M C + ell^2 L is a non-singular M-matrix and A 1 = M C 1,
    so A^{-1} M C is non-negative with rows summing to 1: every vertex's weights are a convex
    combination of anchor weights. They are non-negative and sum to one without any clipping
    (a discrete maximum principle). sigma -> 0 or ell -> 0 recovers ECON's weights exactly.

Skinning, given per-bone rigid transforms T_j (J,4,4) that move the source pose to the target:
* ``lbs`` : linear blend skinning (what ECON uses): x' = (sum_j w_j T_j) x
* ``dqs`` : dual quaternion skinning (Kavan et al. 2007), which avoids the volume loss
            ("candy wrapper") of LBS at twisting joints.

``bone_transforms`` estimates T_j from the same body mesh in two poses (same topology), by a
weighted rigid Procrustes fit per bone. This needs no body-model parameters, so ground-truth
SMPL meshes (as in the CAPE test set) are enough.

NumPy / SciPy only; Python 3.8 compatible.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree


# ----------------------------------------------------------------------------- mesh operators
def cotan_laplacian(V: np.ndarray, F: np.ndarray, clamp_negative: bool = True) -> sp.csr_matrix:
    """Cotangent Laplacian (stiffness form, positive semi-definite, rows sum to 0)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    n = len(V)
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        u, v = V[i] - V[o], V[j] - V[o]
        cross = np.linalg.norm(np.cross(u, v), axis=1)
        cot = (u * v).sum(1) / np.maximum(cross, 1e-12)
        cot = np.clip(cot, 0.0 if clamp_negative else -1e3, 1e3)
        w = 0.5 * cot
        rows += [i, j]
        cols += [j, i]
        vals += [w, w]
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n))
    W.setdiag(0)
    W.eliminate_zeros()
    deg = np.asarray(W.sum(1)).ravel()
    return (sp.diags(deg) - W).tocsr()


def vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Lumped (barycentric) area per vertex; isolated vertices get the mean area."""
    V = np.asarray(V, np.float64)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    m = np.bincount(F.ravel(), weights=np.repeat(a / 3.0, 3), minlength=len(V))
    m[m <= 0] = m[m > 0].mean() if (m > 0).any() else 1.0
    return m


# ----------------------------------------------------------------------------- weight transfer
def knn_weights(V: np.ndarray, body_V: np.ndarray, body_W: np.ndarray, k: int = 3) -> np.ndarray:
    """ECON's transfer rule: k nearest body vertices, blended with exp(-d^2) (d in metres)."""
    d, idx = cKDTree(body_V).query(V, k=k)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    w = np.exp(-(d ** 2))
    w /= w.sum(1, keepdims=True)
    return (body_W[idx] * w[..., None]).sum(1)


def distance_to_body(V: np.ndarray, body_V: np.ndarray, body_F=None) -> np.ndarray:
    """Distance (metres) from each vertex to the body: to its surface if faces are given."""
    if body_F is not None:
        try:
            from .metrics import point_to_mesh
            import trimesh

            return point_to_mesh(np.asarray(V), trimesh.Trimesh(body_V, body_F, process=False))
        except Exception:
            pass
    return cKDTree(body_V).query(V)[0]


def diffused_weights(V, F, body_V, body_W, body_F=None, sigma=0.03, ell=0.05, eps=1e-4, k=3,
                     W_anchor=None, dist=None, return_info=False):
    """Surface-aware weights (see module docstring). sigma, ell in metres."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    W0 = knn_weights(V, body_V, body_W, k) if W_anchor is None else W_anchor
    if sigma <= 0 or ell <= 0:
        return (W0, {}) if return_info else W0
    d = distance_to_body(V, body_V, body_F) if dist is None else dist
    c = np.maximum(np.exp(-(d / sigma) ** 2), eps)
    m = vertex_areas(V, F)
    L = cotan_laplacian(V, F)
    # scale both terms by 1/mean(m) so the system is well conditioned in any unit
    s = 1.0 / m.mean()
    MC = sp.diags(m * c * s)
    A = (MC + (ell ** 2 * s) * L).tocsc()
    rhs = MC @ W0
    W = spla.splu(A).solve(np.ascontiguousarray(rhs))
    # exact in theory (maximum principle); remove round-off only
    W = np.clip(W, 0.0, None)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    if return_info:
        return W, {"dist": d, "conf": c, "anchor": W0}
    return W


# ----------------------------------------------------------------------------- prior-work baseline
def closest_on_mesh(P, V, F):
    """Closest point on a triangle mesh: (points, distances, face ids). CUDA PyTorch3D if available."""
    import trimesh

    P = np.asarray(P, np.float64)
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    tri = V[F]
    fid = None
    try:
        import torch

        if torch.cuda.is_available():
            from pytorch3d import _C

            dev = torch.device("cuda")
            p = torch.as_tensor(P, dtype=torch.float32, device=dev)
            t = torch.as_tensor(tri, dtype=torch.float32, device=dev)
            z = torch.zeros(1, dtype=torch.int64, device=dev)
            _, idx = _C.point_face_dist_forward(p, z, t, z, len(p), 1e-10)
            fid = idx.cpu().numpy()
    except Exception:
        fid = None
    if fid is None:
        _, _, fid = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), P)
    C = trimesh.triangles.closest_point(tri[fid], P)
    return C, np.linalg.norm(P - C, axis=1), fid


def _vertex_normals(V, F):
    import trimesh

    if signed_volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
    return np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals, np.float64)


def robust_inpaint_weights(V, F, body_V, body_F, body_W, dist_frac=0.05, max_angle=35.0,
                           flipped_pass=True, smooth_iters=5, return_info=False):
    """Abdrashitov, Raichstat, Monsen, Hill, "Robust Skin Weights Transfer via Weight Inpainting",
    SIGGRAPH Asia 2023 Technical Communications.

    1. Closest-point matching: a vertex copies the body weights at its closest body point
       (barycentric) only if the distance is below dist_frac x bounding-box diagonal of the
       clothed mesh and the normals differ by at most max_angle (optional second pass with the
       vertex normal flipped, for inner fabric layers).
    2. Inpainting: all other vertices minimise tr(W^T Q W), Q = -L + L M^-1 L (Dirichlet +
       Laplacian energy, libigl sign convention), with matched rows fixed:
       Q_UU W_U = -Q_UI W_I.
    3. Clamp negatives, renormalise rows, a few uniform Laplacian smoothing steps on the
       inpainted vertices (the paper's optional post-process; it gives no count, we use 5).
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    body_V = np.asarray(body_V, np.float64)
    body_F = np.asarray(body_F, np.int64)
    n = len(V)
    C, d, fid = closest_on_mesh(V, body_V, body_F)
    import trimesh

    bary = trimesh.triangles.points_to_barycentric(body_V[body_F[fid]], C)
    bary = np.clip(np.nan_to_num(bary, nan=1.0 / 3), 0, None)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-12)
    Wc = np.einsum("nk,nkj->nj", bary, body_W[body_F[fid]])
    bn = _vertex_normals(body_V, body_F)
    ns = np.einsum("nk,nkj->nj", bary, bn[body_F[fid]])
    ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-12)
    nt = _vertex_normals(V, F)
    D = dist_frac * float(np.linalg.norm(V.max(0) - V.min(0)))
    cos_t = np.cos(np.radians(max_angle))
    dots = (nt * ns).sum(1)
    match = (d <= D) & (dots >= cos_t)
    if flipped_pass:
        match |= (d <= D) & (-dots >= cos_t)
    W = Wc.copy()
    U = np.where(~match)[0]
    if len(U) and match.any():
        I = np.where(match)[0]
        K = cotan_laplacian(V, F, clamp_negative=False)        # = -L (libigl), PSD
        m = vertex_areas(V, F)
        s = 1.0 / m.mean()
        Mi = sp.diags(1.0 / (m * s))
        Ks = K * 1.0                                            # cotan weights are scale-free
        Q = (Ks + Ks @ Mi @ Ks).tocsr()
        QUU = Q[U][:, U].tocsc() + sp.identity(len(U), format="csc") * 1e-9
        QUI = Q[U][:, I]
        W[U] = spla.splu(QUU).solve(np.ascontiguousarray(-(QUI @ Wc[I])))
        W = np.clip(W, 0.0, None)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
        if smooth_iters:
            A = sp.csr_matrix((np.ones(len(F) * 6),
                               (np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]],
                                np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])),
                              shape=(n, n))
            A.data[:] = 1.0
            deg = np.asarray(A.sum(1)).ravel()
            Avg = sp.diags(1.0 / np.maximum(deg, 1)) @ A
            for _ in range(smooth_iters):
                W[U] = (Avg @ W)[U]
            W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    bad = W.sum(1) < 0.5
    W[bad] = knn_weights(V[bad], body_V, body_W) if bad.any() else W[bad]
    if return_info:
        return W, {"matched_frac": float(match.mean()), "D": D}
    return W


# ----------------------------------------------------------------------------- bone transforms
def _rigid_fit(src, dst, w):
    w = w / w.sum()
    mu_s, mu_d = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    H = ((src - mu_s) * w[:, None]).T @ (dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = mu_d - R @ mu_s
    return T


def bone_transforms(body_src, body_tgt, body_W, power: float = 4.0, min_weight: float = 1e-3):
    """Per-bone rigid transforms (J,4,4) moving the source body pose to the target pose.

    Weighted Procrustes per bone with weights w_ij^power, which concentrates each fit on the
    vertices that bone dominates (they move almost rigidly under SMPL's skinning).
    Bones with no influence get the identity.
    """
    body_src = np.asarray(body_src, np.float64)
    body_tgt = np.asarray(body_tgt, np.float64)
    J = body_W.shape[1]
    T = np.tile(np.eye(4), (J, 1, 1))
    for j in range(J):
        w = body_W[:, j] ** power
        if w.sum() < min_weight or (body_W[:, j] > 0.05).sum() < 3:
            continue
        T[j] = _rigid_fit(body_src, body_tgt, w)
    return T


# ----------------------------------------------------------------------------- skinning
def lbs(V: np.ndarray, W: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Linear blend skinning: x' = (sum_j w_j T_j) x."""
    J = T.shape[0]
    A = (W @ T[:, :3, :].reshape(J, 12)).reshape(-1, 3, 4)
    return np.einsum("nab,nb->na", A[:, :, :3], V) + A[:, :, 3]


def _mat_to_quat(R):
    """(J,3,3) -> (J,4) unit quaternions (w, x, y, z)."""
    q = np.empty((len(R), 4))
    tr = np.trace(R, axis1=1, axis2=2)
    for n in range(len(R)):
        r = R[n]
        if tr[n] > 0:
            s = np.sqrt(tr[n] + 1.0) * 2
            q[n] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[n] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[n] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[n] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def dqs(V: np.ndarray, W: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Dual quaternion skinning (Kavan et al. 2007) with per-vertex antipodality fix."""
    qr = _mat_to_quat(T[:, :3, :3])                                   # (J,4)
    t = np.concatenate([np.zeros((len(T), 1)), T[:, :3, 3]], 1)       # pure quaternion (0, t)
    qd = 0.5 * _qmul(t, qr)                                            # (J,4)
    pivot = W.argmax(1)                                                # dominant bone per vertex
    sign = np.sign(qr @ qr.T)                                          # (J,J)
    sign[sign == 0] = 1
    Ws = W * sign[pivot]                                               # (N,J)
    br, bd = Ws @ qr, Ws @ qd                                          # (N,4)
    nrm = np.linalg.norm(br, axis=1, keepdims=True)
    br, bd = br / nrm, bd / nrm
    w0, vec = br[:, :1], br[:, 1:]
    x = np.asarray(V, np.float64)
    # rotate x by br: x + 2 vec x (vec x x + w0 x)
    rx = x + 2.0 * np.cross(vec, np.cross(vec, x) + w0 * x)
    conj = br * np.array([1, -1, -1, -1])
    trans = 2.0 * _qmul(bd, conj)[:, 1:]
    return rx + trans


SKINNERS = {"lbs": lbs, "dqs": dqs}


# ----------------------------------------------------------------------------- diagnostics
def edge_stretch(F, V0, V1, thresholds=(1.5, 2.0)):
    """% of unique edges whose length grew by more than each factor (tearing / stretching)."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    l0 = np.linalg.norm(V0[e[:, 0]] - V0[e[:, 1]], axis=1)
    l1 = np.linalg.norm(V1[e[:, 0]] - V1[e[:, 1]], axis=1)
    r = l1 / np.maximum(l0, 1e-9)
    out = {f"stretch_gt{t:g}x_pct": float(100.0 * (r > t).mean()) for t in thresholds}
    out["edge_ratio_p99"] = float(np.percentile(r, 99))
    return out


def signed_volume(V, F) -> float:
    V = np.asarray(V, np.float64)
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)


def volume_change_pct(F, V0, V1) -> float:
    """|vol(after)/vol(before) - 1| in %, meaningful for closed meshes (ECON's Poisson output)."""
    v0 = signed_volume(V0, F)
    return float(100.0 * abs(signed_volume(V1, F) / v0 - 1.0)) if abs(v0) > 1e-12 else float("nan")
