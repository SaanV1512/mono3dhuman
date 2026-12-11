"""Reconstruction metrics following the ICON/ECON definitions.

* P2S (cm)      : mean distance from points sampled on the ground-truth scan to the predicted surface
* Chamfer (cm)  : mean of P2S and the reverse (predicted samples -> scan surface)
* Normal (L2)   : ECON's "normal consistency": both meshes rendered as normal maps from 4 views
                  (0/90/180/270 deg), mapped to [0,1], error = mean over pixels of sum_c diff^2 * 4
                  (same formula as lib/dataset/Evaluator.py; our renderer is an orthographic ray
                  caster, so absolute values are comparable between our runs, not to the paper).

Inputs are trimesh.Trimesh objects in metres; distances are reported in cm.
Point-to-surface distances use PyTorch3D's CUDA kernel when available, else trimesh (CPU).
"""
from __future__ import annotations

import numpy as np
import trimesh


# ----------------------------------------------------------------------------- sampling
def sample_surface(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tri = mesh.triangles
    area = mesh.area_faces
    fid = rng.choice(len(tri), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    su = np.sqrt(u)
    w = np.stack([1 - su, su * (1 - v), su * v], 1)
    return (tri[fid] * w[:, :, None]).sum(1)


# ----------------------------------------------------------------------------- distances
def _p3d_point_face(points: np.ndarray, mesh: trimesh.Trimesh):
    import torch
    from pytorch3d import _C

    dev = torch.device("cuda")
    p = torch.as_tensor(points, dtype=torch.float32, device=dev)
    v = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=dev)
    f = torch.as_tensor(np.asarray(mesh.faces), dtype=torch.int64, device=dev)
    tris = v[f]
    zero = torch.zeros(1, dtype=torch.int64, device=dev)
    # min_triangle_area 5e-3 is ECON's value, defined in its normalised units; we work in metres
    # where triangles are tiny, so use a small value to keep every triangle a real triangle.
    d2, _ = _C.point_face_dist_forward(p, zero, tris, zero, len(p), 1e-10)
    return d2.clamp_min(0).sqrt().cpu().numpy()


def point_to_mesh(points: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    """Unsigned distance from each point to the mesh surface (same units as input)."""
    try:
        import torch

        if torch.cuda.is_available():
            return _p3d_point_face(points, mesh)
    except ImportError:
        pass
    _, d, _ = trimesh.proximity.closest_point(mesh, points)
    return d


def chamfer_p2s(pred: trimesh.Trimesh, gt: trimesh.Trimesh, n: int = 10000, seed: int = 0,
                pred_pts=None, gt_pts=None):
    """Returns dict(chamfer_cm, p2s_cm) plus the per-point distances for subset metrics."""
    gt_pts = sample_surface(gt, n, seed) if gt_pts is None else gt_pts
    pred_pts = sample_surface(pred, n, seed + 1) if pred_pts is None else pred_pts
    d_gt2pred = point_to_mesh(gt_pts, pred)      # P2S direction (scan -> prediction)
    d_pred2gt = point_to_mesh(pred_pts, gt)
    p2s = 100.0 * d_gt2pred.mean()
    chamfer = 0.5 * (p2s + 100.0 * d_pred2gt.mean())
    return {
        "chamfer_cm": float(chamfer),
        "p2s_cm": float(p2s),
        "_gt_pts": gt_pts, "_pred_pts": pred_pts,
        "_d_gt2pred": d_gt2pred, "_d_pred2gt": d_pred2gt,
    }


def near_joint_chamfer(res: dict, joints: np.ndarray, radius: float = 0.10) -> float:
    """Chamfer (cm) restricted to sample points within `radius` metres of any of `joints`."""
    from scipy.spatial import cKDTree

    tree = cKDTree(joints)
    m_gt = tree.query(res["_gt_pts"])[0] < radius
    m_pr = tree.query(res["_pred_pts"])[0] < radius
    if m_gt.sum() == 0 or m_pr.sum() == 0:
        return float("nan")
    return float(0.5 * 100.0 * (res["_d_gt2pred"][m_gt].mean() + res["_d_pred2gt"][m_pr].mean()))


# ----------------------------------------------------------------------------- normals
def _ray_intersector(mesh):
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector  # fast path

        return RayMeshIntersector(mesh), True
    except Exception:
        from trimesh.ray.ray_triangle import RayMeshIntersector

        return RayMeshIntersector(mesh), False


def view_frames(up: np.ndarray, forward_hint: np.ndarray, n_views: int = 4):
    """Camera rotations (rows = right, up, toward-camera) for views rotated about `up`."""
    up = up / np.linalg.norm(up)
    f = forward_hint - up * (forward_hint @ up)
    f /= np.linalg.norm(f)
    frames = []
    for k in range(n_views):
        a = 2 * np.pi * k / n_views
        fwd = np.cos(a) * f + np.sin(a) * np.cross(up, f)      # direction from object to camera
        right = np.cross(up, fwd)
        frames.append(np.stack([right, up, fwd]))
    return frames


def render_normals(mesh: trimesh.Trimesh, center, half, frame, res: int):
    """Orthographic normal image (res, res, 3) in camera coordinates; background = 0."""
    right, up, fwd = frame
    lin = (np.arange(res) + 0.5) / res * 2 - 1
    xs, ys = np.meshgrid(lin, -lin)                              # image row 0 = top
    origins = (center + half * (xs[..., None] * right + ys[..., None] * up) + 3 * half * fwd)
    origins = origins.reshape(-1, 3)
    dirs = np.tile(-fwd, (len(origins), 1))
    inter, _ = _ray_intersector(mesh)
    tri_idx, ray_idx, locs = inter.intersects_id(origins, dirs, multiple_hits=False,
                                                 return_locations=True)
    img = np.zeros((res * res, 3))
    if len(tri_idx):
        bary = trimesh.triangles.points_to_barycentric(mesh.triangles[tri_idx], locs)
        vn = mesh.vertex_normals[mesh.faces[tri_idx]]            # (H,3,3)
        n = (vn * bary[:, :, None]).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        img[ray_idx] = n @ np.stack([right, up, fwd]).T
    return img.reshape(res, res, 3)


def normal_consistency(pred: trimesh.Trimesh, gt: trimesh.Trimesh, up: np.ndarray,
                       forward_hint: np.ndarray, res: int = 512, save_png: str = None) -> float:
    """ECON-style normal error over 4 views. Framing uses the GT bounding box for both meshes."""
    lo, hi = gt.bounds
    center = (lo + hi) / 2
    half = 0.55 * float(np.max(hi - lo))
    errs, tiles = [], []
    for fr in view_frames(np.asarray(up, float), np.asarray(forward_hint, float)):
        a = render_normals(pred, center, half, fr, res)
        b = render_normals(gt, center, half, fr, res)
        a01, b01 = (a + 1) * 0.5, (b + 1) * 0.5                 # background 0 -> 0.5 in both
        errs.append(((a01 - b01) ** 2).sum(-1).mean() * 4.0)
        tiles.append(np.concatenate([a01, b01], 0))
    if save_png:
        from PIL import Image

        Image.fromarray((np.concatenate(tiles, 1) * 255).astype(np.uint8)).save(save_png)
    return float(np.mean(errs))


def all_metrics(pred, gt, up, forward_hint, joints=None, n=10000, nc_res=512, seed=0,
                save_png=None):
    r = chamfer_p2s(pred, gt, n=n, seed=seed)
    out = {"chamfer_cm": r["chamfer_cm"], "p2s_cm": r["p2s_cm"]}
    if joints is not None:
        out["chamfer_joints_cm"] = near_joint_chamfer(r, joints)
    out["normal_l2"] = normal_consistency(pred, gt, up, forward_hint, res=nc_res, save_png=save_png)
    return out
