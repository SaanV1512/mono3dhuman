"""Track C on in-the-wild photos (no 3D ground truth): re-pose ECON reconstructions to stress
poses and measure tearing, volume change and cloth-body penetration.

Input: the output folder of `python -m apps.infer` (ECON), which holds for each image
  obj/<name>_0_full.obj   the clothed reconstruction
  obj/<name>_smpl_00.npy  the fitted SMPL-X parameters
ECON ships 17 loose-clothing photos (coats, long skirts, dresses) in examples/cloth.

Everything happens in SMPL-X model space. ECON's own avatarizer maps its mesh there with
  V_model = (V_econ * [1, -1, -1]) / scale - transl
and we check that mapping (median cloth-to-body distance) and fall back to other axis flips.

For every image and target pose: the body is posed with SMPL-X (same shape, new body_pose),
per-bone transforms come from the source and target bodies, and the clothed mesh is skinned with
ECON's k-NN weights, robust transfer + inpainting (Abdrashitov et al. 2023) or ours, by LBS or
dual quaternions. Metrics need no ground truth:
  % edges stretched > 1.5x / 2x, 99th-percentile edge stretch, |volume change| %,
  % vertices > 5 mm inside the posed body (the problem statement's penetration rate, target < 1%).
A front-view normal render grid per image goes to <out>/wild_renders/.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from m3h import metrics as mt  # noqa: E402
from m3h import repose_eval as re_  # noqa: E402
from m3h import skin_transfer as st  # noqa: E402

A_POSE = {16: ("z", -45), 17: ("z", 45)}
POSES = {  # SMPL-X body joint index -> (axis, degrees); canonical frame: x left, y up, z forward
    "a_pose": dict(A_POSE),
    "legs_apart": {**A_POSE, 1: ("z", 35), 2: ("z", -35)},
    "stride": {**A_POSE, 1: ("x", -35), 2: ("x", 25), 4: ("x", 40)},
    "sit": {**A_POSE, 1: ("x", -80), 2: ("x", -80), 4: ("x", 80), 5: ("x", 80)},
    "arms_up": {16: ("z", 70), 17: ("z", -70)},
    "forearm_twist": {**A_POSE, 18: ("x", 90), 19: ("x", -90)},
}
RENDER_POSES = ["source", "legs_apart", "sit", "arms_up", "forearm_twist"]
LABELS = {"econ_knn": "ECON k-NN", "robust_inpaint": "Robust inpaint [23]"}
COLS = ["image", "pose", "method", "skinner", "stretch_gt1.5x_pct", "stretch_gt2x_pct",
        "edge_ratio_p99", "volume_change_pct", "penetration_pct", "body_oracle_mm", "frame_fit_cm"]


def body_pose_vec(spec):
    bp = np.zeros((21, 3))
    for j, (ax, deg) in spec.items():
        bp[j - 1, "xyz".index(ax)] = np.radians(deg)
    return bp.reshape(1, -1)


class BodyModel:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.cache = {}

    def __call__(self, p, body_pose=None):
        import smplx
        import torch

        key = (p["betas"].shape[1], p["expression"].shape[1])
        if key not in self.cache:
            self.cache[key] = smplx.create(self.model_dir, model_type="smplx", gender="neutral",
                                           use_pca=False, use_face_contour=False, num_betas=key[0],
                                           num_expression_coeffs=key[1], ext="npz")
        m = self.cache[key]
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32))  # noqa: E731
        out = m(betas=t(p["betas"]), expression=t(p["expression"]),
                global_orient=t(p["global_orient"]),
                body_pose=t(p["body_pose"] if body_pose is None else body_pose),
                jaw_pose=t(p["jaw_pose"]), left_hand_pose=t(p["left_hand_pose"]),
                right_hand_pose=t(p["right_hand_pose"]), return_verts=True)
        return (out.vertices.detach().numpy()[0].astype(np.float64), m.faces.astype(np.int64),
                m.lbs_weights.detach().numpy().astype(np.float64))


def load_params(path):
    p = np.load(path, allow_pickle=True).item()
    out = {}
    for k, v in p.items():
        v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        out[k] = v.reshape(1, -1) if k not in ("scale", "transl") else v.reshape(-1)
    return out


def to_model_space(V, p, body_V):
    """ECON mesh -> SMPL-X model space; returns (V_model, median cloth-to-body distance in m)."""
    best = None
    for flip in ([1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]):
        Vm = (V * np.array(flip)) / p["scale"] - p["transl"]
        med = float(np.median(st.cKDTree(body_V).query(Vm)[0]))
        if best is None or med < best[1]:
            best = (Vm, med, flip)
    return best


def render_grid(meshes, frame, path, res, labels_row, labels_col):
    """meshes[r][c] = trimesh; one shared framing per row; writes a PNG with labels."""
    import cv2

    rows = []
    for r, row in enumerate(meshes):
        allv = np.vstack([m.vertices for m in row])
        lo, hi = allv.min(0), allv.max(0)
        center, half = (lo + hi) / 2, 0.55 * float(np.max(hi - lo))
        tiles = []
        for m in row:
            img = mt.render_normals(m, center, half, frame, res)
            img = ((img + 1) * 0.5 * 255).clip(0, 255).astype(np.uint8)
            img[(img == 127).all(-1)] = 255
            tiles.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        line = np.hstack(tiles)
        lab = np.full((28, line.shape[1], 3), 255, np.uint8)
        cv2.putText(lab, labels_row[r], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        rows += [lab, line]
    head = np.full((30, rows[1].shape[1], 3), 255, np.uint8)
    for c, txt in enumerate(labels_col):
        cv2.putText(head, txt, (c * res + 6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(path, np.vstack([head] + rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True)
    ap.add_argument("--infer-out", required=True, help="ECON -out_dir (contains econ/obj/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="0.03:0.05")
    ap.add_argument("--skinners", default="lbs,dqs")
    ap.add_argument("--poses", default=",".join(POSES))
    ap.add_argument("--render-res", type=int, default=320, help="0 = no renders")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()

    model = BodyModel(os.path.join(a.econ, "data", "smpl_related", "models"))
    configs = re_.parse_configs(a.configs)
    skinners = [s for s in a.skinners.split(",") if s]
    poses = [p for p in a.poses.split(",") if p]
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "wild_renders"), exist_ok=True)
    csv = os.path.join(a.out, f"wild_repose_{a.tag}_rows.csv")
    done = set()
    if os.path.exists(csv):
        old = pd.read_csv(csv)
        done = set(zip(old["image"].astype(str), old["pose"], old["method"], old["skinner"]))

    objs = sorted(glob.glob(os.path.join(a.infer_out, "econ", "obj", "*_0_full.obj")))
    print(f"{len(objs)} reconstructions in {a.infer_out}")
    for oi, path in enumerate(objs):
        name = os.path.basename(path)[: -len("_0_full.obj")]
        ppath = path.replace("_0_full.obj", "_smpl_00.npy")
        want = [(name, pose, m, sk) for pose in ["source"] + poses
                for m in ["econ_knn", re_.ROBUST] + [re_.method_name(*c) for c in configs]
                for sk in skinners]
        render_path = os.path.join(a.out, "wild_renders", f"{name}.png")
        if not os.path.exists(ppath) or (all(w in done for w in want)
                                         and (not a.render_res or os.path.exists(render_path))):
            continue
        t0 = time.time()
        p = load_params(ppath)
        bodyA, BF, BW = model(p)
        m = trimesh.load(path, process=False, maintain_order=True, force="mesh")
        V, fit, flip = to_model_space(np.asarray(m.vertices, np.float64), p, bodyA)
        F = np.asarray(m.faces, np.int64)
        if fit > 0.05:
            print(f"  warning: {name}: cloth is {100 * fit:.1f} cm from the body (median); frame?")
        Ws = re_.weight_variants(V, F, bodyA, BW, BF, configs)
        render_methods = ["econ_knn", re_.ROBUST] + [re_.method_name(*c) for c in configs]
        rv = p["global_orient"].reshape(3)
        ang = np.linalg.norm(rv)
        Rg = trimesh.transformations.rotation_matrix(ang, rv / ang)[:3, :3] if ang > 1e-8 else np.eye(3)
        up, fwd = Rg @ [0, 1, 0], Rg @ [0, 0, 1]
        frame = np.stack([np.cross(up, fwd), up, fwd])
        rows, grid, grid_labels = [], [], []
        for pose in ["source"] + poses:
            bodyB = bodyA if pose == "source" else model(p, body_pose_vec(POSES[pose]))[0]
            T = st.bone_transforms(bodyA, bodyB, BW)
            oracle = 1000 * np.linalg.norm(st.lbs(bodyA, BW, T) - bodyB, axis=1).mean()
            grid_row, cols = [], []
            for meth, W in Ws.items():
                for sk in skinners:
                    V1 = st.SKINNERS[sk](V, W, T)
                    show = pose in RENDER_POSES and sk == "lbs" and meth in render_methods
                    if (name, pose, meth, sk) in done and not show:
                        continue
                    if show:
                        grid_row.append(trimesh.Trimesh(V1, F, process=False))
                        cols.append(LABELS.get(meth, "ours " + meth.split("_", 1)[1]))
                    if (name, pose, meth, sk) in done:
                        continue
                    row = {"image": name, "pose": pose, "method": meth, "skinner": sk,
                           "volume_change_pct": st.volume_change_pct(F, V, V1),
                           "penetration_pct": re_.penetration_pct(V1, bodyB, BF),
                           "body_oracle_mm": oracle, "frame_fit_cm": 100 * fit}
                    row.update(st.edge_stretch(F, V, V1))
                    rows.append(row)
            if grid_row:
                grid.append(grid_row)
                grid_labels.append(pose)
        if rows:
            pd.DataFrame(rows).reindex(columns=COLS).to_csv(csv, mode="a",
                                                            header=not os.path.exists(csv), index=False)
        if a.render_res:
            render_grid(grid, frame, os.path.join(a.out, "wild_renders", f"{name}.png"),
                        a.render_res, grid_labels, cols)
        print(f"[{oi + 1}/{len(objs)}] {name}: frame flip {flip}, cloth-body median "
              f"{100 * fit:.1f} cm, {time.time() - t0:.0f}s")

    df = pd.read_csv(csv)
    df = df[df["pose"] != "source"]
    cols = ["stretch_gt1.5x_pct", "stretch_gt2x_pct", "edge_ratio_p99", "volume_change_pct",
            "penetration_pct"]
    g = df.groupby(["method", "skinner"])[cols].mean()
    g.to_csv(os.path.join(a.out, f"wild_repose_{a.tag}_summary.csv"))
    gp = df.groupby(["pose", "method", "skinner"])[cols].mean()
    gp.to_csv(os.path.join(a.out, f"wild_repose_{a.tag}_by_pose.csv"))
    print("\nIn-the-wild re-posing (mean over images and poses)\n" + g.round(3).to_string())


if __name__ == "__main__":
    main()
