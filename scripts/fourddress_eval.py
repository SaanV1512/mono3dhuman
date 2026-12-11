"""Stage 1 numbers on 4D-DRESS: ECON reconstruction error + Track C re-posing baseline.

For each source image (see fourddress_prepare.py):
  1. Align ECON's output to the scan frame with a similarity transform estimated between ECON's
     fitted SMPL-X and the ground-truth SMPL-X of the source frame (same 10,475-vertex topology).
  2. Reconstruction metrics vs the source scan: Chamfer, P2S (cm), normal error.
  3. Re-posing baseline = ECON's avatarizer rule: every vertex takes the skinning weights and
     pose-correctives of its 3 nearest SMPL-X vertices (weights exp(-d^2)); then linear blend
     skinning from the source SMPL-X pose to each target frame's ground-truth SMPL-X pose.
     Metrics vs each target scan, plus Chamfer near the limb joints and edge stretching.
  The same re-posing is also applied to the ground-truth source scan ("GT scan" rows). That
  isolates the skinning error from the reconstruction error, which is what Track C improves.

Ground-truth bodies are used for both poses ("oracle pose"), so re-posing errors measure the
skinning transfer, not pose estimation.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from m3h.geometry import (apply_sim, blend, edge_stretch, icp_similarity, nn_skinning,  # noqa: E402
                          repose_points, umeyama)
from m3h.metrics import all_metrics  # noqa: E402
from m3h.smplx_io import LIMB_JOINTS, SmplxFit, load_pickle  # noqa: E402


def load_scan(seq_dir, frame):
    d = load_pickle(os.path.join(seq_dir, "Meshes_pkl", f"mesh-f{frame}.pkl"))
    return trimesh.Trimesh(np.asarray(d["vertices"], float), np.asarray(d["faces"], int), process=False)


def load_fit(seq_dir, frame, model_root, gender):
    base = os.path.join(seq_dir, "SMPLX", f"mesh-f{frame}_smplx")
    return SmplxFit.from_files(base + ".pkl", base + ".ply", model_root, gender_hint=gender)


def facing(fit):
    """Unit vector the body faces (SMPL-X: left-hip minus right-hip, crossed with up)."""
    left = fit.joints[1] - fit.joints[2]
    f = np.cross(left, fit.up)
    return f / np.linalg.norm(f)


def repose_mesh(mesh, fit_src, fit_tgt):
    idx, w = nn_skinning(np.asarray(mesh.vertices), fit_src.verts)
    W = blend(fit_src.lbs_weights, idx, w)
    y = repose_points(mesh.vertices, W, fit_src.A, fit_tgt.A,
                      blend(fit_src.pose_offsets, idx, w), blend(fit_tgt.pose_offsets, idx, w),
                      fit_src.transl, fit_tgt.transl, fit_src.G, fit_tgt.G)
    return trimesh.Trimesh(y, mesh.faces, process=False)


def body_selftest_mm(fit_src, fit_tgt):
    """Re-posing the source SMPL-X with its own weights should land on the target SMPL-X.
    Any residual is the per-frame shape (betas) difference of the 4D-DRESS fits."""
    n = len(fit_src.verts)
    y = repose_points(fit_src.verts, fit_src.lbs_weights, fit_src.A, fit_tgt.A,
                      fit_src.pose_offsets, fit_tgt.pose_offsets, fit_src.transl, fit_tgt.transl,
                      fit_src.G, fit_tgt.G)
    assert y.shape == (n, 3)
    return float(1000 * np.linalg.norm(y - fit_tgt.verts, axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--econ-out", required=True, help="the -out_dir given to ECON's apps.infer")
    ap.add_argument("--smplx-models", required=True,
                    help="folder containing smplx/SMPLX_*.npz (ECON: data/smpl_related/models)")
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--nc-res", type=int, default=512)
    ap.add_argument("--save-meshes", action="store_true")
    ap.add_argument("--skip-gt-scan", action="store_true", help="skip the GT-scan re-posing rows")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    vis_dir = os.path.join(a.out, "normal_maps")
    os.makedirs(vis_dir, exist_ok=True)
    csv_path = os.path.join(a.out, "fourddress_metrics.csv")
    rows = []
    if os.path.exists(csv_path):  # resume: keep finished rows, frame ids stay strings
        old = pd.read_csv(csv_path, dtype={"target_frame": str, "source_frame": str})
        old["target_frame"] = old["target_frame"].fillna("")
        rows = old.to_dict("records")
    done = {(r["tag"], str(r["target_frame"]), r["task"], r["input"]) for r in rows}
    manifest = json.load(open(a.manifest))

    def save():
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    for it in manifest:
        tag, seq, src = it["tag"], it["seq_dir"], it["source_frame"]
        obj_dir = os.path.join(a.econ_out, "econ", "obj")
        full_p = os.path.join(obj_dir, f"{tag}_0_full.obj")
        smpl_p = os.path.join(obj_dir, f"{tag}_smpl_00.obj")
        if not (os.path.exists(full_p) and os.path.exists(smpl_p)):
            print(f"[skip] {tag}: ECON output missing ({full_p})")
            continue
        t0 = time.time()
        scan_src = load_scan(seq, src)
        fit_src = load_fit(seq, src, a.smplx_models, it["gender"])
        height = float(np.ptp(fit_src.verts @ fit_src.up))
        if not 1.0 < height < 2.3:
            print(f"[warn] {tag}: body height {height:.2f} - are the units metres?")

        econ_full = trimesh.load(full_p, process=False, force="mesh")
        econ_smpl = trimesh.load(smpl_p, process=False, force="mesh")
        if len(econ_smpl.vertices) == len(fit_src.verts):
            s, R, t = umeyama(econ_smpl.vertices, fit_src.verts)
            align = "smplx-correspondence"
        else:
            s, R, t = icp_similarity(np.asarray(econ_smpl.vertices), fit_src.verts)
            align = "icp"
        body_err = float(100 * np.linalg.norm(apply_sim(econ_smpl.vertices, s, R, t) - fit_src.verts,
                                              axis=1).mean()) if align != "icp" else float("nan")
        pred_src = trimesh.Trimesh(apply_sim(econ_full.vertices, s, R, t), econ_full.faces, process=False)

        common = {"tag": tag, "subject": it["subject"], "outfit": it["outfit"], "take": it["take"],
                  "camera": it["camera"], "source_frame": src, "alignment": align,
                  "econ_body_vs_gt_cm": body_err, "smplx_fit_err_mm": 1000 * fit_src.fit_error_m,
                  "smplx_gender": fit_src.config["gender"]}
        mesh_dir = os.path.join(a.out, "meshes", tag)
        if a.save_meshes:
            os.makedirs(mesh_dir, exist_ok=True)
            pred_src.export(os.path.join(mesh_dir, "econ_aligned_source.obj"))

        key = (tag, "", "recon", "ECON")
        if key not in done:
            m = all_metrics(pred_src, scan_src, fit_src.up, facing(fit_src),
                            joints=fit_src.joints[LIMB_JOINTS], n=a.samples, nc_res=a.nc_res,
                            save_png=os.path.join(vis_dir, f"{tag}_recon.png"))
            rows.append({**common, "target_frame": "", "task": "recon", "input": "ECON", **m})
            done.add(key)
            save()
            print(f"{tag} recon: " + ", ".join(f"{k}={v:.3f}" for k, v in m.items()))

        for j, tgt in enumerate(it["target_frames"]):
            fit_tgt = load_fit(seq, tgt, a.smplx_models, fit_src.config["gender"])
            scan_tgt = load_scan(seq, tgt)
            selftest = body_selftest_mm(fit_src, fit_tgt)
            inputs = [("ECON", pred_src)] + ([] if a.skip_gt_scan else [("GT scan", scan_src)])
            for name, mesh in inputs:
                key = (tag, str(tgt), "repose", name)
                if key in done:
                    continue
                reposed = repose_mesh(mesh, fit_src, fit_tgt)
                png = os.path.join(vis_dir, f"{tag}_to_f{tgt}_{name.replace(' ', '')}.png") if j == 0 else None
                m = all_metrics(reposed, scan_tgt, fit_tgt.up, facing(fit_tgt),
                                joints=fit_tgt.joints[LIMB_JOINTS], n=a.samples, nc_res=a.nc_res,
                                save_png=png)
                m.update(edge_stretch(np.asarray(mesh.faces), np.asarray(mesh.vertices),
                                      np.asarray(reposed.vertices)))
                rows.append({**common, "target_frame": tgt, "task": "repose", "input": name,
                             "body_selftest_mm": selftest, **m})
                done.add(key)
                save()
                if a.save_meshes and name == "ECON":
                    reposed.export(os.path.join(mesh_dir, f"econ_reposed_f{tgt}.obj"))
                print(f"{tag} -> f{tgt} [{name}]: " + ", ".join(f"{k}={v:.3f}" for k, v in m.items()))
        print(f"{tag} done in {time.time() - t0:.0f}s")

    df = pd.DataFrame(rows)
    if len(df):
        num = [c for c in ["chamfer_cm", "p2s_cm", "normal_l2", "chamfer_joints_cm",
                           "stretch>1.5x_pct", "stretch>2.0x_pct"] if c in df]
        summary = df.groupby(["task", "input"])[num].mean().round(4)
        summary["n"] = df.groupby(["task", "input"]).size()
        summary.to_csv(os.path.join(a.out, "fourddress_summary.csv"))
        print("\n", summary.to_string())


if __name__ == "__main__":
    main()
