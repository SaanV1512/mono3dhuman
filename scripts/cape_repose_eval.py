"""Track C on CAPE: reconstruct from one scan, re-pose to another scan of the same subject and
outfit, compare with that scan.

Pairs come from ECON's CAPE test split (pose.txt): 100 scans in 25 subject+outfit groups, 18 of
which hold 2-14 scans of the same person and clothing in different poses.

For a source scan A and a target scan B of the same group:
  1. source mesh  : ECON's reconstruction of A (view 000 of ECON's CAPE benchmark, mapped back to
                    the scan's metric frame) and, separately, the ground-truth scan A itself
                    ("gt_scan" rows isolate the skinning error from the reconstruction error)
  2. bones        : per-bone rigid transforms A -> B from the ground-truth SMPL meshes of A and B
                    (weighted Procrustes; same transforms for every method, so only the weights
                    and the skinning scheme differ)
  3. weights      : ECON's k-NN rule ("econ_knn"), robust transfer + inpainting
                    (Abdrashitov et al. 2023, "robust_inpaint") and ours (surface-aware
                    diffusion, one or more (sigma, ell) settings)
  4. skinning     : LBS (ECON) vs dual quaternions
  5. metrics vs scan B: Chamfer / P2S (cm), Chamfer near joints, optional normal error,
                    % edges stretched > 1.5x / 2x, volume change, % vertices inside the body B
Also logged: "no_repose" (source mesh left in pose A, the scale of the pose change) and the
body oracle (SMPL body A re-posed with its own weights vs body B, the floor of this protocol).

Runs inside the ECON env. Resumable: rows already in the CSV are skipped.
"""
import argparse
import collections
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

CAPE_GENDER = {
    "male": ["00032", "00096", "00122", "00127", "00145", "00215", "02474", "03284", "03375", "03394"],
    "female": ["00134", "00159", "03223", "03331", "03383"],
}
KEY = ["source", "target", "src_type", "method", "skinner"]
COLS = KEY + ["subject", "outfit", "chamfer_cm", "p2s_cm", "chamfer_joints_cm", "normal_l2",
              "stretch_gt1.5x_pct", "stretch_gt2x_pct", "edge_ratio_p99", "volume_change_pct",
              "penetration_pct", "body_oracle_mm", "recon_vs_source_chamfer_cm", "weights_s"]


def load_mesh(path):
    m = trimesh.load(path, process=False, maintain_order=True, skip_materials=True, force="mesh")
    V = np.asarray(m.vertices, np.float64)
    if np.ptp(V, axis=0).max() > 10:          # stored in cm
        V = V / 100.0
    return V, np.asarray(m.faces, np.int64)


def load_calib(path):
    c = np.loadtxt(path, dtype=float)
    return c[4:8, :4] @ c[:4, :4]


def recon_to_scan_frame(V_pred, calib):
    """Invert ECON's benchmark projection: p = C3 (100 x) + t, then y *= -1."""
    q = np.asarray(V_pred, np.float64) * np.array([1.0, -1.0, 1.0])
    X_cm = np.linalg.solve(calib[:3, :3], (q - calib[:3, 3]).T).T
    return X_cm / 100.0


def smpl_weights(model_dir, gender):
    import smplx

    m = smplx.create(model_dir, model_type="smpl", gender=gender)
    return m.lbs_weights.detach().cpu().numpy().astype(np.float64)


def up_forward(body_V, body_W):
    head = body_V[body_W[:, 15] > 0.8].mean(0)
    feet = body_V[(body_W[:, 7] > 0.8) | (body_W[:, 8] > 0.8)].mean(0)
    up = np.zeros(3)
    a = np.argmax(np.abs(head - feet))
    up[a] = np.sign((head - feet)[a])
    fwd = np.zeros(3)
    fwd[[i for i in range(3) if i != a][-1]] = 1.0
    return up, fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True)
    ap.add_argument("--results", default=None, help="ECON results dir (default <econ>/results)")
    ap.add_argument("--variant", default="SMPL-X", choices=["SMPL-X", "IF-Net+"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="0.03:0.05", help="sigma:ell pairs in metres, comma-separated")
    ap.add_argument("--skinners", default="lbs,dqs")
    ap.add_argument("--src-types", default="recon,gt_scan")
    ap.add_argument("--max-targets", type=int, default=3)
    ap.add_argument("--max-sources", type=int, default=0, help="0 = all sources with a reconstruction")
    ap.add_argument("--n-samples", type=int, default=10000)
    ap.add_argument("--nc-res", type=int, default=0, help="normal-error render size (0 = skip)")
    ap.add_argument("--save-meshes", type=int, default=3, help="export meshes for the first N pairs")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()

    econ = os.path.abspath(a.econ)
    res_dir = a.results or os.path.join(econ, "results")
    cape = os.path.join(econ, "data", "cape")
    model_dir = os.path.join(econ, "data", "smpl_related", "models")
    configs = re_.parse_configs(a.configs)
    skinners = [s for s in a.skinners.split(",") if s]
    src_types = [s for s in a.src_types.split(",") if s]
    os.makedirs(a.out, exist_ok=True)
    csv = os.path.join(a.out, f"cape_repose_{a.tag}_rows.csv")
    done = set()
    if os.path.exists(csv):
        old = pd.read_csv(csv, dtype={"source": str, "target": str})
        done = set(map(tuple, old[KEY].astype(str).values))

    names = [l.strip().split("/")[1] for l in open(os.path.join(econ, "pose.txt")) if l.strip()]
    groups = collections.OrderedDict()
    for n in names:
        sub, outfit = n.split("-")[:2]
        groups.setdefault((sub, outfit), []).append(n)

    def recon_path(n):
        return os.path.join(res_dir, "econ", a.variant, "cape", n, f"cape-{n}-000_final.obj")

    jobs = []
    for (sub, outfit), mem in groups.items():
        if len(mem) < 2:
            continue
        for s in mem:
            if "recon" in src_types and not os.path.exists(recon_path(s)):
                continue
            tg = [m for m in mem if m != s][: a.max_targets]
            jobs.append((sub, outfit, s, tg))
    if a.max_sources:
        jobs = jobs[: a.max_sources]
    n_pairs = sum(len(j[3]) for j in jobs)
    print(f"{len(jobs)} sources, {n_pairs} source->target pairs "
          f"(sources need ECON's benchmark output in {res_dir})")
    if not jobs:
        sys.exit("no pairs: run the CAPE benchmark first (it reconstructs the source scans)")

    W_by_gender, F_smpl = {}, None
    for ji, (sub, outfit, s, targets) in enumerate(jobs):
        gender = "female" if sub in CAPE_GENDER["female"] else "male"
        if gender not in W_by_gender:
            W_by_gender[gender] = smpl_weights(model_dir, gender)
        BW = W_by_gender[gender]
        bodyA, F_smpl = load_mesh(os.path.join(cape, "smpl", f"{s}.obj"))
        if len(bodyA) != BW.shape[0]:
            sys.exit(f"{s}: GT body has {len(bodyA)} vertices, expected SMPL's {BW.shape[0]}")
        scanA = load_mesh(os.path.join(cape, "scans", f"{s}.obj"))
        up, fwd = up_forward(bodyA, BW)

        sources = {}
        if "recon" in src_types:
            m = trimesh.load(recon_path(s), process=False, maintain_order=True, force="mesh")
            calib = load_calib(os.path.join(econ, "data", "cape_3views", s, "calib", "000.txt"))
            Vr = recon_to_scan_frame(m.vertices, calib)
            sources["recon"] = (Vr, np.asarray(m.faces, np.int64))
        if "gt_scan" in src_types:
            sources["gt_scan"] = scanA

        for src_type, (V, F) in sources.items():
            todo = [(t, meth, sk) for t in targets for meth in ["no_repose", "econ_knn", re_.ROBUST]
                    + [re_.method_name(*c) for c in configs] for sk in skinners]
            todo = [x for x in todo if (s, x[0], src_type, x[1], x[2]) not in done]
            if not todo:
                continue
            t0 = time.time()
            extra = {}
            if src_type == "recon":
                r = mt.chamfer_p2s(trimesh.Trimesh(V, F, process=False),
                                   trimesh.Trimesh(*scanA, process=False), n=a.n_samples)
                extra["recon_vs_source_chamfer_cm"] = r["chamfer_cm"]
                if r["chamfer_cm"] > 10:
                    print(f"  warning: {s} reconstruction is {r['chamfer_cm']:.1f} cm from its scan; "
                          "frame mapping looks wrong")
            Ws = re_.weight_variants(V, F, bodyA, BW, F_smpl, configs, only={x[1] for x in todo})
            t_w = time.time() - t0
            for t in targets:
                bodyB = load_mesh(os.path.join(cape, "smpl", f"{t}.obj"))[0]
                scanB = trimesh.Trimesh(*load_mesh(os.path.join(cape, "scans", f"{t}.obj")), process=False)
                T = st.bone_transforms(bodyA, bodyB, BW)
                oracle_mm = 1000 * np.linalg.norm(st.lbs(bodyA, BW, T) - bodyB, axis=1).mean()
                joints = re_.body_joint_proxies(bodyB, BW)
                gt_pts = mt.sample_surface(scanB, a.n_samples, 0)
                rows = []
                for meth in ["no_repose"] + list(Ws.keys()):
                    for sk in skinners:
                        if (s, t, src_type, meth, sk) in done:
                            continue
                        if meth == "no_repose":
                            V1 = V
                        else:
                            V1 = st.SKINNERS[sk](V, Ws[meth], T)
                        pred = trimesh.Trimesh(V1, F, process=False)
                        r = mt.chamfer_p2s(pred, scanB, n=a.n_samples, gt_pts=gt_pts)
                        row = {"source": s, "target": t, "subject": sub, "outfit": outfit,
                               "src_type": src_type, "method": meth, "skinner": sk,
                               "chamfer_cm": r["chamfer_cm"], "p2s_cm": r["p2s_cm"],
                               "chamfer_joints_cm": mt.near_joint_chamfer(r, joints),
                               "penetration_pct": re_.penetration_pct(V1, bodyB, F_smpl),
                               "volume_change_pct": st.volume_change_pct(F, V, V1),
                               "body_oracle_mm": oracle_mm, "weights_s": t_w, **extra}
                        row.update(st.edge_stretch(F, V, V1))
                        if a.nc_res:
                            row["normal_l2"] = mt.normal_consistency(pred, scanB, up, fwd, res=a.nc_res)
                        rows.append(row)
                        if ji < a.save_meshes and t == targets[0] and sk == "lbs" and meth != "no_repose":
                            d = os.path.join(a.out, "repose_meshes", f"{src_type}_{s}__to__{t}")
                            os.makedirs(d, exist_ok=True)
                            pred.export(os.path.join(d, f"{meth}_{sk}.obj"))
                            scanB.export(os.path.join(d, "target_scan.obj"))
                            trimesh.Trimesh(V, F, process=False).export(os.path.join(d, "source.obj"))
                if rows:
                    df = pd.DataFrame(rows).reindex(columns=COLS)
                    df.to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
                    for x in rows:
                        done.add((x["source"], x["target"], x["src_type"], x["method"], x["skinner"]))
            print(f"[{ji + 1}/{len(jobs)}] {s} ({src_type}): {len(targets)} targets, "
                  f"weights {t_w:.1f}s, total {time.time() - t0:.1f}s")

    summarize(csv, a.out, a.tag)


def summarize(csv, out, tag):
    df = pd.read_csv(csv, dtype={"source": str, "target": str})
    cols = [c for c in ["chamfer_cm", "p2s_cm", "chamfer_joints_cm", "normal_l2", "stretch_gt1.5x_pct",
                        "stretch_gt2x_pct", "edge_ratio_p99", "volume_change_pct", "penetration_pct"]
            if c in df]
    g = df.groupby(["src_type", "method", "skinner"])[cols].mean()
    g["n_pairs"] = df.groupby(["src_type", "method", "skinner"]).size()
    g.to_csv(os.path.join(out, f"cape_repose_{tag}_summary.csv"))
    # loose outfits (blazer) vs the rest
    df["clothing"] = np.where(df["outfit"].str.contains("blazer"), "loose (blazer)", "tight/regular")
    g2 = df.groupby(["clothing", "src_type", "method", "skinner"])[cols].mean()
    g2.to_csv(os.path.join(out, f"cape_repose_{tag}_by_clothing.csv"))
    print("\nCAPE re-posing (mean over pairs)\n" + g.round(3).to_string())
    print(f"\nbody oracle (protocol floor): {df['body_oracle_mm'].mean():.1f} mm mean vertex error")
    if "recon_vs_source_chamfer_cm" in df:
        print(f"reconstruction vs its own source scan: "
              f"{df['recon_vs_source_chamfer_cm'].dropna().mean():.2f} cm Chamfer")


if __name__ == "__main__":
    main()
