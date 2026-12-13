"""Collect every Stage 1 result into results/SUMMARY.md (tables for the report).

Reads whatever exists in the results folder:
  runs.jsonl                      wall time + peak VRAM of every GPU run (gpu_monitor.py)
  cape_ECON_*_summary.csv         CAPE benchmark (cape_benchmark.py)
  fourddress_metrics.csv          4D-DRESS reconstruction + re-posing (fourddress_eval.py)
  cape_repose_*_summary.csv       Track C re-posing on CAPE (cape_repose_eval.py)
  wild_repose_*_summary.csv       Track C re-posing on in-the-wild photos (wild_repose_eval.py)
  env_lock/                       exact package versions (setup_env.sh)
"""
import argparse
import glob
import json
import os

import pandas as pd


def md(df, floatfmt=".4f"):
    try:
        return df.to_markdown(floatfmt=floatfmt)
    except ImportError:  # tabulate missing
        return "```\n" + df.to_string() + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--env-lock", default=None)
    a = ap.parse_args()
    R = a.results
    out = ["# Results: ECON baseline (Stage 1) and Track C re-posing (Stage 2)", ""]

    runs_p = os.path.join(R, "runs.jsonl")
    if os.path.exists(runs_p):
        runs = pd.DataFrame([json.loads(l) for l in open(runs_p) if l.strip()])
        ok = runs[runs.exit_code == 0]
        out += ["## Compute", "",
                f"- GPU(s): {', '.join(sorted(runs.gpu.unique()))}",
                f"- Total GPU time (successful runs): **{ok.wall_s.sum() / 3600:.2f} GPU-hours** "
                f"({len(ok)} runs; {len(runs) - len(ok)} failed runs excluded)",
                f"- Peak VRAM over all runs: **{runs.peak_vram_mib.max() / 1024:.2f} GB** "
                "(nvidia-smi, whole GPU incl. CUDA context)", ""]
        t = runs[["name", "exit_code", "wall_s", "peak_vram_mib", "gpu"]].copy()
        t["wall_min"] = (t.pop("wall_s") / 60).round(1)
        out += [md(t.set_index("name"), ".1f"), ""]

    for tag in ["ECON_EX", "ECON_IF"]:
        p = os.path.join(R, f"cape_{tag}_summary.csv")
        if os.path.exists(p):
            out += [f"## CAPE (OOD poses), {tag}, ICON/ECON protocol", "",
                    md(pd.read_csv(p, index_col=0)), "",
                    "Chamfer and P2S in cm; normal = ECON's normal consistency (L2). "
                    "Computed with ECON's own `apps.benchmark`.", ""]

    p = os.path.join(R, "fourddress_metrics.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        cols = [c for c in ["chamfer_cm", "p2s_cm", "normal_l2", "chamfer_joints_cm",
                            "stretch>1.5x_pct", "stretch>2.0x_pct"] if c in df]
        g = df.groupby(["task", "input"])
        t = g[cols].mean()
        t["n"] = g.size()
        out += ["## 4D-DRESS", "",
                f"{df.tag.nunique()} source images, "
                f"{df[df.task == 'repose'].target_frame.nunique()} distinct target frames.", "",
                md(t), "",
                "- `recon`: ECON output vs the source-frame scan, after a similarity alignment "
                "estimated from ECON's SMPL-X to the GT SMPL-X (no ICP to the scan).",
                "- `repose`: nearest-point SMPL-X skinning transfer (ECON avatarizer rule), "
                "re-posed with GT SMPL-X poses to each target frame, vs that frame's scan.",
                "- `GT scan` rows re-pose the ground-truth source scan: the error left there is "
                "caused by skinning alone, which is what Track C targets.",
                "- Normal error uses our own renderer (same formula as ECON), so compare it "
                "between our runs, not with the CAPE table.", ""]
        if "outfit" in df:
            per = df[df.task == "repose"].groupby(["input", "outfit"])[cols].mean()
            out += ["### Re-posing by outfit", "", md(per), ""]
        worst = df[(df.task == "repose") & (df.input == "GT scan")]
        if len(worst):
            w = worst.sort_values("chamfer_cm", ascending=False).head(5)
            out += ["### Worst skinning cases (GT scan re-posed)", "",
                    md(w.set_index(["tag", "target_frame"])[cols]), "",
                    "Inspect these in `normal_maps/` and `meshes/` for the failure-case figure.", ""]

    names = {"econ_knn": "ECON k-NN weights", "no_repose": "no re-posing (pose A as is)",
             "robust_inpaint": "robust inpainting (Abdrashitov et al. 2023)"}
    for tag, title in [("gt_all", "GT source scans, all CAPE pairs"),
                       ("recon", "ECON reconstructions as source"),
                       ("ablation", "ablation over sigma / ell (GT scans, LBS)")]:
        p = os.path.join(R, f"cape_repose_{tag}_summary.csv")
        if os.path.exists(p):
            t = pd.read_csv(p, index_col=[0, 1, 2]).rename(index=names, level=1)
            out += [f"## Track C on CAPE: {title}", "", md(t, ".3f"), ""]
            pc = os.path.join(R, f"cape_repose_{tag}_by_clothing.csv")
            if os.path.exists(pc) and tag != "ablation":
                tc = pd.read_csv(pc, index_col=[0, 1, 2, 3]).rename(index=names, level=2)
                out += ["### By clothing", "", md(tc, ".3f"), ""]
    p = os.path.join(R, "wild_repose_main_summary.csv")
    if os.path.exists(p):
        out += ["## Track C on in-the-wild photos (no ground truth)", "",
                md(pd.read_csv(p, index_col=[0, 1]).rename(index=names, level=0), ".3f"), ""]
        pp = os.path.join(R, "wild_repose_main_by_pose.csv")
        if os.path.exists(pp):
            out += ["### By target pose", "",
                    md(pd.read_csv(pp, index_col=[0, 1, 2]).rename(index=names, level=1), ".3f"), ""]
    if any(os.path.exists(os.path.join(R, f)) for f in ["cape_repose_gt_all_summary.csv",
                                                         "wild_repose_main_summary.csv"]):
        out += ["Track C metrics: Chamfer / P2S in cm vs the target scan; `stretch_gt*` = % of "
                "mesh edges stretched more than 1.5x / 2x (tearing); `volume_change_pct` = "
                "|volume ratio - 1| for closed meshes; `penetration_pct` = % of vertices more than "
                "5 mm inside the posed body. Bone transforms are the same for every method, so "
                "differences come from the weights (rows) and the skinning scheme (LBS / DQS).", ""]

    lock = a.env_lock or os.path.join(R, "env_lock")
    if os.path.isdir(lock):
        out += ["## Environment", ""]
        for f in sorted(glob.glob(os.path.join(lock, "*"))):
            out.append(f"- `{os.path.basename(f)}`")
        c = os.path.join(lock, "econ_commit.txt")
        if os.path.exists(c):
            out += ["", open(c).read().strip()]
        out.append("")

    out += ["## Deviations from the official protocols", "",
            "- Sapiens normal refinement (added to ECON after the paper) is off unless stated.",
            "- 4D-DRESS has no official single-image protocol; the alignment and frame choice "
            "above are ours (configs/fourddress_pairs.yaml).", ""]
    with open(os.path.join(R, "SUMMARY.md"), "w") as f:
        f.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
