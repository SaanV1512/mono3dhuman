"""Run ECON's official CAPE benchmark (ICON/ECON protocol) and tabulate the results.

Wraps `python -m apps.benchmark` (ECON's own evaluation code, unmodified): CAPE "OOD pose"
split (pose.txt, 100 scans x 3 views = 300 images), GT SMPL body, Chamfer / P2S in cm and
ECON's normal consistency. Results are resumable: finished subjects are skipped.

--subset N runs only the first N scans of pose.txt (x3 views) for a quick check. Report the
full split for the real numbers.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {  # docs/testing.md of ECON, CAPE (OOD poses)
    "SMPL-X": {"chamfer_cm": 0.926, "p2s_cm": 0.917, "normal_l2": 0.0367},
    "IF-Net+": {"chamfer_cm": 0.996, "p2s_cm": 0.967, "normal_l2": 0.0413},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True, help="ECON checkout (with data/ downloaded)")
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--subset", type=int, default=0, help="first N scans only (0 = all 100)")
    ap.add_argument("--ifnet", action="store_true", help="ECON_IF variant (IF-Net+ completion)")
    ap.add_argument("--include", default="",
                    help="also run scans whose name contains any of these comma-separated strings "
                         "(e.g. 'blazer' for CAPE's loosest outfit)")
    ap.add_argument("--persist", default=None,
                    help="keep ECON's benchmark outputs here (e.g. on Google Drive) so runs resume")
    a = ap.parse_args()

    econ = os.path.abspath(a.econ)
    cape = os.path.join(econ, "data", "cape")
    for need in ["all.txt", "scans"]:
        if not os.path.exists(os.path.join(cape, need)):
            sys.exit(f"{cape}/{need} missing: run scripts/fetch_gated.sh with FETCH_CAPE=1 first")

    # split file: ECON reads data/cape/pose.txt; keep the full list from the ECON repo
    full = [l.strip() for l in open(os.path.join(econ, "pose.txt")) if l.strip()]
    subjects = full[: a.subset] if a.subset else full
    extra = [x for x in a.include.split(",") if x]
    subjects += [s for s in full if s not in subjects and any(x in s for x in extra)]
    with open(os.path.join(cape, "pose.txt"), "w") as f:
        f.write("\n".join(subjects) + "\n")
    print(f"CAPE split: {len(subjects)} scans x 3 views")

    if a.persist:
        os.makedirs(a.persist, exist_ok=True)
        res = os.path.join(econ, "results")
        if os.path.isdir(res) and not os.path.islink(res):
            for item in os.listdir(res):
                shutil.move(os.path.join(res, item), a.persist)
            os.rmdir(res)
        if not os.path.exists(res):
            os.symlink(os.path.abspath(a.persist), res)

    variant = "IF-Net+" if a.ifnet else "SMPL-X"
    cmd = [sys.executable, os.path.join(HERE, "gpu_monitor.py"),
           "--name", f"cape_benchmark_{'IF' if a.ifnet else 'EX'}_n{len(subjects)}",
           "--log", os.path.join(a.out, "runs.jsonl"), "--cwd", econ, "--",
           sys.executable, "-m", "apps.benchmark", "-cfg", "./configs/econ_stage1.yaml"]
    if a.ifnet:
        cmd.append("-ifnet")
    code = subprocess.call(cmd)

    metric_path = os.path.join(econ, "results", "econ", variant, "metric.npy")
    if not os.path.exists(metric_path):
        sys.exit(f"benchmark produced no {metric_path} (exit code {code})")
    bench = np.load(metric_path, allow_pickle=True).item()["cape"]
    df = pd.DataFrame({"sample": bench["subject"], "chamfer_cm": bench["chamfer"],
                       "p2s_cm": bench["p2s"], "normal_l2": bench["nc"]})
    wanted = {s.split("/")[1] for s in subjects}
    df = df[df["sample"].map(lambda s: s.rsplit("-", 1)[0] in wanted)]
    tag = "ECON_IF" if a.ifnet else "ECON_EX"
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, f"cape_{tag}_per_sample.csv"), index=False)

    mean = df[["chamfer_cm", "p2s_cm", "normal_l2"]].mean()
    table = pd.DataFrame({"ours (reproduced)": mean, "paper": pd.Series(PAPER[variant])})
    table.loc["n_images"] = [len(df), 300]
    table.to_csv(os.path.join(a.out, f"cape_{tag}_summary.csv"))
    print(f"\n{tag} on CAPE ({len(df)} images)\n{table.round(4).to_string()}")
    if len(df) < 300:
        print("note: partial split; the paper numbers are on all 300 images")
    sys.exit(code)


if __name__ == "__main__":
    main()
