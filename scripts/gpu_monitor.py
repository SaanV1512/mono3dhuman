"""Run a command, stream and save its output, and record wall time and peak GPU memory.

Peak memory is polled from nvidia-smi (whole GPU, so it includes the CUDA context and any
other process on that GPU; the idle usage before the run is recorded too).

Usage:
    python scripts/gpu_monitor.py --name demo --log results/runs.jsonl --cwd work/ECON -- \
        python -m apps.infer -cfg configs/econ_stage1.yaml -in_dir examples -out_dir out
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time


def gpu_query(index):
    out = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.used,name,memory.total",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(", ")
    return int(out[0]), out[1], int(out[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label for this run in the log")
    ap.add_argument("--log", default="results/runs.jsonl")
    ap.add_argument("--logs-dir", default=None, help="where to save stdout (default: next to --log)")
    ap.add_argument("--cwd", default=None)
    ap.add_argument("--gpu", type=int, default=int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or 0))
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given (put it after --)")

    log_path = os.path.abspath(a.log)
    logs_dir = os.path.abspath(a.logs_dir or os.path.join(os.path.dirname(log_path), "logs"))
    os.makedirs(logs_dir, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = os.path.join(logs_dir, f"{a.name}-{stamp}.log")

    idle, gpu_name, gpu_total = gpu_query(a.gpu)
    peak = [idle]
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            try:
                peak[0] = max(peak[0], gpu_query(a.gpu)[0])
            except Exception:
                pass
            stop.wait(a.interval)

    threading.Thread(target=poll, daemon=True).start()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(out_path, "w") as fout:
        proc = subprocess.Popen(cmd, cwd=a.cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fout.write(line)
        code = proc.wait()
    wall = time.time() - t0
    stop.set()

    rec = {
        "name": a.name,
        "start": stamp,
        "cmd": " ".join(cmd),
        "exit_code": code,
        "wall_s": round(wall, 1),
        "gpu_hours": round(wall / 3600.0, 4),
        "peak_vram_mib": peak[0],
        "idle_vram_mib": idle,
        "gpu": gpu_name,
        "gpu_total_mib": gpu_total,
        "stdout_log": out_path,
    }
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"\n[gpu_monitor] {a.name}: exit {code} | {wall/60:.1f} min | "
          f"peak VRAM {peak[0]} MiB of {gpu_total} ({gpu_name}) | log {out_path}")
    sys.exit(code)


if __name__ == "__main__":
    main()
