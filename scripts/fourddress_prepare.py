"""Pick source/target frames from 4D-DRESS and copy the source images into an ECON input folder.

For every sequence in the pairs config, the SOURCE frame's image (one camera) is what ECON
reconstructs from; the TARGET frames are other frames of the same sequence that the
reconstruction gets re-posed to (Track C protocol in the project brief).

Writes <out>/images/<tag>.png and <out>/manifest.json.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from m3h.smplx_io import load_pickle  # noqa: E402

# From the 4D-DRESS dataset README (used only as the first gender guess for the SMPL-X fits).
GENDER = {
    "00122": "male", "00123": "female", "00127": "male", "00129": "female", "00134": "male",
    "00135": "male", "00136": "female", "00137": "female", "00140": "female", "00147": "female",
    "00148": "female", "00149": "male", "00151": "female", "00152": "female", "00154": "male",
    "00156": "female", "00160": "male", "00163": "female", "00167": "female", "00168": "male",
    "00169": "male", "00170": "female", "00174": "male", "00175": "male", "00176": "female",
    "00179": "male", "00180": "male", "00185": "female", "00187": "female", "00188": "male",
    "00190": "female", "00191": "female",
}


def fmt(frame):
    return f"{int(frame):05d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains the 4D-DRESS subject folders")
    ap.add_argument("--pairs", default="configs/fourddress_pairs.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--apply-mask", action="store_true",
                    help="white-out the background with 4D-DRESS masks (off = in-the-wild setting)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.pairs))
    cam_default = str(cfg.get("camera", "0004"))
    n_tgt_default = int(cfg.get("num_targets", 4))
    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest = []

    for s in cfg["sequences"]:
        subj, outfit, take = str(s["subject"]).zfill(5), s["outfit"], s["take"]
        seq_dir = os.path.join(a.root, subj, outfit, take)
        if not os.path.isdir(seq_dir):
            print(f"[skip] {seq_dir} not found")
            continue
        frames = [fmt(f) for f in load_pickle(os.path.join(seq_dir, "basic_info.pkl"))["scan_frames"]]
        src = fmt(s["source_frame"]) if s.get("source_frame") is not None else frames[0]
        if src not in frames:
            raise SystemExit(f"source frame {src} not in {seq_dir}")
        if s.get("target_frames"):
            tgts = [fmt(f) for f in s["target_frames"]]
        else:  # evenly spaced over the rest of the sequence
            rest = [f for f in frames if f != src]
            n = min(int(s.get("num_targets", n_tgt_default)), len(rest))
            tgts = [rest[i] for i in np.linspace(0, len(rest) - 1, n).round().astype(int)]
        cam = str(s.get("camera", cam_default))
        img = os.path.join(seq_dir, "Capture", cam, "images", f"capture-f{src}.png")
        if not os.path.exists(img):
            raise SystemExit(f"missing image {img} (check the camera id)")
        tag = f"{subj}_{outfit}_{take}_f{src}_c{cam}"
        dst = os.path.join(img_dir, f"{tag}.png")
        if a.apply_mask:
            from PIL import Image

            m = np.array(Image.open(os.path.join(seq_dir, "Capture", cam, "masks", f"mask-f{src}.png")))
            m = (m > 127) if m.ndim == 2 else (m[..., 0] > 127)
            im = np.array(Image.open(img).convert("RGB"))
            im[~m] = 255
            Image.fromarray(im).save(dst)
        else:
            shutil.copy(img, dst)
        manifest.append({
            "tag": tag, "subject": subj, "outfit": outfit, "take": take, "camera": cam,
            "gender": GENDER.get(subj, "neutral"), "seq_dir": os.path.abspath(seq_dir),
            "source_frame": src, "target_frames": tgts, "masked_input": bool(a.apply_mask),
        })
        print(f"{tag}: targets {tgts}")

    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(manifest)} source images -> {img_dir}")


if __name__ == "__main__":
    main()
