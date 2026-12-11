"""MediaPipe Holistic keypoints for ECON, run in its own Python (3.10-3.12) env.

ECON (Python 3.8) calls this in a subprocess because no MediaPipe release on PyPI
still works on Python 3.8 *and* ships the legacy `mp.solutions.holistic` API.
0.10.21 is the last release with both Holistic and Linux wheels for 3.10-3.12.

Usage: python mp_keypoints.py <image.npy: HxWx3 uint8 RGB> <out.npz>
Writes float32 (N,4) arrays [x, y, z, visibility] named body/lhand/rhand/face,
leaving out any part MediaPipe did not detect (same semantics as ECON's get_keypoints).
"""
import os
import sys

# Notebook kernels export MPLBACKEND=module://matplotlib_inline..., which this env's
# matplotlib rejects; MediaPipe imports pyplot, so force a plain backend first.
os.environ["MPLBACKEND"] = "Agg"

import mediapipe as mp  # noqa: E402
import numpy as np


def xyv(lmks, body):
    return np.array([[l.x, l.y, l.z, l.visibility if body else 1.0] for l in lmks.landmark],
                    dtype=np.float32)


def main(img_path, out_path):
    img = np.load(img_path)
    with mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=2) as holistic:
        res = holistic.process(img)
    out = {}
    for key, attr, body in [("body", "pose_landmarks", True), ("lhand", "left_hand_landmarks", False),
                            ("rhand", "right_hand_landmarks", False), ("face", "face_landmarks", False)]:
        lmks = getattr(res, attr)
        if lmks is not None:
            out[key] = xyv(lmks, body)
    np.savez(out_path, **out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
