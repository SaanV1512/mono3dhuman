# mono3dhuman: ECON baseline + Track C (surface-aware skinning transfer)

Problem Statement 1, Stage 1: reproduce a clothed-human baseline from a single image and report its numbers.
The baseline is [ECON](https://github.com/YuliangXiu/ECON) (CVPR 2023), pinned to commit `d8f4e8b`.
The re-posing part of the 4D-DRESS evaluation is the Track C baseline that Stage 2 improves on.

Everything runs on free Colab or Kaggle GPUs (T4, 16 GB) from one notebook.

## Quick start

1. Push this folder to a GitHub repo of your own.
2. Register at <https://icon.is.tue.mpg.de/>. Accept the SMPL, SMPL-X, SMPLify, PIXIE and CAPE licences there.
3. Open `notebooks/stage1_baseline.ipynb` in Colab (T4 GPU runtime) or Kaggle (GPU T4, Internet on).
4. In the settings cell, set `REPO_URL` (and `FOURD_ROOT` if you have 4D-DRESS data). Then run all cells.

On the first run, setup takes about 30-45 minutes. On Colab, the built environment and models are cached to your Drive, so later sessions restore them in a few minutes.

## What gets measured

| Experiment | Data | Protocol | Metrics |
|---|---|---|---|
| Demo | ECON example image | ECON `apps.infer` | sanity check, VRAM, time |
| Reconstruction | CAPE, OOD-pose split (100 scans × 3 views) | ECON's own `apps.benchmark` (ICON/ECON protocol, GT SMPL body) | Chamfer, P2S (cm), normal consistency |
| Reconstruction | 4D-DRESS source frames | ECON output aligned to the scan with a similarity transform estimated from ECON's SMPL-X to the GT SMPL-X | Chamfer, P2S (cm), normal error |
| Re-posing (Track C baseline) | 4D-DRESS: source frame → other frames of the same sequence | ECON's avatarizer rule (3 nearest SMPL-X vertices, weights `exp(-d²)`, pose correctives), LBS with GT SMPL-X poses | the above + Chamfer within 10 cm of limb joints + % of edges stretched > 1.5× / 2× |

Every GPU run is wrapped by `scripts/gpu_monitor.py`, which appends wall time and peak VRAM (nvidia-smi) to `results/runs.jsonl`. `scripts/summarize.py` turns everything into `results/SUMMARY.md`.

The re-posing step also runs on the **ground-truth source scan** ("GT scan" rows). That shows how much error comes from skinning alone, separate from reconstruction error. Stage 2 should reduce both.

## Stage 2, Track C: surface-aware skinning transfer

ECON makes a reconstruction animatable by giving each vertex the skinning weights of its nearest
SMPL(-X) body vertices (k-NN, straight through 3D space). On loose clothing the nearest body part
can be the wrong limb (a coat tail near the thigh, a skirt between the knees), so re-posing tears the
garment. We transfer the weights **along the clothed surface** instead:

    min_W  sum_i m_i c_i ||w_i - w_knn,i||^2 + ell^2 tr(W^T L W),   c_i = max(exp(-(d_i/sigma)^2), eps)

`d_i` = distance to the body, `m_i` = vertex area, `L` = cotangent Laplacian of the clothed mesh
(negative cotangents clamped to 0). Closed form: `(M C + ell^2 L) W = M C W_knn`, one sparse solve
for all bones. Because the system matrix is an M-matrix with `A 1 = M C 1`, every vertex's weights
are a convex combination of anchor weights: non-negative and summing to 1 with no clipping.
`sigma -> 0` or `ell -> 0` gives back ECON's weights. Skinning: LBS (ECON) or dual quaternions.

Prior-work baseline: robust skin-weight transfer via weight inpainting (Abdrashitov et al.,
SIGGRAPH Asia 2023 Tech. Comm.): hard closest-point matching (distance <= 5% of the bounding-box
diagonal, normals within 35 deg, flipped-normal pass), then inpainting of the rest by minimising
tr(W^T Q W), Q = -L + L M^-1 L, then clamp + renormalise + 5 smoothing steps. Ours differs in using
*soft* distance-based confidence instead of a hard match test, a single Dirichlet energy, and a
closed form whose weights are provably non-negative and sum to one (no clamping).

| Experiment | Source mesh | Ground truth | Metrics |
|---|---|---|---|
| CAPE, all pairs (`--tag gt_all`) | GT scan A | scan B, same person + outfit | Chamfer, P2S, Chamfer near joints, % edges stretched, volume change, penetration |
| CAPE, reconstructions (`--tag recon`) | ECON's reconstruction of A | scan B | same |
| Ablation (`--tag ablation`) | GT scan A | scan B | same, over sigma and ell |
| In the wild | ECON on 17 loose-clothing photos (`examples/cloth`) | none | % edges stretched, volume change, penetration, render grids |

Bone transforms A -> B come from the ground-truth SMPL meshes (weighted Procrustes per bone), so
every method uses the same bones and only the weights / skinning scheme differ.

## Layout

```
env/environment.yml        conda env (Python 3.8, PyTorch 1.13, CUDA 11.6, cupy, no 'defaults' channel)
env/pip-constraints.txt    stops pip from replacing torch / numpy / lightning
scripts/setup_env.sh       micromamba + env + ECON@commit + PyTorch3D + C extensions + checks
scripts/patch_econ.py      Sapiens: download only selected checkpoints; writes configs/econ_stage1.yaml
scripts/fetch_gated.sh     licence-gated downloads (ECON's fetch_data.sh + CAPE icon_test.zip)
scripts/gpu_monitor.py     wall time + peak VRAM logger
scripts/cape_benchmark.py  runs ECON's CAPE benchmark (optionally a subset) -> CSV vs paper numbers
scripts/fourddress_prepare.py  picks source/target frames, copies source images for ECON
scripts/fourddress_eval.py     4D-DRESS recon + re-posing metrics (resumable)
scripts/summarize.py       results/SUMMARY.md
m3h/                       metrics, alignment, skinning, SMPL-X loading
m3h/skin_transfer.py       Track C method: k-NN and surface-aware weights, bone transforms, LBS, DQS
m3h/repose_eval.py         Track C evaluation helpers (weight variants, penetration, joint proxies)
scripts/cape_repose_eval.py    Track C on CAPE pairs (GT scans and ECON reconstructions)
scripts/wild_repose_eval.py    Track C on in-the-wild photos + render grids
scripts/mp_keypoints.py    MediaPipe Holistic in its own Python 3.11 env (ECON's keypoints)
configs/fourddress_pairs.yaml  which 4D-DRESS sequences/frames to use (edit to your download)
notebooks/stage1_baseline.ipynb
```

## Notes and known risks

- **Not yet run on a GPU.** The metric, alignment, skinning and SMPL-X code was tested on synthetic data. Re-posing a body with its own weights reproduces the target body to 1e-10 m. The environment build and ECON runs have not been tested on Colab/Kaggle. Likely failure points and fixes:
  - *Env solve fails:* `setup_env.sh` retries with ECON's own `environment.yaml`.
  - *No prebuilt PyTorch3D:* it compiles from source automatically (about 30 min).
  - *cupy import errors:* check that `cupy` and `cudatoolkit` in the env are both CUDA 11.x.
- **Sapiens is off by default.** ECON added Sapiens normals after the paper. The 2B model doesn't fit next to ECON on 16 GB, and its checkpoints were exported with a newer PyTorch than 1.13. The paper numbers don't use it.
- **CAPE subset:** `CAPE_SUBSET = 10` (30 images) is a quick check. Report the full split (`0`, 300 images, several GPU-hours) in the report. Runs resume across sessions.
- **4D-DRESS SMPL-X files:** the pickle format isn't documented. `m3h/smplx_io.py` tries the plausible readings (gender, hand-pose format, axis-angle vs matrices) and keeps the one that reproduces the stored `.ply` mesh. It stops with an error if none matches to within 1 cm.
- **Licences:** the downloaded SMPL-X/ECON/CAPE/4D-DRESS files are licensed to you. Don't commit them or share the Drive cache.
