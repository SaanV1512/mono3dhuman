import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7.5, "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919",
                     "pdf.fonttype": 42})
# one fixed colour per method (validated categorical slots; values are always printed on the bars)
COLORS = {"econ_knn": "#f47230", "robust_inpaint": "#00b894", "ours": "#257de0"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"econ_knn": "ECON k-NN", "robust_inpaint": "Robust inpainting"}
RENDER_POSES = ["source", "legs_apart", "sit", "arms_up", "forearm_twist"]   # row order in wild_renders/*.png


def ours_label(m):
    s, l = m.replace("ours_s", "").split("cm_l")
    return rf"Ours ($\sigma$={s}, $\ell$={l.replace('cm', '')} cm)"


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


def read(R, name, nidx):
    p = os.path.join(R, name)
    return pd.read_csv(p, index_col=list(range(nidx))) if os.path.exists(p) else None


# ------------------------------------------------------------------------------------- tearing bars
def tearing_bars(R, out, ours, metric="stretch_gt2x_pct"):
    groups, vals = [], {}
    gt = read(R, "cape_repose_gt_all_summary.csv", 3)
    cl = read(R, "cape_repose_gt_all_by_clothing.csv", 4)
    rc = read(R, "cape_repose_recon_summary.csv", 3)
    wd = read(R, "wild_repose_main_summary.csv", 2)
    sets = []
    if gt is not None:
        sets.append(("CAPE\nGT scans", lambda m: gt.loc[("gt_scan", m, "lbs"), metric]))
    if cl is not None and "loose (blazer)" in cl.index.get_level_values(0):
        sets.append(("CAPE GT\nblazer only", lambda m: cl.loc[("loose (blazer)", "gt_scan", m, "lbs"), metric]))
    if rc is not None:
        sets.append(("CAPE\nECON recon", lambda m: rc.loc[("recon", m, "lbs"), metric]))
    if wd is not None:
        sets.append((f"In the wild", lambda m: wd.loc[(m, "lbs"), metric]))
    if not sets:
        print("tearing_bars: no summary CSVs found, skipped")
        return
    methods = ["econ_knn", "robust_inpaint", ours]
    for name, get in sets:
        groups.append(name)
        for m in methods:
            try:
                v = float(get(m))
            except KeyError:
                v = np.nan
            vals.setdefault(m, []).append(v)
    fig, a = plt.subplots(figsize=(3.45, 1.85))
    x = np.arange(len(groups))
    w = 0.26
    for i, m in enumerate(methods):
        v = np.array(vals[m])
        col = COLORS["ours"] if m == ours else COLORS[m]
        bars = a.bar(x + (i - 1) * (w + 0.015), np.nan_to_num(v), w, color=col,
                     label=LABEL.get(m) or ours_label(m), zorder=3)
        for b, val in zip(bars, v):
            if np.isfinite(val):
                a.text(b.get_x() + b.get_width() / 2, val + 0.02 * np.nanmax(list(map(np.nanmax, vals.values()))),
                       f"{val:.2f}" if val >= 0.01 else f"{val:.3f}", ha="center", va="bottom", fontsize=5.6,
                       color=TXT)
    a.set_xticks(x)
    a.set_xticklabels(groups, fontsize=6.5, color=TXT)
    a.set_ylabel("edges stretched > 2× (%)" if metric == "stretch_gt2x_pct" else metric)
    a.set_ylim(0, 1.18 * np.nanmax(list(map(np.nanmax, vals.values()))))
    a.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    for sp in ["top", "right"]:
        a.spines[sp].set_visible(False)
    a.legend(frameon=False, fontsize=6.3, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.16), handlelength=1.2,
             columnspacing=0.8)
    save(fig, out, "tearing_bars")


# ------------------------------------------------------------------------------------- ablation
def ablation(R, out):
    ab = read(R, "cape_repose_ablation_summary.csv", 3)
    if ab is None:
        print("ablation: cape_repose_ablation_summary.csv not found, skipped")
        return
    ab = ab.xs("lbs", level="skinner") if "skinner" in ab.index.names else ab.xs("lbs", level=2)
    ab = ab.droplevel(0)
    fig, a = plt.subplots(figsize=(3.45, 1.9))
    groups = {}                                   # ell -> [(sigma, chamfer, tear)]
    for m, r in ab.iterrows():
        if m != "econ_knn" and not m.startswith("ours_"):
            continue
        econ = m == "econ_knn"
        x, y = r["chamfer_cm"], r["stretch_gt2x_pct"]
        a.scatter(x, y, s=30, zorder=3, edgecolor="white", linewidth=1.2,
                  color=COLORS["econ_knn"] if econ else COLORS["ours"], marker="s" if econ else "o")
        if econ:
            a.annotate("ECON k-NN", (x, y), xytext=(6, -3), textcoords="offset points", fontsize=6.2, color=TXT)
        else:
            sg, l = m.replace("ours_s", "").split("cm_l")
            groups.setdefault(l.replace("cm", ""), []).append((sg, x, y))
    ymax = ab["stretch_gt2x_pct"].max()
    for l, pts in groups.items():
        if len(pts) == 1:                         # one point: label it directly
            sg, x, y = pts[0]
            a.annotate(rf"$\sigma$={sg}, $\ell$={l} cm", (x, y), xytext=(6, 4), textcoords="offset points",
                       fontsize=6.2, color=TXT)
        else:                                     # several sigmas at one ell: one label with a leader line
            xs, ys = [p[1] for p in pts], [p[2] for p in pts]
            sigmas = ", ".join(p[0] for p in sorted(pts, key=lambda p: float(p[0])))
            a.annotate(rf"$\sigma$ = {sigmas} cm ($\ell$ = {l} cm)", (np.mean(xs), np.mean(ys)),
                       xytext=(np.mean(xs) + 0.012, np.mean(ys) + 0.35 * ymax), fontsize=6.2, color=TXT,
                       arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5))
    a.set_xlabel("Chamfer distance to target scan (cm)  ← better")
    a.set_ylabel("edges stretched > 2× (%)\n← better")
    a.grid(True, color=GRID, lw=0.5, zorder=0)
    for sp in ["top", "right"]:
        a.spines[sp].set_visible(False)
    save(fig, out, "ablation")


# ------------------------------------------------------------------------------------- shading
def clay(img):
    """Turn a normal-map image (RGB = camera-space normal x,y,z mapped to 0..255, white background)
    into a grey 'clay' render with one key light and a soft fill, so shape reads as 3D."""
    img = np.asarray(img)
    bg = (img >= 250).all(-1)
    n = img.astype(np.float64) / 127.5 - 1.0
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    n = np.where(n[..., 2:3] < 0, -n, n)                    # two-sided: light the inside of open cloth too
    key = np.array([-0.45, 0.55, 0.70]); key /= np.linalg.norm(key)
    fill = np.array([0.6, -0.1, 0.8]); fill /= np.linalg.norm(fill)
    h = key + np.array([0, 0, 1.0]); h /= np.linalg.norm(h)
    diff = np.clip(n @ key, 0, None)
    spec = np.clip(n @ h, 0, None) ** 30
    shade = 0.16 + 0.70 * diff + 0.22 * np.clip(n @ fill, 0, None) + 0.12 * spec
    base = np.array([0.80, 0.78, 0.75])                     # warm light grey
    out = np.clip(shade[..., None] * base, 0, 1)
    out[bg] = 1.0
    return (out * 255).astype(np.uint8)


# ------------------------------------------------------------------------------------- wild grid
def wild_grid(R, out, image, poses, ncols, col_labels, shading="clay"):
    path = os.path.join(R, "wild_renders", image + ".png")
    if not os.path.exists(path):
        names = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(R, "wild_renders", "*.png"))]
        print(f"wild_grid: {path} not found. Available: {sorted(names)}")
        return
    im = np.asarray(Image.open(path).convert("RGB"))
    rows = (im < 245).any(2).any(1)
    bands, inb = [], False
    for i, v in enumerate(rows):
        if v and not inb:
            s, inb = i, True
        if not v and inb:
            bands.append((s, i))
            inb = False
    if inb:
        bands.append((s, len(rows)))
    images = [b for b in bands if b[1] - b[0] > 60]          # tall bands = render rows; short = text
    if len(images) != len(RENDER_POSES):
        print(f"wild_grid: found {len(images)} render rows, expected {len(RENDER_POSES)}; check the PNG")
    tw = im.shape[1] // ncols
    fig, ax = plt.subplots(len(poses), ncols, figsize=(7.0, 1.47 * len(poses)),
                           gridspec_kw=dict(wspace=0.0, hspace=0.02), squeeze=False)
    for r, pose in enumerate(poses):
        y0, y1 = images[RENDER_POSES.index(pose)]
        for c in range(ncols):
            a = ax[r, c]
            tile = im[max(y0 - 4, 0):y1 + 4, c * tw:(c + 1) * tw]
            a.imshow(clay(tile) if shading == "clay" else tile)
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if r == 0:
                a.set_title(col_labels[c], fontsize=8.5, color=TXT)
            if c == 0:
                a.set_ylabel(pose.replace("_", " "), fontsize=8.5, color=TXT)
    save(fig, out, "wild_grid")


# ------------------------------------------------------------------------------------- toy skirt
def toy(out, sigma=0.03, ell=0.05, shading="clay"):
    import trimesh
    from m3h import metrics as mt
    from m3h import skin_transfer as st

    def vtube(r, y0, y1, cx=0.0, nr=40, na=48, caps=True):
        ys = np.linspace(y1, y0, nr)
        ang = np.linspace(0, 2 * np.pi, na, endpoint=False)
        V = np.stack([cx + r * np.tile(np.cos(ang), nr), np.repeat(ys, na), r * np.tile(np.sin(ang), nr)], 1)
        F = []
        for i in range(nr - 1):
            for j in range(na):
                p, q = i * na + j, i * na + (j + 1) % na
                F += [[p, p + na, q], [q, p + na, q + na]]
        if caps:
            V = np.vstack([V, [[cx, y1, 0], [cx, y0, 0]]])
            c0, c1 = len(V) - 2, len(V) - 1
            for j in range(na):
                F += [[c0, (j + 1) % na, j], [c1, (nr - 1) * na + j, (nr - 1) * na + (j + 1) % na]]
        return V, np.asarray(F)

    def about(axis, deg, p):
        R = trimesh.transformations.rotation_matrix(np.radians(deg), axis)[:3, :3]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p - R @ p
        return T

    # body: torso (bone 0) + two legs (bones 1, 2) blended at the hips
    BV, BF, BW, off = [], [], [], 0
    for k, (v, f) in enumerate([vtube(0.16, 0.0, 0.5), vtube(0.07, -0.9, 0.0, 0.1), vtube(0.07, -0.9, 0.0, -0.1)]):
        w = np.zeros((len(v), 3))
        if k == 0:
            w[:, 0] = 1
        else:
            t = np.clip(-v[:, 1] / 0.15, 0, 1)
            w[:, k], w[:, 0] = t, 1 - t
        BV.append(v); BF.append(f + off); BW.append(w); off += len(v)
    BV, BF, BW = np.vstack(BV), np.vstack(BF)[:, ::-1].copy(), np.vstack(BW)   # outward normals
    # skirt: tight at the waist, flaring to the knees, open at the hem
    SV, SF = vtube(0.24, -0.5, 0.02, nr=60, na=96, caps=False)
    r_new = 0.165 + (0.02 - SV[:, 1]) / 0.52 * (0.26 - 0.165)
    SV[:, [0, 2]] *= (r_new / 0.24)[:, None]
    SF = SF[:, ::-1].copy()                                                      # outward normals
    poses = {"legs apart": np.stack([np.eye(4), about([0, 0, 1], 35, np.array([0.1, -0.05, 0])),
                                     about([0, 0, 1], -35, np.array([-0.1, -0.05, 0]))]),
             "sit": np.stack([np.eye(4), about([1, 0, 0], -80, np.array([0.1, -0.05, 0])),
                              about([1, 0, 0], -80, np.array([-0.1, -0.05, 0]))])}
    Ws = {"ECON": st.knn_weights(SV, BV, BW),
          "Robust": st.robust_inpaint_weights(SV, SF, BV, BF, BW),
          "Ours": st.diffused_weights(SV, SF, BV, BW, BF, sigma=sigma, ell=ell)}
    frame = np.eye(3)
    fig, ax = plt.subplots(1, 6, figsize=(3.45, 1.05), gridspec_kw=dict(wspace=0.06))
    k = 0
    for pose, T in poses.items():
        meshes = []
        for name, W in Ws.items():
            V1 = st.lbs(SV, W, T)
            Vb = st.lbs(BV, BW, T)
            meshes.append(trimesh.util.concatenate([trimesh.Trimesh(Vb, BF, process=False),
                                                    trimesh.Trimesh(V1, SF, process=False)]))
            print(f"toy {pose} {name}: {st.edge_stretch(SF, SV, V1)}")
        allv = np.vstack([m.vertices for m in meshes])
        center, half = (allv.min(0) + allv.max(0)) / 2, 0.55 * float(np.ptp(allv, 0).max())
        for name, m in zip(Ws, meshes):
            img = mt.render_normals(m, center, half, frame, 240)
            img = ((img + 1) * 0.5 * 255).clip(0, 255).astype(np.uint8)
            img[(img == 127).all(-1)] = 255
            a = ax[k]
            a.imshow(clay(img) if shading == "clay" else img)
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            a.set_title({"ECON": "ECON\nk-NN", "Robust": "Robust\ninpainting"}.get(name, "Ours"),
                        fontsize=6.5, color=TXT, pad=2, linespacing=0.95)
            if name == "ECON":
                a.set_xlabel(pose, fontsize=6.5, color=TXT2, labelpad=2)
            k += 1
    save(fig, out, "toy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results folder (where SUMMARY.md is)")
    ap.add_argument("--out", default=None, help="default <results>/figs")
    ap.add_argument("--ours", default="ours_s3cm_l5cm", help="which of our settings to plot in the bars")
    ap.add_argument("--wild-image", default=None, help="name of a PNG in <results>/wild_renders (no .png)")
    ap.add_argument("--wild-poses", default="source,legs_apart,arms_up")
    ap.add_argument("--wild-cols", default=r"ECON k-NN,Robust inpainting,Ours ($\ell$ = 5 cm),Ours ($\ell$ = 2 cm)",
                    help="column titles, in the order of the render grid")
    ap.add_argument("--skip-toy", action="store_true")
    ap.add_argument("--shading", default="clay", choices=["clay", "normal"],
                    help="clay = grey shaded renders (reads as 3D); normal = raw normal-map colours")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "figs")
    os.makedirs(out, exist_ok=True)
    tearing_bars(a.results, out, a.ours)
    ablation(a.results, out)
    if a.wild_image:
        cols = a.wild_cols.split(",")
        wild_grid(a.results, out, a.wild_image, a.wild_poses.split(","), len(cols), cols, a.shading)
    else:
        print("wild_grid: pass --wild-image <name>; available:",
              sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.results, "wild_renders", "*.png"))))
    if not a.skip_toy:
        toy(out, shading=a.shading)


if __name__ == "__main__":
    main()