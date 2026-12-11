"""Load 4D-DRESS SMPL-X fits and evaluate them with the `smplx` package.

4D-DRESS stores one SMPL-X parameter pickle per frame (mesh-fXXXXX_smplx.pkl) next to the
posed SMPL-X mesh (mesh-fXXXXX_smplx.ply). The exact key names / shapes / hand-pose format are
not documented, so `SmplxFit.from_files` tries the plausible interpretations (gender,
flat_hand_mean, rotation-matrix vs axis-angle) and keeps the one whose forward pass matches the
stored .ply mesh. A rigid model->world map G absorbs any fixed rotation/offset between them.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass

import numpy as np
import torch

POSE_KEYS = ["global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
             "left_hand_pose", "right_hand_pose"]
ALIASES = {
    "expression": ["expression", "expr", "exp"],
    "betas": ["betas", "shape", "beta"],
    "transl": ["transl", "trans", "translation"],
}
# SMPL-X joints used for the "near joints" metric: hips, knees, ankles, shoulders, elbows, wrists
LIMB_JOINTS = [1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21]
HEAD, PELVIS = 15, 0


def load_pickle(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            return pickle.load(f, encoding="latin1")


def _np(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _to_axis_angle(x):
    """Accept axis-angle (...,3) or rotation matrices (...,3,3); return flat axis-angle."""
    from scipy.spatial.transform import Rotation

    x = _np(x)
    if x.size % 9 == 0 and (x.ndim >= 2 and x.shape[-2:] == (3, 3)):
        return Rotation.from_matrix(x.reshape(-1, 3, 3)).as_rotvec().reshape(-1)
    return x.reshape(-1)


def normalise_params(raw: dict) -> dict:
    """Map a raw 4D-DRESS parameter dict to smplx-package names as flat float arrays."""
    p = {}
    for k in POSE_KEYS:
        if k in raw and raw[k] is not None:
            p[k] = _to_axis_angle(raw[k])
    for k, names in ALIASES.items():
        for n in names:
            if n in raw and raw[n] is not None:
                p[k] = _np(raw[n]).reshape(-1)
                break
    if "body_pose" not in p and "poses" in raw:          # packed (55*3) full pose
        full = _np(raw["poses"]).reshape(-1)
        p["global_orient"], p["body_pose"] = full[:3], full[3:66]
        p["jaw_pose"], p["leye_pose"], p["reye_pose"] = full[66:69], full[69:72], full[72:75]
        p["left_hand_pose"], p["right_hand_pose"] = full[75:120], full[120:165]
    if "body_pose" not in p:
        raise KeyError(f"no body pose in SMPL-X pickle; keys: {sorted(raw.keys())}")
    return p


def model_file(model_root, gender):
    d = os.path.join(model_root, "smplx")
    for ext in ("npz", "pkl"):
        if os.path.exists(os.path.join(d, f"SMPLX_{gender.upper()}.{ext}")):
            return ext
    return None


def build_model(model_root, gender, p, flat_hand_mean):
    import smplx

    hand = p.get("left_hand_pose")
    use_pca = hand is not None and hand.size != 45
    return smplx.create(
        model_root, model_type="smplx", gender=gender, ext=model_file(model_root, gender),
        num_betas=p["betas"].size if "betas" in p else 10,
        num_expression_coeffs=p["expression"].size if "expression" in p else 10,
        use_pca=use_pca, num_pca_comps=hand.size if use_pca else 6,
        flat_hand_mean=flat_hand_mean, use_face_contour=False,
    ).double()


def rigid_fit(src, dst):
    """Best rotation+translation dst ~= R src + t; returns (4x4, mean residual)."""
    from .geometry import umeyama

    _, R, t = umeyama(src, dst, with_scale=False)
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = R, t
    res = np.linalg.norm(src @ R.T + t - dst, axis=1).mean()
    return G, float(res)


@dataclass
class SmplxFit:
    """A posed SMPL-X body with everything needed for skinning."""
    verts: np.ndarray        # (V,3) posed vertices in WORLD frame (= G applied)
    joints: np.ndarray       # (55,3) posed joints in WORLD frame
    A: np.ndarray            # (55,4,4) joint transforms (model frame, before transl)
    pose_offsets: np.ndarray  # (V,3) pose-corrective offsets in rest pose
    lbs_weights: np.ndarray  # (V,55)
    transl: np.ndarray       # (3,)
    G: np.ndarray            # (4,4) model -> world
    faces: np.ndarray
    fit_error_m: float       # mean vertex error vs the stored .ply
    config: dict

    @property
    def up(self):
        v = self.joints[HEAD] - self.joints[PELVIS]
        return v / np.linalg.norm(v)

    @staticmethod
    def forward(model, p):
        from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

        t = {k: torch.as_tensor(v, dtype=torch.float64).view(1, -1) for k, v in p.items()}
        with torch.no_grad():
            out = model(**t, return_full_pose=True)
            full_pose = out.full_pose.view(1, -1, 3)
            betas = t.get("betas", torch.zeros(1, model.num_betas, dtype=torch.float64))
            expr = t.get("expression", torch.zeros(1, model.num_expression_coeffs, dtype=torch.float64))
            shape = torch.cat([betas, expr], -1)
            shapedirs = torch.cat([model.shapedirs, model.expr_dirs], -1)
            v_shaped = model.v_template[None] + blend_shapes(shape, shapedirs)
            J = vertices2joints(model.J_regressor, v_shaped)
            rot = batch_rodrigues(full_pose.view(-1, 3)).view(1, -1, 3, 3)
            eye = torch.eye(3, dtype=torch.float64)
            pose_feat = (rot[:, 1:] - eye).view(1, -1)
            pose_off = (pose_feat @ model.posedirs).view(1, -1, 3)
            J_posed, A = batch_rigid_transform(rot, J, model.parents)
        transl = _np(t["transl"]).reshape(3) if "transl" in t else np.zeros(3)
        return {
            "verts": _np(out.vertices[0]), "J_posed": _np(J_posed[0]) + transl, "A": _np(A[0]),
            "pose_off": _np(pose_off[0]), "W": _np(model.lbs_weights), "transl": transl,
            "faces": np.asarray(model.faces, dtype=np.int64),
        }

    @classmethod
    def from_files(cls, pkl_path, ply_path, model_root, gender_hint="neutral", tol_m=0.01):
        import trimesh

        p = normalise_params(load_pickle(pkl_path))
        ref = np.asarray(trimesh.load(ply_path, process=False).vertices, dtype=np.float64)
        genders = [g for g in [gender_hint, "neutral", "male", "female"] if model_file(model_root, g)]
        genders = list(dict.fromkeys(genders))
        if not genders:
            raise FileNotFoundError(f"no SMPL-X model files under {model_root}/smplx")
        best = None
        for g in genders:
            for flat in (False, True):
                model = build_model(model_root, g, p, flat)
                fw = cls.forward(model, p)
                if len(fw["verts"]) == len(ref):
                    G, err = rigid_fit(fw["verts"], ref)
                else:  # different topology: fall back to nearest-neighbour error
                    from scipy.spatial import cKDTree

                    G, err = np.eye(4), float(cKDTree(ref).query(fw["verts"])[0].mean())
                if best is None or err < best[0]:
                    best = (err, g, flat, fw, G)
                if err < 1e-4:
                    break
            if best[0] < 1e-4:
                break
        err, g, flat, fw, G = best
        if err > tol_m:
            raise RuntimeError(
                f"SMPL-X params in {pkl_path} do not reproduce {ply_path} (best mean error "
                f"{err*100:.2f} cm, gender={g}, flat_hand_mean={flat}). Param keys/shapes: "
                f"{ {k: v.shape for k, v in p.items()} }")

        def world(x):
            return x @ G[:3, :3].T + G[:3, 3]

        return cls(verts=world(fw["verts"]), joints=world(fw["J_posed"]), A=fw["A"],
                   pose_offsets=fw["pose_off"], lbs_weights=fw["W"], transl=fw["transl"], G=G,
                   faces=fw["faces"], fit_error_m=err,
                   config={"gender": g, "flat_hand_mean": flat})

    @classmethod
    def from_params(cls, p_raw, model_root, gender, flat_hand_mean, G=None):
        """Same as from_files but with a known configuration and no .ply check."""
        p = normalise_params(p_raw)
        fw = cls.forward(build_model(model_root, gender, p, flat_hand_mean), p)
        G = np.eye(4) if G is None else G

        def world(x):
            return x @ G[:3, :3].T + G[:3, 3]

        return cls(verts=world(fw["verts"]), joints=world(fw["J_posed"]), A=fw["A"],
                   pose_offsets=fw["pose_off"], lbs_weights=fw["W"], transl=fw["transl"], G=G,
                   faces=fw["faces"], fit_error_m=float("nan"),
                   config={"gender": gender, "flat_hand_mean": flat_hand_mean})
