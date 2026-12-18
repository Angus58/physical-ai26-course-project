"""Shared helpers for the data-verification figures: episode loading, frame extraction, front-camera projection, Franka FK.

All positions are in the env-local frame of the dataset columns (metres).
"""

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FPS = 60
W, H = 640, 480
PLATE_XY = np.array([7.00, 2.90])
SIDE_OFFSET, HALF_SIZE = 0.12, 0.05

# cutlery_arrangement_env_cfg.py: front camera offset (opengl convention, quaternion w,x,y,z);
# single_arm_franka_cfg.py: focal_length 55 (overridden), horizontal_aperture 38.11, 640x480.
CAM_POS = np.array([7.05, 4.77904, 1.16108])
CAM_QUAT = np.array([0.00747, 0.00888, 0.64418, 0.76479])
FX = 55.0 / 38.11 * W
ROBOT_POS = np.array([7.0, 2.4, 0.6])
ROBOT_QUAT = np.array([0.707, 0.0, 0.0, 0.707])


def quat_to_rot(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


R_CAM = quat_to_rot(CAM_QUAT)
R_ROBOT = quat_to_rot(ROBOT_QUAT)


def project(points):
    """Env-local points (N, 3) to front-camera pixels (N, 2). OpenGL camera: looks along -Z, +Y up."""
    p = (np.atleast_2d(points) - CAM_POS) @ R_CAM
    depth = -p[:, 2]
    return np.stack([W / 2 + FX * p[:, 0] / depth, H / 2 - FX * p[:, 1] / depth], axis=1)


# Franka Panda, modified DH (a_{i-1}, d_i, alpha_{i-1}) from the Franka documentation.
_DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
       (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]
_TCP_D = 0.107 + 0.1034  # flange plus hand TCP


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def tcp_positions(joints):
    """Joint angles (N, 7) to gripper TCP positions (N, 3) in the env-local frame."""
    out = np.empty((len(joints), 3))
    for n, q in enumerate(joints):
        T = np.eye(4)
        for (a, d, alpha), theta in zip(_DH, q):
            T = T @ _mdh(a, d, alpha, theta)
        T = T @ _mdh(0, _TCP_D, 0, 0)
        out[n] = R_ROBOT @ T[:3, 3] + ROBOT_POS
    return out


def success_squares():
    """Centres of the fork and knife success squares (plate at its nominal position)."""
    return PLATE_XY + [-SIDE_OFFSET, 0.0], PLATE_XY + [SIDE_OFFSET, 0.0]


class Dataset:
    def __init__(self, root):
        self.root = Path(root)
        cols = ["episode_index", "frame_index", "observation.state", "action",
                "object_position.fork", "object_position.knife", "lighting.rect_light"]
        tables = [pq.read_table(p, columns=cols) for p in sorted((self.root / "data").rglob("*.parquet"))]
        self._cols = {c: np.concatenate([t.column(c).to_numpy(zero_copy_only=False) for t in tables]) for c in cols}
        eps = pq.read_table(sorted((self.root / "meta" / "episodes").rglob("*.parquet"))[0]).to_pylist()
        self.video = {}
        for e in eps:
            for cam in ("front", "wrist"):
                k = f"videos/observation.images.{cam}"
                self.video[(e["episode_index"], cam)] = (e[f"{k}/chunk_index"], e[f"{k}/file_index"], e[f"{k}/from_timestamp"])
        self.episodes = sorted(np.unique(self._cols["episode_index"]).tolist())

    @lru_cache(maxsize=8)
    def episode(self, ep):
        idx = np.where(self._cols["episode_index"] == ep)[0]
        idx = idx[np.argsort(self._cols["frame_index"][idx])]
        g = lambda c: np.stack(self._cols[c][idx]).astype(float)
        state = g("observation.state")
        return {"state": state, "action": g("action"), "fork": g("object_position.fork"),
                "knife": g("object_position.knife"), "light": g("lighting.rect_light")[0],
                "tcp": tcp_positions(state[:, :7])}

    def frame(self, ep, frame_idx, cam="front"):
        chunk, file, t0 = self.video[(ep, cam)]
        path = self.root / f"videos/observation.images.{cam}/chunk-{chunk:03d}/file-{file:03d}.mp4"
        # A plain -ss seek on these AV1 files lands on the wrong frame near episode ends (checked 2026-12-18);
        # seek 2 s early with the original timestamps and select by timestamp instead.
        t = t0 + frame_idx / FPS
        raw = subprocess.run(["ffmpeg", "-v", "error", "-copyts", "-ss", f"{max(t - 2, 0):.4f}", "-i", str(path),
                              "-vf", f"select='gte(t,{t - 0.25 / FPS:.5f})'", "-frames:v", "1", "-vsync", "0",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(H, W, 3)
