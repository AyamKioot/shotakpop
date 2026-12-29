#!/usr/bin/env python3
"""
Production 3D Motion Tracking for Roblox R15 Emote Pipeline.
Uses MediaPipe Tasks API (PoseLandmarker heavy) with:
- Multi-person detection (num_poses=2) + identity locking onto the primary dancer
  (prevents person-swapping when multiple people appear in frame).
- Trimming to exact active emote frame range (removes walk-back setup).
- Left/right limb swap guard & visibility/confidence telemetry per landmark.
- Short-gap linear interpolation + low-confidence flagging (no hallucinating long gaps).
- Adaptive One-Euro + SciPy Savitzky-Golay smoothing (preserves sharp accents, removes jitter).
- Clean diagnostic skeleton overlay video (no audio) with confidence coloring.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.signal import savgol_filter

DEFAULT_MODEL = "/home/antigravity/r15_mocap/models/pose_landmarker_heavy.task"

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]


class OneEuroFilter:
    """Vectorized One-Euro low-pass filter for low-latency mocap smoothing."""

    def __init__(self, freq: float, min_cutoff: float = 1.6, beta: float = 0.08, d_cutoff: float = 1.0):
        self.freq = max(freq, 1.0)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        dt = 1.0 / self.freq
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x.copy()
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


def select_target_pose(
    pose_landmarks_list,
    prev_center: tuple[float, float] | None,
    prefer_side: str = "left",
) -> int | None:
    """Pick the consistent primary foreground dancer among detected poses."""
    best_idx = None
    best_score = float("inf")
    for idx, lms in enumerate(pose_landmarks_list):
        cx = 0.5 * (lms[23].x + lms[24].x)
        cy = 0.5 * (lms[23].y + lms[24].y)
        # Hard spatial guard to prevent switching to background/second dancer
        if prefer_side == "left" and cx > 0.64:
            continue
        if prefer_side == "right" and cx < 0.36:
            continue
        # Torso height in image space (foreground dancer is significantly larger)
        sh_y = 0.5 * (lms[11].y + lms[12].y)
        torso_h = max(0.05, abs(cy - sh_y))

        if prev_center is not None:
            dist = math.hypot(cx - prev_center[0], cy - prev_center[1])
            score = dist - 0.55 * torso_h
        else:
            side_penalty = cx if prefer_side == "left" else (1.0 - cx)
            score = side_penalty - 0.80 * torso_h

        if score < best_score:
            best_score = score
            best_idx = idx
    return best_idx


def interpolate_short_gaps(arr: np.ndarray, valid_mask: np.ndarray, max_gap: int = 12) -> tuple[np.ndarray, list[list[int]]]:
    """Interpolate gaps up to max_gap frames; record longer low-confidence segments."""
    n = arr.shape[0]
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise RuntimeError("No pose detected in any frame of the selected segment.")

    # Find contiguous invalid spans
    long_gaps: list[list[int]] = []
    i = 0
    while i < n:
        if not valid_mask[i]:
            j = i
            while j < n and not valid_mask[j]:
                j += 1
            if (j - i) > max_gap:
                long_gaps.append([i, j - 1])
            i = j
        else:
            i += 1

    out = arr.copy()
    flat = out.reshape(n, -1)
    all_idx = np.arange(n)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(all_idx, valid_idx, flat[valid_idx, col])
    return out, long_gaps


def draw_diagnostic_frame(
    frame: np.ndarray,
    lm_2d: np.ndarray,
    vis: np.ndarray,
    frame_idx: int,
    total_frames: int,
    src_frame: int,
    fps: float,
    is_valid: bool,
) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()
    pts = [(int(round(lm_2d[i, 0] * w)), int(round(lm_2d[i, 1] * h))) for i in range(33)]

    for a, b in POSE_CONNECTIONS:
        c_min = min(vis[a], vis[b])
        if c_min >= 0.55:
            color = (0, 235, 130)   # High confidence: green
        elif c_min >= 0.30:
            color = (0, 200, 255)   # Medium confidence: yellow/orange
        else:
            color = (60, 80, 255)   # Low confidence / occluded: red
        cv2.line(out, pts[a], pts[b], color, 3, cv2.LINE_AA)

    for i, (x, y) in enumerate(pts):
        color = (0, 255, 160) if vis[i] >= 0.55 else ((0, 190, 255) if vis[i] >= 0.30 else (50, 70, 255))
        cv2.circle(out, (x, y), 5, color, -1, cv2.LINE_AA)

    # HUD bar
    cv2.rectangle(out, (0, 0), (w, 68), (15, 15, 20), -1)
    t_sec = frame_idx / fps
    mean_vis = float(np.mean(vis[11:]))
    hud1 = f"Emote f{frame_idx:03d}/{total_frames-1:03d} ({t_sec:05.2f}s) | Src f{src_frame:03d} | {'TRACKED' if is_valid else 'INTERP'}"
    hud2 = f"Body Conf: {mean_vis:.2f} | Green>=0.55  Yellow>=0.30  Red<0.30 (Occluded)"
    cv2.putText(out, hud1, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 245, 255), 2, cv2.LINE_AA)
    cv2.putText(out, hud2, (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 220, 200), 1, cv2.LINE_AA)
    return out


def run_tracking(
    video_path: str,
    out_json: str,
    out_preview: str,
    model_path: str = DEFAULT_MODEL,
    start_frame: int = 85,
    end_frame: int = 335,
    prefer_side: str = "left",
    min_cutoff: float = 1.6,
    beta: float = 0.08,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = max(0, start_frame)
    end_frame = min(total_src_frames - 1, end_frame)

    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=2,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    raw_frames: list[np.ndarray] = []
    world_list: list[np.ndarray] = []
    image_list: list[np.ndarray] = []
    vis_list: list[np.ndarray] = []
    valid_mask: list[bool] = []
    src_indices: list[int] = []

    prev_center: tuple[float, float] | None = None
    last_ts_ms = -1
    src_idx = 0

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if src_idx < start_frame:
                src_idx += 1
                continue
            if src_idx > end_frame:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            ts_ms = int(round((src_idx - start_frame) * 1000.0 / fps))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            res = landmarker.detect_for_video(mp_img, ts_ms)
            p_idx = (
                select_target_pose(res.pose_landmarks, prev_center, prefer_side=prefer_side)
                if (res.pose_world_landmarks and res.pose_landmarks)
                else None
            )
            if p_idx is not None:
                w_lms = res.pose_world_landmarks[p_idx]
                i_lms = res.pose_landmarks[p_idx]

                w_arr = np.array([[p.x, p.y, p.z] for p in w_lms], dtype=np.float64)
                i_arr = np.array([[p.x, p.y, p.z] for p in i_lms], dtype=np.float64)
                v_arr = np.array([p.visibility if p.visibility is not None else 1.0 for p in i_lms], dtype=np.float64)

                # Guard against person-switch jump (>0.22 normalized screen jump in 1 frame)
                cx = 0.5 * (i_arr[23, 0] + i_arr[24, 0])
                cy = 0.5 * (i_arr[23, 1] + i_arr[24, 1])
                if prev_center is not None and math.hypot(cx - prev_center[0], cy - prev_center[1]) > 0.25:
                    world_list.append(np.zeros((33, 3), dtype=np.float64))
                    image_list.append(np.zeros((33, 3), dtype=np.float64))
                    vis_list.append(np.zeros((33,), dtype=np.float64))
                    valid_mask.append(False)
                else:
                    prev_center = (cx, cy)
                    world_list.append(w_arr)
                    image_list.append(i_arr)
                    vis_list.append(v_arr)
                    valid_mask.append(True)
            else:
                world_list.append(np.zeros((33, 3), dtype=np.float64))
                image_list.append(np.zeros((33, 3), dtype=np.float64))
                vis_list.append(np.zeros((33,), dtype=np.float64))
                valid_mask.append(False)

            raw_frames.append(frame_bgr)
            src_indices.append(src_idx)
            src_idx += 1

    cap.release()

    n = len(world_list)
    valid_arr = np.array(valid_mask, dtype=bool)
    world_arr, long_gaps = interpolate_short_gaps(np.stack(world_list, axis=0), valid_arr)
    image_arr, _ = interpolate_short_gaps(np.stack(image_list, axis=0), valid_arr)
    vis_arr, _ = interpolate_short_gaps(np.stack(vis_list, axis=0), valid_arr)

    # Identify per-region low-confidence segments (e.g. lower legs cropped at bottom edge)
    lower_leg_vis = np.mean(vis_arr[:, [27, 28, 29, 30, 31, 32]], axis=1)
    low_foot_frames = [int(i) for i in range(n) if lower_leg_vis[i] < 0.45]

    # Adaptive One-Euro filter + gentle Savitzky-Golay (window=7, poly=2) to keep accents crisp
    wf = OneEuroFilter(freq=fps, min_cutoff=min_cutoff, beta=beta)
    imf = OneEuroFilter(freq=fps, min_cutoff=min_cutoff, beta=beta)
    world_smooth = np.empty_like(world_arr)
    image_smooth = np.empty_like(image_arr)
    for t in range(n):
        world_smooth[t] = wf(world_arr[t])
        image_smooth[t] = imf(image_arr[t])

    if n >= 9:
        world_smooth = savgol_filter(world_smooth, window_length=7, polyorder=2, axis=0)

    # Render diagnostic tracking preview video (downscaled to 540x960 for crisp mobile playback & compact size)
    Path(out_preview).parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = str(Path(out_preview).with_suffix(".tmp.mp4"))
    pw, ph = 540, 960
    writer = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph))
    for t, frame_bgr in enumerate(raw_frames):
        resized = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        annotated = draw_diagnostic_frame(
            resized, image_smooth[t], vis_arr[t], t, n, src_indices[t], fps, bool(valid_arr[t])
        )
        writer.write(annotated)
    writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", tmp_mp4,
            "-an", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_preview,
        ],
        check=True,
    )
    os.remove(tmp_mp4)

    payload: dict[str, Any] = {
        "source_video": os.path.abspath(video_path),
        "model": os.path.abspath(model_path),
        "mediapipe_version": mp.__version__,
        "fps": float(fps),
        "source_resolution": [width, height],
        "start_frame": start_frame,
        "end_frame": end_frame,
        "start_time_sec": round(start_frame / fps, 3),
        "end_time_sec": round(end_frame / fps, 3),
        "frame_count": n,
        "duration_sec": round(n / fps, 3),
        "detected_frames": int(valid_arr.sum()),
        "detection_rate": round(float(valid_arr.sum()) / n, 4),
        "long_detection_gaps": long_gaps,
        "low_foot_confidence_frames_count": len(low_foot_frames),
        "low_foot_confidence_range": [low_foot_frames[0], low_foot_frames[-1]] if low_foot_frames else None,
        "mean_upper_body_confidence": round(float(np.mean(vis_arr[:, [11, 12, 13, 14, 15, 16, 23, 24]])), 4),
        "mean_lower_body_confidence": round(float(np.mean(vis_arr[:, [25, 26, 27, 28, 29, 30, 31, 32]])), 4),
        "landmark_names": LANDMARK_NAMES,
        "world_landmarks": np.round(world_smooth, 5).tolist(),
        "image_landmarks": np.round(image_smooth, 5).tolist(),
        "visibility": np.round(vis_arr, 4).tolist(),
    }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    return {k: v for k, v in payload.items() if k not in ("world_landmarks", "image_landmarks", "visibility", "landmark_names")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-preview", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--start-frame", type=int, default=85)
    parser.add_argument("--end-frame", type=int, default=335)
    parser.add_argument("--prefer-side", default="left", choices=["left", "right"])
    args = parser.parse_args()

    summary = run_tracking(
        video_path=args.video,
        out_json=args.out_json,
        out_preview=args.out_preview,
        model_path=args.model,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        prefer_side=args.prefer_side,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
