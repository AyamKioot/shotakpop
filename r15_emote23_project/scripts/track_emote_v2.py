#!/usr/bin/env python3
"""
Cycle 1 Upgraded 3D Motion Tracker for Roblox R15 Emote Pipeline.
Improvements over baseline track_emote.py:
1. Two-pass foreground-dancer ROI tracking:
   - Pass 1 detects both people (num_poses=2) to isolate the primary foreground
     dancer's exact bounding box AND the secondary background dancer's torso X,
     computing a smooth, tight ROI crop that excludes the background dancer.
   - Pass 2 runs MediaPipe PoseLandmarker (heavy, num_poses=1) on the cropped,
     square-padded primary-dancer ROI (~2x higher effective pixel resolution,
     eliminating background-dancer arm hijacking in f210-f257).
2. Multi-frame outlier & hijack guard:
   - Detects sudden per-joint spikes or low-confidence hijack jumps (e.g. wrist
     pulled toward background person), interpolates short gaps cleanly, and
     explicitly records `reconstructed_mask` (never labeling estimated data as
     direct observation).
3. Confidence- and velocity-adaptive One-Euro smoothing + crisp zero-phase
   Savitzky-Golay (window=5, poly=2) that removes jitter without smearing sharp
   dance accents.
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


class AdaptiveOneEuro:
    """Confidence- and velocity-adaptive One-Euro filter per landmark."""

    def __init__(self, freq: float, base_min_cutoff: float = 2.0, base_beta: float = 0.12, d_cutoff: float = 1.2):
        self.freq = max(freq, 1.0)
        self.base_min_cutoff = base_min_cutoff
        self.base_beta = base_beta
        self.d_cutoff = d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 0.1))
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, conf: np.ndarray) -> np.ndarray:
        dt = 1.0 / self.freq
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x.copy()

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        # Scale cutoff smoothly by confidence [0.35..1.15] so high-conf accents stay crisp
        c_scale = (0.35 + 0.80 * np.clip(conf, 0.0, 1.0))[:, None]
        cutoff = self.base_min_cutoff * c_scale + (self.base_beta * c_scale) * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


def select_foreground_and_secondary(pose_landmarks_list, prev_fg_center, prefer_side="left"):
    """Identify primary foreground dancer index and optional secondary dancer x-bound."""
    best_idx = None
    best_score = float("inf")
    centers = []
    for idx, lms in enumerate(pose_landmarks_list):
        cx = 0.5 * (lms[23].x + lms[24].x)
        cy = 0.5 * (lms[23].y + lms[24].y)
        sh_y = 0.5 * (lms[11].y + lms[12].y)
        torso_h = max(0.05, abs(cy - sh_y))
        centers.append((idx, cx, cy, torso_h))

    for idx, cx, cy, torso_h in centers:
        if prefer_side == "left" and cx > 0.65:
            continue
        if prefer_side == "right" and cx < 0.35:
            continue
        if prev_fg_center is not None:
            dist = math.hypot(cx - prev_fg_center[0], cy - prev_fg_center[1])
            score = dist - 0.65 * torso_h
        else:
            side_pen = cx if prefer_side == "left" else (1.0 - cx)
            score = side_pen - 0.90 * torso_h
        if score < best_score:
            best_score = score
            best_idx = idx

    sec_x = None
    if best_idx is not None:
        for idx, cx, cy, torso_h in centers:
            if idx != best_idx:
                # Secondary dancer's inner edge (right shoulder of person on right)
                lms = pose_landmarks_list[idx]
                sec_x = min(lms[12].x, lms[24].x, cx)
                break
    return best_idx, sec_x


def compute_smooth_rois(raw_frames: list[np.ndarray], model_path: str, fps: float, prefer_side: str = "left"):
    """Pass 1: Track primary dancer's smooth bounding ROI and secondary dancer exclusion boundary."""
    n = len(raw_frames)
    h, w = raw_frames[0].shape[:2]
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=2,
        min_pose_detection_confidence=0.30,
        min_pose_presence_confidence=0.30,
        min_tracking_confidence=0.30,
    )

    boxes = np.zeros((n, 4), dtype=np.float64)  # x0, y0, x1, y1 in normalized coords
    sec_xs = np.full((n,), 0.85, dtype=np.float64)
    valid = np.zeros((n,), dtype=bool)
    prev_center = None
    last_ts = -1

    with mp_vision.PoseLandmarker.create_from_options(options) as lm:
        for t, frame_bgr in enumerate(raw_frames):
            # Downscale for fast Pass 1 ROI estimation
            small = cv2.resize(frame_bgr, (540, 960), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(last_ts + 1, int(round(t * 1000.0 / fps)))
            last_ts = ts
            res = lm.detect_for_video(mp_img, ts)

            if res.pose_landmarks:
                fg_idx, sx = select_foreground_and_secondary(res.pose_landmarks, prev_center, prefer_side)
                if fg_idx is not None:
                    pts = res.pose_landmarks[fg_idx]
                    cx = 0.5 * (pts[23].x + pts[24].x)
                    cy = 0.5 * (pts[23].y + pts[24].y)
                    if prev_center is None or math.hypot(cx - prev_center[0], cy - prev_center[1]) < 0.24:
                        prev_center = (cx, cy)
                        # Bounding box from torso/head/arms (reliable indices 0, 11..16, 23..28)
                        vis_xs = [pts[i].x for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
                                  if (pts[i].visibility or 0.0) > 0.25]
                        vis_ys = [pts[i].y for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
                                  if (pts[i].visibility or 0.0) > 0.25]
                        sh_w = max(0.10, abs(pts[11].x - pts[12].x))
                        torso_h = max(0.14, abs(cy - 0.5 * (pts[11].y + pts[12].y)))
                        x0 = max(0.0, min(vis_xs) - 0.45 * sh_w)
                        x1 = min(1.0, max(vis_xs) + 0.45 * sh_w)
                        y0 = max(0.0, min(vis_ys) - 0.35 * torso_h)
                        y1 = min(1.0, max(vis_ys) + 0.30 * torso_h)

                        # Crucial: prevent ROI right edge from swallowing the second dancer's torso/arms!
                        # When secondary dancer is detected nearby (especially in close-up t > 165),
                        # cap x1 safely between foreground left-shoulder/elbow and secondary dancer torso.
                        if sx is not None and prefer_side == "left":
                            sec_xs[t] = sx
                            fg_l_sh = pts[11].x
                            # Allow arm spread earlier in dance, tighten when close-up (torso_h > 0.22)
                            if torso_h > 0.21:
                                safe_max_x1 = max(fg_l_sh + 0.95 * sh_w, sx - 0.01)
                                x1 = min(x1, min(0.76, safe_max_x1))
                            else:
                                safe_max_x1 = max(fg_l_sh + 1.35 * sh_w, sx + 0.02)
                                x1 = min(x1, safe_max_x1)

                        boxes[t] = [x0, y0, max(x0 + 0.20, x1), max(y0 + 0.30, y1)]
                        valid[t] = True

    valid_idx = np.where(valid)[0]
    if len(valid_idx) == 0:
        raise RuntimeError("Pass 1 ROI detector failed to find primary dancer.")
    all_idx = np.arange(n)
    for k in range(4):
        boxes[:, k] = np.interp(all_idx, valid_idx, boxes[valid_idx, k])
    # Heavy smoothing on ROI box so crop window moves smoothly like a steady camera pan
    win = min(21, n if n % 2 == 1 else n - 1)
    if win >= 5:
        boxes = savgol_filter(boxes, window_length=win, polyorder=2, axis=0)
    boxes[:, 0] = np.clip(boxes[:, 0], 0.0, 0.70)
    boxes[:, 1] = np.clip(boxes[:, 1], 0.0, 0.60)
    boxes[:, 2] = np.clip(boxes[:, 2], boxes[:, 0] + 0.22, 1.0)
    boxes[:, 3] = np.clip(boxes[:, 3], boxes[:, 1] + 0.35, 1.0)
    return boxes


def crop_with_pad(frame_bgr: np.ndarray, box_norm: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop frame to ROI pixel coordinates and return crop + (px0, py0, cw, ch)."""
    h, w = frame_bgr.shape[:2]
    px0 = int(round(box_norm[0] * w))
    py0 = int(round(box_norm[1] * h))
    px1 = int(round(box_norm[2] * w))
    py1 = int(round(box_norm[3] * h))
    px0 = max(0, min(w - 64, px0))
    py0 = max(0, min(h - 64, py0))
    px1 = max(px0 + 64, min(w, px1))
    py1 = max(py0 + 64, min(h, py1))
    crop = frame_bgr[py0:py1, px0:px1]
    return crop, (px0, py0, px1 - px0, py1 - py0)


def reject_and_interpolate_outliers(
    world_arr: np.ndarray,
    image_arr: np.ndarray,
    vis_arr: np.ndarray,
    frame_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-landmark multi-frame outlier rejection & gap interpolation.
    Returns cleaned (world, image, vis, reconstructed_mask[N, 33]).
    """
    n = world_arr.shape[0]
    recon_mask = np.zeros((n, 33), dtype=bool)
    good = np.broadcast_to(frame_valid[:, None], (n, 33)).copy()

    # Step 1: Reject isolated 1-3 frame spikes where a landmark teleports suddenly
    # (> 0.16m in 3D or > 0.085 in 2D) relative to rolling median of nearby valid frames
    for j in range(33):
        v_idx = np.where(good[:, j])[0]
        if len(v_idx) < 5:
            continue
        for k in range(1, len(v_idx) - 1):
            t = v_idx[k]
            t_prev = v_idx[max(0, k - 2)]
            t_next = v_idx[min(len(v_idx) - 1, k + 2)]
            if t_next - t_prev > 10:
                continue
            mid_2d = 0.5 * (image_arr[t_prev, j, :2] + image_arr[t_next, j, :2])
            mid_3d = 0.5 * (world_arr[t_prev, j] + world_arr[t_next, j])
            dev_2d = float(np.linalg.norm(image_arr[t, j, :2] - mid_2d))
            dev_3d = float(np.linalg.norm(world_arr[t, j] - mid_3d))
            # Tighter threshold when confidence is shaky
            thr_2d = 0.055 if vis_arr[t, j] < 0.55 else 0.095
            thr_3d = 0.14 if vis_arr[t, j] < 0.55 else 0.24
            if dev_2d > thr_2d or dev_3d > thr_3d:
                good[t, j] = False

    # Step 2: Check for left/right arm hijack at close-up (t >= 180):
    # During f180-f257 the dancer has both hands up near head/ears; if left wrist/elbow
    # suddenly drops below shoulder OR shoots far right (> l_sh.x + 0.14) with low conf (<0.55),
    # mark it as occluded/reconstructed rather than letting background dancer hijack it.
    for t in range(min(n, 180), n):
        if good[t, 11] and good[t, 12]:
            sh_w = max(0.10, abs(image_arr[t, 11, 0] - image_arr[t, 12, 0]))
            l_sh_x = image_arr[t, 11, 0]
            l_sh_y = image_arr[t, 11, 1]
            # Left wrist (15) or left elbow (13) pulled far right into dancer #2
            for j in (15, 17, 19, 21):
                if vis_arr[t, j] < 0.55 and (image_arr[t, j, 0] > l_sh_x + 0.85 * sh_w or image_arr[t, j, 1] > l_sh_y + 0.08):
                    good[t, j] = False

    # Step 3: Interpolate missing/rejected entries per landmark along time
    w_out = world_arr.copy()
    i_out = image_arr.copy()
    v_out = vis_arr.copy()
    all_idx = np.arange(n)

    for j in range(33):
        v_idx = np.where(good[:, j])[0]
        if len(v_idx) == 0:
            v_idx = np.where(frame_valid)[0]
        recon_mask[:, j] = ~good[:, j]
        if len(v_idx) < n and len(v_idx) > 0:
            for c in range(3):
                w_out[:, j, c] = np.interp(all_idx, v_idx, world_arr[v_idx, j, c])
                i_out[:, j, c] = np.interp(all_idx, v_idx, image_arr[v_idx, j, c])
            v_out[:, j] = np.interp(all_idx, v_idx, vis_arr[v_idx, j])
            # Lower confidence explicitly on reconstructed entries
            v_out[recon_mask[:, j], j] *= 0.5

    # Also mark clearly occluded joints (vis < 0.30) as low-confidence/reconstructed
    recon_mask |= (v_out < 0.30)
    return w_out, i_out, v_out, recon_mask


def draw_diagnostic_frame(
    frame: np.ndarray,
    lm_2d: np.ndarray,
    vis: np.ndarray,
    roi_box: np.ndarray,
    frame_idx: int,
    total_frames: int,
    src_frame: int,
    fps: float,
    is_valid: bool,
) -> np.ndarray:
    h, w = frame.shape[:2]
    out = frame.copy()

    # Draw subtle ROI lock box
    rx0, ry0, rx1, ry1 = [int(round(v)) for v in (roi_box[0] * w, roi_box[1] * h, roi_box[2] * w, roi_box[3] * h)]
    cv2.rectangle(out, (rx0, ry0), (rx1, ry1), (180, 140, 40), 1, cv2.LINE_AA)

    pts = [(int(round(lm_2d[i, 0] * w)), int(round(lm_2d[i, 1] * h))) for i in range(33)]
    for a, b in POSE_CONNECTIONS:
        c_min = min(vis[a], vis[b])
        if c_min >= 0.55:
            color = (0, 235, 130)
        elif c_min >= 0.30:
            color = (0, 200, 255)
        else:
            color = (60, 80, 255)
        cv2.line(out, pts[a], pts[b], color, 3, cv2.LINE_AA)

    for i, (x, y) in enumerate(pts):
        color = (0, 255, 160) if vis[i] >= 0.55 else ((0, 190, 255) if vis[i] >= 0.30 else (50, 70, 255))
        cv2.circle(out, (x, y), 4, color, -1, cv2.LINE_AA)

    cv2.rectangle(out, (0, 0), (w, 64), (15, 15, 20), -1)
    t_sec = frame_idx / fps
    u_conf = float(np.mean(vis[[11, 12, 13, 14, 15, 16, 23, 24]]))
    l_conf = float(np.mean(vis[[25, 26, 27, 28]]))
    hud1 = f"ROI-Lock v2 | f{frame_idx:03d}/{total_frames-1:03d} ({t_sec:05.2f}s) | Src f{src_frame:03d} | {'TRACKED' if is_valid else 'INTERP'}"
    hud2 = f"Upper:{u_conf:.2f} Lower:{l_conf:.2f} | Green>=.55 Yellow>=.30 Red=Occluded"
    cv2.putText(out, hud1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(out, hud2, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 200), 1, cv2.LINE_AA)
    return out


def run_tracking_v2(
    video_path: str,
    out_json: str,
    out_preview: str,
    model_path: str = DEFAULT_MODEL,
    start_frame: int = 85,
    end_frame: int = 342,
    prefer_side: str = "left",
) -> dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = max(0, start_frame)
    end_frame = min(total_src - 1, end_frame)

    raw_frames: list[np.ndarray] = []
    src_indices: list[int] = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if start_frame <= idx <= end_frame:
            raw_frames.append(fr)
            src_indices.append(idx)
        idx += 1
    cap.release()

    n = len(raw_frames)
    print(f"[Pass 1/2] Estimating smooth foreground-dancer ROI across {n} frames...")
    roi_boxes = compute_smooth_rois(raw_frames, model_path, fps, prefer_side=prefer_side)

    print(f"[Pass 2/2] Running high-res ROI-locked PoseLandmarker (heavy, num_poses=1)...")
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.30,
        min_pose_presence_confidence=0.30,
        min_tracking_confidence=0.30,
    )

    world_list = np.zeros((n, 33, 3), dtype=np.float64)
    image_list = np.zeros((n, 33, 3), dtype=np.float64)
    vis_list = np.zeros((n, 33), dtype=np.float64)
    valid_arr = np.zeros((n,), dtype=bool)
    last_ts = -1

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        for t, frame_bgr in enumerate(raw_frames):
            crop_bgr, (px0, py0, cw, ch) = crop_with_pad(frame_bgr, roi_boxes[t])
            # Pad crop to square (centered) to preserve exact aspect ratio in PoseLandmarker
            side = max(cw, ch)
            pad_l = (side - cw) // 2
            pad_t = (side - ch) // 2
            sq = np.zeros((side, side, 3), dtype=np.uint8)
            sq[pad_t:pad_t + ch, pad_l:pad_l + cw] = crop_bgr

            rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(last_ts + 1, int(round(t * 1000.0 / fps)))
            last_ts = ts

            res = landmarker.detect_for_video(mp_img, ts)
            if res.pose_world_landmarks and res.pose_landmarks:
                w_lms = res.pose_world_landmarks[0]
                i_lms = res.pose_landmarks[0]
                world_list[t] = [[p.x, p.y, p.z] for p in w_lms]
                # Map square-padded ROI coords back to full-frame normalized [0..1]
                mapped_i = []
                for p in i_lms:
                    fx = (px0 + (p.x * side - pad_l)) / width
                    fy = (py0 + (p.y * side - pad_t)) / height
                    mapped_i.append([fx, fy, p.z * (side / width)])
                image_list[t] = mapped_i
                vis_list[t] = [p.visibility if p.visibility is not None else 1.0 for p in i_lms]
                valid_arr[t] = True

    detected_frames = int(valid_arr.sum())
    w_clean, i_clean, v_clean, recon_mask = reject_and_interpolate_outliers(
        world_list, image_list, vis_list, valid_arr
    )

    # Adaptive confidence- & velocity-aware One-Euro smoothing
    wf = AdaptiveOneEuro(freq=fps, base_min_cutoff=2.2, base_beta=0.14)
    imf = AdaptiveOneEuro(freq=fps, base_min_cutoff=2.2, base_beta=0.14)
    w_smooth = np.empty_like(w_clean)
    i_smooth = np.empty_like(i_clean)
    for t in range(n):
        w_smooth[t] = wf(w_clean[t], v_clean[t])
        i_smooth[t] = imf(i_clean[t], v_clean[t])

    # Crisp zero-phase Savitzky-Golay (window=5, poly=2) — keeps sharp hits intact
    if n >= 7:
        w_smooth = savgol_filter(w_smooth, window_length=5, polyorder=2, axis=0)

    # Render diagnostic tracking preview video (no audio)
    Path(out_preview).parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = str(Path(out_preview).with_suffix(".tmp.mp4"))
    pw, ph = 540, 960
    writer = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph))
    for t, frame_bgr in enumerate(raw_frames):
        resized = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        annotated = draw_diagnostic_frame(
            resized, i_smooth[t], v_clean[t], roi_boxes[t], t, n, src_indices[t], fps, bool(valid_arr[t])
        )
        writer.write(annotated)
    writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", tmp_mp4, "-an",
            "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_preview,
        ],
        check=True,
    )
    os.remove(tmp_mp4)

    lower_leg_vis = np.mean(v_clean[:, [27, 28, 29, 30, 31, 32]], axis=1)
    low_foot_frames = [int(i) for i in range(n) if lower_leg_vis[i] < 0.45]

    payload: dict[str, Any] = {
        "tracker_version": "v2_roi_locked_heavy",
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
        "detected_frames": detected_frames,
        "detection_rate": round(detected_frames / n, 4),
        "low_foot_confidence_frames_count": len(low_foot_frames),
        "low_foot_confidence_range": [low_foot_frames[0], low_foot_frames[-1]] if low_foot_frames else None,
        "mean_upper_body_confidence": round(float(np.mean(v_clean[:, [11, 12, 13, 14, 15, 16, 23, 24]])), 4),
        "mean_lower_body_confidence_visible_f0_155": round(float(np.mean(v_clean[:min(156, n), [25, 26, 27, 28]])), 4),
        "mean_lower_body_confidence_occluded_f156_end": round(float(np.mean(v_clean[min(156, n):n, [25, 26, 27, 28]])), 4),
        "reconstructed_joint_entries_pct": round(float(recon_mask[:, [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]].mean() * 100.0), 2),
        "landmark_names": LANDMARK_NAMES,
        "roi_boxes": np.round(roi_boxes, 4).tolist(),
        "world_landmarks": np.round(w_smooth, 5).tolist(),
        "image_landmarks": np.round(i_smooth, 5).tolist(),
        "visibility": np.round(v_clean, 4).tolist(),
        "reconstructed_mask": recon_mask.astype(int).tolist(),
    }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    return {k: v for k, v in payload.items() if k not in ("world_landmarks", "image_landmarks", "visibility", "landmark_names", "roi_boxes", "reconstructed_mask")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-preview", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--start-frame", type=int, default=85)
    p.add_argument("--end-frame", type=int, default=342)
    p.add_argument("--prefer-side", default="left", choices=["left", "right"])
    args = p.parse_args()
    summary = run_tracking_v2(args.video, args.out_json, args.out_preview, args.model, args.start_frame, args.end_frame, args.prefer_side)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
