#!/usr/bin/env python3
"""
Multi-Person Identity-Aware 3D Motion Tracker for Roblox R15 Emote #23.

Target: Person A ONLY — woman in horizontal black-white striped shirt, black cap,
black sunglasses, pants with number 23, striped socks. Ignores security (right),
man in black (left), and people behind (tracks them solely to distinguish identity
and flag occlusions without landmark hijacking).

Pipeline:
  Pass 1: Multi-person PoseLandmarker (num_poses=5) + appearance/kinematic identity
          tracker (upright-aligned horizontal-stripe torso texture score, dark cap &
          sunglasses score, HSV torso/leg template correlation, bbox IoU & velocity
          prediction). Records other persons & occlusion flags.
  Pass 2: Dynamic generous ROI crop around Person A (preserving raised arms, open
          legs, and jumps) with high-res PoseLandmarker heavy (num_poses=1) and
          Pass-1 identity consistency guard.
  Clean : Multi-frame spike/hijack rejection, anatomical bone-length priors,
          short-gap PCHIP interpolation ONLY (<= max_interp_gap), explicit per-frame
          per-landmark status ("detected" | "interpolated" | "reconstructed"),
          confidence/velocity-adaptive One-Euro + parabola-preserving SavGol (5,2).
  Physics: Camera motion separation (static background optical flow), bidirectional
          camera-warped floor line, pelvis elevation (torso-height units), per-foot
          contact states ("planted" | "stepping" | "airborne"), and jump phase
          segmentation via analyze_camera_jumps23.py.
  Outputs: output/motion_data.json, output/tracking_report.json,
          output/tracking_preview.mp4 (H.264 no audio), tracking/tracking_overlay_sheet.jpg.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

# Ensure sibling scripts are importable regardless of cwd
SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from analyze_camera_jumps23 import analyze_camera_and_jumps  # noqa: E402
from analyze_video23 import build_contact_sheet, probe_video  # noqa: E402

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

MAJOR_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
UPPER_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24]
LOWER_JOINTS = [25, 26, 27, 28, 29, 30, 31, 32]

# Hierarchical limb chains: (parent, child, descendant_group, sym_key)
LIMB_CHAINS = [
    (11, 13, [15, 17, 19, 21], "upper_arm"),
    (13, 15, [17, 19, 21], "forearm"),
    (12, 14, [16, 18, 20, 22], "upper_arm"),
    (14, 16, [18, 20, 22], "forearm"),
    (23, 25, [27, 29, 31], "thigh"),
    (25, 27, [29, 31], "shin"),
    (24, 26, [28, 30, 32], "thigh"),
    (26, 28, [30, 32], "shin"),
]


class AdaptiveOneEuro:
    """Confidence- and velocity-adaptive One-Euro filter per landmark."""

    def __init__(self, freq: float, base_min_cutoff: float = 2.2, base_beta: float = 0.16, d_cutoff: float = 1.4):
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

    def __call__(self, x: np.ndarray, conf: np.ndarray, dt: float | None = None) -> np.ndarray:
        dt_eff = (1.0 / self.freq) if (dt is None or dt <= 1e-4) else float(dt)
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x.copy()

        dx = (x - self.x_prev) / dt_eff
        a_d = self._alpha(self.d_cutoff, dt_eff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        c_scale = (0.35 + 0.85 * np.clip(conf, 0.0, 1.0))[:, None]
        cutoff = self.base_min_cutoff * c_scale + (self.base_beta * c_scale) * np.abs(dx_hat)
        a = self._alpha(cutoff, dt_eff)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def _bbox_overlap_ratio(target_box: list[float], other_box: list[float]) -> float:
    """Intersection area divided by target_box area."""
    ix1 = max(target_box[0], other_box[0])
    iy1 = max(target_box[1], other_box[1])
    ix2 = min(target_box[2], other_box[2])
    iy2 = min(target_box[3], other_box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_t = max(1e-6, (target_box[2] - target_box[0]) * (target_box[3] - target_box[1]))
    return float(inter / area_t)


def pose_to_bbox(lms_xy: np.ndarray, vis: np.ndarray) -> list[float]:
    """Compute tight normalized bounding box [x1, y1, x2, y2] around visible pose landmarks."""
    idxs = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    xs = [float(lms_xy[i, 0]) for i in idxs if vis[i] >= 0.25]
    ys = [float(lms_xy[i, 1]) for i in idxs if vis[i] >= 0.25]
    if not xs:
        xs = [float(lms_xy[i, 0]) for i in (11, 12, 23, 24)]
        ys = [float(lms_xy[i, 1]) for i in (11, 12, 23, 24)]

    sh_w = max(0.04, abs(float(lms_xy[11, 0] - lms_xy[12, 0])))
    hip_y = 0.5 * float(lms_xy[23, 1] + lms_xy[24, 1])
    sh_y = 0.5 * float(lms_xy[11, 1] + lms_xy[12, 1])
    torso_h = max(0.06, abs(hip_y - sh_y))

    x1 = max(0.0, min(xs) - 0.28 * sh_w)
    x2 = min(1.0, max(xs) + 0.28 * sh_w)
    y1 = max(0.0, min(ys) - 0.30 * torso_h)
    y2 = min(1.0, max(ys) + 0.14 * torso_h)
    return [round(x1, 5), round(y1, 5), round(max(x1 + 0.04, x2), 5), round(max(y1 + 0.08, y2), 5)]


def extract_upright_torso_patch(frame_bgr: np.ndarray, lms_xy: np.ndarray) -> np.ndarray | None:
    """
    Warp torso quadrilateral (shoulders 11/12, hips 23/24) into an upright 48x64 BGR patch
    so horizontal stripes stay horizontal even when Person A leans or tilts her torso.
    """
    h, w = frame_bgr.shape[:2]
    sh_l = np.array([lms_xy[11, 0] * w, lms_xy[11, 1] * h], dtype=np.float32)
    sh_r = np.array([lms_xy[12, 0] * w, lms_xy[12, 1] * h], dtype=np.float32)
    hp_l = np.array([lms_xy[23, 0] * w, lms_xy[23, 1] * h], dtype=np.float32)
    hp_r = np.array([lms_xy[24, 0] * w, lms_xy[24, 1] * h], dtype=np.float32)

    sh_mid = 0.5 * (sh_l + sh_r)
    hp_mid = 0.5 * (hp_l + hp_r)
    torso_h = float(np.linalg.norm(sh_mid - hp_mid))
    sh_w = float(np.linalg.norm(sh_l - sh_r))
    if torso_h < 14.0 or sh_w < 8.0:
        return None

    # Order left-in-image vs right-in-image consistently
    tl, tr = (sh_r, sh_l) if sh_r[0] <= sh_l[0] else (sh_l, sh_r)
    bl, br = (hp_r, hp_l) if hp_r[0] <= hp_l[0] else (hp_l, hp_r)

    # Shrink inward by 10% so background corridors don't bleed into stripe measurement
    center = 0.25 * (tl + tr + bl + br)
    src = np.array([
        center + 0.88 * (tl - center),
        center + 0.88 * (tr - center),
        center + 0.88 * (br - center),
        center + 0.88 * (bl - center),
    ], dtype=np.float32)
    dst = np.array([[0, 0], [47, 0], [47, 63], [0, 63]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    patch = cv2.warpPerspective(frame_bgr, M, (48, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return patch


def compute_appearance_signature(frame_bgr: np.ndarray, lms_xy: np.ndarray, vis: np.ndarray) -> dict[str, Any]:
    """
    Compute Person A visual appearance signature:
      - stripe_score    : achromatic black-white horizontal-stripe torso score [0..1]
                          (explicitly penalizes neon-yellow / high-chroma vests like security!)
      - yellow_vest_frac: fraction of bright neon-yellow/green reflective pixels on torso
      - socks_score     : black-white horizontal-striped socks signal on lower legs [0..1]
      - head_dark_score : dark cap & sunglasses region score [0..1]
      - torso_hist      : normalized HSV (H,V) histogram for temporal identity tracking
    """
    h, w = frame_bgr.shape[:2]
    stripe_score = 0.0
    yellow_vest_frac = 0.0
    socks_score = 0.0
    torso_hist: np.ndarray | None = None

    patch = extract_upright_torso_patch(frame_bgr, lms_xy)
    if patch is not None:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

        # 1. Vertical vs horizontal gradient anisotropy (horizontal stripes => strong |dy| >> |dx|)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mx = float(np.mean(np.abs(gx)))
        my = float(np.mean(np.abs(gy)))
        aniso_raw = my / (mx + my + 1e-5)
        aniso = float(np.clip((aniso_raw - 0.48) / 0.28, 0.0, 1.0))

        # 2. TRUE achromatic black-and-white balance on BOTH left and right torso halves
        #    (rejects half-PersonA/half-bystander chimera poses AND solid jackets next to bright walls!)
        hue = hsv[:, :, 0].astype(np.float32)
        sat = hsv[:, :, 1].astype(np.float32)
        val = hsv[:, :, 2].astype(np.float32)
        dark_l = float(np.mean(val[:, :24] < 95.0))
        white_l = float(np.mean((val[:, :24] > 135.0) & (sat[:, :24] < 68.0)))
        dark_r = float(np.mean(val[:, 24:] < 95.0))
        white_r = float(np.mean((val[:, 24:] > 135.0) & (sat[:, 24:] < 68.0)))
        bw_l = float(np.clip(min(dark_l, white_l) / 0.18, 0.0, 1.0))
        bw_r = float(np.clip(min(dark_r, white_r) / 0.18, 0.0, 1.0))
        bw_bal = float(min(bw_l, bw_r) * 0.75 + 0.25 * 0.5 * (bw_l + bw_r))

        # Explicit neon-yellow / reflective safety vest detector (Hue ~16..58 in OpenCV 0..180, high S & V)
        yellow_vest_frac = float(np.mean((hue >= 16.0) & (hue <= 58.0) & (sat > 85.0) & (val > 95.0)))
        colored_frac = float(np.mean((sat > 95.0) & (val > 95.0)))

        p10, p90 = float(np.percentile(val, 10)), float(np.percentile(val, 90))
        contrast = float(np.clip((p90 - p10 - 45.0) / 95.0, 0.0, 1.0))

        # 3. Low saturation (black/white achromatic shirt)
        achrom = float(np.clip((80.0 - float(np.mean(sat))) / 55.0, 0.0, 1.0)) * float(np.clip(1.0 - 4.0 * colored_frac, 0.0, 1.0))

        # 4. Vertical periodic frequency energy & alternating black-white transition count
        band_ratios = []
        trans_counts = []
        for c0, c1 in ((6, 18), (18, 30), (30, 42)):
            prof = np.mean(gray[:, c0:c1], axis=1)
            prof_zm = prof - np.mean(prof)
            if float(np.std(prof_zm)) > 4.0:
                spec = np.abs(np.fft.rfft(prof_zm)) ** 2
                total_e = float(np.sum(spec[1:])) + 1e-6
                band_e = float(np.sum(spec[4:19]))
                band_ratios.append(band_e / total_e)
                # Count strong vertical dark<->light crossings (>= 20 intensity swing around midpoint)
                mid = 0.5 * (float(np.percentile(prof, 15)) + float(np.percentile(prof, 85)))
                hi_s = prof > (mid + 12.0)
                lo_s = prof < (mid - 12.0)
                state = 0
                crossings = 0
                for k_row in range(len(prof)):
                    if hi_s[k_row] and state != 1:
                        if state == -1:
                            crossings += 1
                        state = 1
                    elif lo_s[k_row] and state != -1:
                        if state == 1:
                            crossings += 1
                        state = -1
                trans_counts.append(crossings)
        period_raw = float(np.mean(band_ratios)) if band_ratios else 0.0
        period = float(np.clip((period_raw - 0.22) / 0.42, 0.0, 1.0))
        min_cross = float(min(trans_counts)) if trans_counts else 0.0
        trans_score = float(np.clip((min_cross - 2.0) / 5.0, 0.0, 1.0))

        raw_stripe = 0.24 * aniso + 0.30 * bw_bal + 0.10 * contrast + 0.10 * achrom + 0.10 * period + 0.16 * trans_score
        # Require at least some real white+black on BOTH halves & transitions (solid jackets collapse to ~0)
        bw_gate = float(np.clip(bw_bal / 0.35, 0.0, 1.0)) * float(np.clip(min_cross / 3.0, 0.0, 1.0))
        vest_penalty = float(np.clip(1.0 - 7.5 * yellow_vest_frac, 0.0, 1.0))
        stripe_score = float(np.clip(raw_stripe * (0.25 + 0.75 * bw_gate) * vest_penalty, 0.0, 1.0))

        hist = cv2.calcHist([hsv], [0, 2], None, [12, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        torso_hist = hist.astype(np.float32)

    # Striped socks signature on shins (knee 25/26 -> ankle 27/28): MUST have horizontal stripe
    # vertical-gradient dominance (gy > gx), so black pants beside white floor tiles score 0!
    shin_scores = []
    for kn_i, ak_i in ((25, 27), (26, 28)):
        if vis[kn_i] >= 0.30 and vis[ak_i] >= 0.30:
            mx_s = 0.5 * (lms_xy[kn_i, 0] + lms_xy[ak_i, 0]) * w
            x0 = max(0, int(round(mx_s - 0.011 * w)))
            x1 = min(w, int(round(mx_s + 0.011 * w)))
            y0 = max(0, int(round(min(lms_xy[kn_i, 1], lms_xy[ak_i, 1]) * h)))
            y1 = min(h, int(round(max(lms_xy[kn_i, 1], lms_xy[ak_i, 1]) * h)))
            if x1 - x0 >= 6 and y1 - y0 >= 14:
                scrop = frame_bgr[y0:y1, x0:x1]
                sgray = cv2.cvtColor(scrop, cv2.COLOR_BGR2GRAY).astype(np.float32)
                sgx = float(np.mean(np.abs(cv2.Sobel(sgray, cv2.CV_32F, 1, 0, ksize=3))))
                sgy = float(np.mean(np.abs(cv2.Sobel(sgray, cv2.CV_32F, 0, 1, ksize=3))))
                s_aniso = float(np.clip((sgy / (sgx + sgy + 1e-5) - 0.48) / 0.25, 0.0, 1.0))
                shsv = cv2.cvtColor(scrop, cv2.COLOR_BGR2HSV)
                sval = shsv[:, :, 2].astype(np.float32)
                ssat = shsv[:, :, 1].astype(np.float32)
                s_dark = float(np.mean(sval < 95.0))
                s_white = float(np.mean((sval > 135.0) & (ssat < 65.0)))
                s_bw = float(np.clip(min(s_dark, s_white) / 0.16, 0.0, 1.0))
                shin_scores.append(s_bw * s_aniso)
    if shin_scores:
        socks_score = float(np.mean(shin_scores))

    # Dark cap + sunglasses score around head landmarks
    head_dark_score = 0.0
    if vis[0] >= 0.20:
        nose_x, nose_y = float(lms_xy[0, 0] * w), float(lms_xy[0, 1] * h)
        sh_y = 0.5 * float(lms_xy[11, 1] + lms_xy[12, 1]) * h
        hip_y = 0.5 * float(lms_xy[23, 1] + lms_xy[24, 1]) * h
        th = max(20.0, abs(hip_y - sh_y))
        hw = int(round(0.24 * th))
        x0 = max(0, int(round(nose_x - hw)))
        x1 = min(w, int(round(nose_x + hw)))
        y0 = max(0, int(round(nose_y - 0.34 * th)))
        y1 = min(h, int(round(nose_y + 0.05 * th)))
        if x1 - x0 >= 6 and y1 - y0 >= 6:
            head_crop = frame_bgr[y0:y1, x0:x1]
            hhsv = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)
            dark_mask = (hhsv[:, :, 2] < 95) & (hhsv[:, :, 1] < 130)
            head_dark_score = float(np.clip(float(np.mean(dark_mask)) / 0.55, 0.0, 1.0))

    return {
        "stripe_score": round(stripe_score, 4),
        "yellow_vest_frac": round(yellow_vest_frac, 4),
        "socks_score": round(socks_score, 4),
        "head_dark_score": round(head_dark_score, 4),
        "torso_hist": torso_hist,
    }


def _hist_similarity(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
    if h1 is None or h2 is None:
        return 0.5
    # Bhattacharyya distance in [0, 1] -> similarity 1 - d
    d = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
    return float(np.clip(1.0 - d, 0.0, 1.0))


def _pass1_multi_person_identity(
    raw_frames: list[np.ndarray],
    timestamps_sec: list[float],
    model_path: str,
    num_poses: int = 5,
    pass1_mode: str = "image",
    seed_center: tuple[float, float] | None = None,
    seed_box: list[float] | None = None,
    min_id_score: float = 0.36,
) -> dict[str, Any]:
    """
    Pass 1: Detect up to `num_poses` people per frame, persistently lock onto Person A
    via achromatic black-white horizontal-stripe torso + striped socks + dark cap/sunglasses
    + HSV histogram + kinematic continuity, explicitly vetoing neon-yellow security vests.
    Uses a guided local crop probe whenever full-frame multi-pose misses Person A due to
    larger foreground dancers/security guards, while still recording all other detected
    persons for occlusion flagging.
    """
    n = len(raw_frames)
    full_h, full_w = raw_frames[0].shape[:2]
    scale_p1 = min(1.0, 960.0 / max(full_w, full_h, 1))
    p1_w = max(64, int(round(full_w * scale_p1)))
    p1_h = max(64, int(round(full_h * scale_p1)))

    running_mode = mp_vision.RunningMode.IMAGE if pass1_mode == "image" else mp_vision.RunningMode.VIDEO
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=running_mode,
        num_poses=num_poses,
        min_pose_detection_confidence=0.25,
        min_pose_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )
    probe_options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=2,
        min_pose_detection_confidence=0.22,
        min_pose_presence_confidence=0.22,
        min_tracking_confidence=0.22,
    )

    p1_world = np.zeros((n, 33, 3), dtype=np.float64)
    p1_image = np.zeros((n, 33, 3), dtype=np.float64)
    p1_vis = np.zeros((n, 33), dtype=np.float64)
    p1_valid = np.zeros(n, dtype=bool)
    person_a_bboxes = np.zeros((n, 4), dtype=np.float64)
    identity_scores = np.zeros(n, dtype=np.float64)
    stripe_scores = np.zeros(n, dtype=np.float64)
    head_dark_scores = np.zeros(n, dtype=np.float64)
    occlusion_flags = [False] * n
    other_persons_boxes: list[list[list[float]]] = [[] for _ in range(n)]
    other_persons_centers: list[list[tuple[float, float]]] = [[] for _ in range(n)]
    total_candidates_per_frame: list[int] = [0] * n
    guided_probe_used = 0

    prev_center: np.ndarray | None = None
    prev_vel = np.zeros(2, dtype=np.float64)
    prev_box: list[float] | None = None
    prev_torso_h: float | None = None
    template_hist: np.ndarray | None = None
    target_is_striped = False
    missed_streak = 0
    last_ts_ms = -1

    def _build_candidate(
        cid: int,
        frame_bgr: np.ndarray,
        im_arr: np.ndarray,
        w_arr: np.ndarray,
        v_arr: np.ndarray,
        from_probe: bool = False,
    ) -> dict[str, Any]:
        cx = 0.5 * float(im_arr[23, 0] + im_arr[24, 0])
        cy = 0.5 * float(im_arr[23, 1] + im_arr[24, 1])
        sh_y = 0.5 * float(im_arr[11, 1] + im_arr[12, 1])
        th = max(0.04, abs(cy - sh_y))
        bbox = pose_to_bbox(im_arr[:, :2], v_arr)
        sig = compute_appearance_signature(frame_bgr, im_arr[:, :2], v_arr)
        return {
            "idx": cid,
            "im": im_arr,
            "w": w_arr,
            "v": v_arr,
            "center": np.array([cx, cy], dtype=np.float64),
            "torso_h": th,
            "bbox": bbox,
            "sig": sig,
            "from_probe": from_probe,
        }

    def _score_candidates(cands: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, float]:
        best_c = None
        best_score = -1.0
        if not cands:
            return None, -1.0

        if prev_center is None:
            max_th = max(c["torso_h"] for c in cands)
            for c in cands:
                # Hard veto against neon-yellow reflective security vests
                if c["sig"]["yellow_vest_frac"] > 0.08:
                    continue
                fg_prom = c["torso_h"] / max(max_th, 1e-4)
                app = (
                    0.55 * c["sig"]["stripe_score"]
                    + 0.20 * c["sig"]["socks_score"]
                    + 0.15 * c["sig"]["head_dark_score"]
                    + 0.10 * fg_prom
                )
                if seed_box is not None:
                    iou = _bbox_iou(c["bbox"], seed_box)
                    scx = 0.5 * (seed_box[0] + seed_box[2])
                    scy = 0.5 * (seed_box[1] + seed_box[3])
                    d = float(np.linalg.norm(c["center"] - np.array([scx, scy]))) / max(c["torso_h"], 0.08)
                    if iou < 0.15 and d > 1.2:
                        continue
                    seed_s = 0.55 * iou + 0.45 * math.exp(-1.5 * d)
                    score = 0.60 * seed_s + 0.40 * app
                elif seed_center is not None:
                    d = float(np.linalg.norm(c["center"] - np.array(seed_center))) / max(c["torso_h"], 0.08)
                    if d > 1.5:
                        continue
                    seed_s = math.exp(-1.6 * d)
                    score = 0.60 * seed_s + 0.40 * app
                else:
                    center_prior = math.exp(-2.0 * ((c["center"][0] - 0.5) ** 2))
                    score = (
                        0.48 * c["sig"]["stripe_score"]
                        + 0.16 * c["sig"]["socks_score"]
                        + 0.14 * c["sig"]["head_dark_score"]
                        + 0.14 * fg_prom
                        + 0.08 * center_prior
                    )
                if score > best_score:
                    best_score = score
                    best_c = c
        else:
            pred_center = prev_center + np.clip(prev_vel, -0.05, 0.05) * min(missed_streak + 1, 2)
            ref_th = max(prev_torso_h or 0.12, 0.06)
            max_dist_gate = 1.65 if missed_streak < 5 else 3.5

            for c in cands:
                # Hard veto against neon-yellow reflective security vests
                if c["sig"]["yellow_vest_frac"] > 0.08:
                    continue
                # Hard appearance floor when target is confirmed horizontal-striped (prevents swapping
                # onto solid-black security guard on left, chimera poses, or solid-dark hoodie person!)
                if target_is_striped:
                    st_s = c["sig"]["stripe_score"]
                    sk_s = c["sig"]["socks_score"]
                    if not (st_s >= 0.45 or (st_s >= 0.32 and sk_s >= 0.35)):
                        continue
                dist_th = float(np.linalg.norm(c["center"] - pred_center)) / ref_th
                if dist_th > max_dist_gate:
                    continue
                iou = _bbox_iou(c["bbox"], prev_box) if prev_box is not None else 0.0
                scale_sim = min(c["torso_h"], ref_th) / max(c["torso_h"], ref_th, 1e-4)
                kin_score = 0.50 * math.exp(-1.45 * dist_th) + 0.30 * iou + 0.20 * scale_sim

                h_sim = _hist_similarity(c["sig"]["torso_hist"], template_hist)
                app_score = (
                    0.46 * c["sig"]["stripe_score"]
                    + 0.20 * c["sig"]["socks_score"]
                    + 0.08 * c["sig"]["head_dark_score"]
                    + 0.26 * h_sim
                )

                if missed_streak >= 5 and app_score < 0.48:
                    continue

                score = 0.58 * app_score + 0.42 * kin_score
                if score > best_score:
                    best_score = score
                    best_c = c
        return best_c, best_score

    with mp_vision.PoseLandmarker.create_from_options(options) as lm, \
            mp_vision.PoseLandmarker.create_from_options(probe_options) as lm_probe:
        for t, frame_bgr in enumerate(raw_frames):
            small = cv2.resize(frame_bgr, (p1_w, p1_h), interpolation=cv2.INTER_AREA) if (p1_w != full_w or p1_h != full_h) else frame_bgr
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            if pass1_mode == "image":
                res = lm.detect(mp_img)
            else:
                ts_ms = max(last_ts_ms + 1, int(round(timestamps_sec[t] * 1000.0)))
                last_ts_ms = ts_ms
                res = lm.detect_for_video(mp_img, ts_ms)

            n_cand = len(res.pose_landmarks) if res.pose_landmarks else 0
            candidates: list[dict[str, Any]] = []
            for idx in range(n_cand):
                i_lms = res.pose_landmarks[idx]
                w_lms = res.pose_world_landmarks[idx] if (res.pose_world_landmarks and idx < len(res.pose_world_landmarks)) else None
                im_arr = np.array([[p.x, p.y, p.z] for p in i_lms], dtype=np.float64)
                w_arr = np.array([[p.x, p.y, p.z] for p in w_lms], dtype=np.float64) if w_lms is not None else np.zeros((33, 3), dtype=np.float64)
                v_arr = np.array([p.visibility if p.visibility is not None else 1.0 for p in i_lms], dtype=np.float64)
                candidates.append(_build_candidate(idx, frame_bgr, im_arr, w_arr, v_arr, from_probe=False))

            best_c, best_score = _score_candidates(candidates)

            # Guided local Person A crop probe when full-frame multi-pose misses or matches weakly
            probe_ref_box: list[float] | None = None
            if prev_box is not None:
                dx_v = float(np.clip(prev_vel[0], -0.04, 0.04)) * min(missed_streak + 1, 2)
                dy_v = float(np.clip(prev_vel[1], -0.04, 0.04)) * min(missed_streak + 1, 2)
                bw = prev_box[2] - prev_box[0]
                bh = prev_box[3] - prev_box[1]
                pad_h_f = 0.14 if target_is_striped else 0.24
                probe_ref_box = [
                    max(0.0, prev_box[0] + dx_v - pad_h_f * bw),
                    max(0.0, prev_box[1] + dy_v - 0.18 * bh),
                    min(1.0, prev_box[2] + dx_v + pad_h_f * bw),
                    min(1.0, prev_box[3] + dy_v + 0.18 * bh),
                ]
            elif seed_box is not None:
                bw = seed_box[2] - seed_box[0]
                bh = seed_box[3] - seed_box[1]
                probe_ref_box = [
                    max(0.0, seed_box[0] - 0.14 * bw),
                    max(0.0, seed_box[1] - 0.12 * bh),
                    min(1.0, seed_box[2] + 0.14 * bw),
                    min(1.0, seed_box[3] + 0.12 * bh),
                ]

            need_probe = (
                best_c is None
                or best_score < 0.76
                or (target_is_striped and best_c["sig"]["stripe_score"] < 0.65)
            )
            if probe_ref_box is not None and need_probe:
                sq_p, (px0, py0, pad_l, pad_t, side) = crop_square_roi(frame_bgr, np.asarray(probe_ref_box, dtype=np.float64))
                rgb_p = cv2.cvtColor(sq_p, cv2.COLOR_BGR2RGB)
                res_p = lm_probe.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_p))
                if res_p.pose_landmarks and res_p.pose_world_landmarks:
                    for pidx in range(len(res_p.pose_landmarks)):
                        i_lms = res_p.pose_landmarks[pidx]
                        w_lms = res_p.pose_world_landmarks[pidx] if pidx < len(res_p.pose_world_landmarks) else None
                        mapped_i = np.array([
                            [
                                (px0 + (p.x * side - pad_l)) / full_w,
                                (py0 + (p.y * side - pad_t)) / full_h,
                                p.z * (side / full_w),
                            ]
                            for p in i_lms
                        ], dtype=np.float64)
                        mapped_w = np.array([[p.x, p.y, p.z] for p in w_lms], dtype=np.float64) if w_lms is not None else np.zeros((33, 3), dtype=np.float64)
                        mapped_v = np.array([p.visibility if p.visibility is not None else 1.0 for p in i_lms], dtype=np.float64)
                        candidates.append(_build_candidate(1000 + pidx, frame_bgr, mapped_i, mapped_w, mapped_v, from_probe=True))
                    best_c2, best_score2 = _score_candidates(candidates)
                    if best_c2 is not None and best_score2 > best_score:
                        best_c, best_score = best_c2, best_score2
                        if best_c["from_probe"]:
                            guided_probe_used += 1

            total_candidates_per_frame[t] = len(candidates)

            if best_c is not None and (prev_center is None or best_score >= min_id_score):
                if prev_center is None and best_c["sig"]["stripe_score"] >= 0.45:
                    target_is_striped = True
                p1_world[t] = best_c["w"]
                p1_image[t] = best_c["im"]
                p1_vis[t] = best_c["v"]
                p1_valid[t] = True
                person_a_bboxes[t] = best_c["bbox"]
                identity_scores[t] = float(np.clip(best_score, 0.0, 1.0))
                stripe_scores[t] = best_c["sig"]["stripe_score"]
                head_dark_scores[t] = best_c["sig"]["head_dark_score"]

                # Record other persons & detect occlusions (skip duplicates of Person A)
                occluded = False
                for c in candidates:
                    if c["idx"] == best_c["idx"]:
                        continue
                    iou_o = _bbox_iou(best_c["bbox"], c["bbox"])
                    if iou_o > 0.45 and c["sig"]["yellow_vest_frac"] < 0.08:
                        continue  # Same person detected in both full-frame & probe
                    other_persons_boxes[t].append(c["bbox"])
                    other_persons_centers[t].append((float(c["center"][0]), float(c["center"][1])))
                    ov_o = _bbox_overlap_ratio(best_c["bbox"], c["bbox"])
                    h_gap = max(0.0, max(best_c["bbox"][0] - c["bbox"][2], c["bbox"][0] - best_c["bbox"][2]))
                    v_ov = max(0.0, min(best_c["bbox"][3], c["bbox"][3]) - max(best_c["bbox"][1], c["bbox"][1]))
                    v_ratio = v_ov / max(1e-5, best_c["bbox"][3] - best_c["bbox"][1])
                    if iou_o > 0.04 or ov_o > 0.06 or (h_gap < 0.015 and v_ratio > 0.35):
                        occluded = True
                occlusion_flags[t] = occluded

                if prev_center is not None and missed_streak == 0:
                    prev_vel = 0.6 * prev_vel + 0.4 * (best_c["center"] - prev_center)
                else:
                    prev_vel = np.zeros(2, dtype=np.float64)
                prev_center = best_c["center"].copy()
                prev_box = list(best_c["bbox"])
                prev_torso_h = best_c["torso_h"]
                missed_streak = 0

                if best_c["sig"]["torso_hist"] is not None:
                    if template_hist is None:
                        template_hist = best_c["sig"]["torso_hist"].copy()
                    elif (not occluded) and best_score >= 0.62:
                        template_hist = 0.92 * template_hist + 0.08 * best_c["sig"]["torso_hist"]
                        cv2.normalize(template_hist, template_hist, alpha=1.0, norm_type=cv2.NORM_L1)
            else:
                missed_streak += 1
                for c in candidates:
                    if not c["from_probe"]:
                        other_persons_boxes[t].append(c["bbox"])
                        other_persons_centers[t].append((float(c["center"][0]), float(c["center"][1])))

    # Interpolate person_a_bboxes across rare missed Pass-1 frames
    valid_idx = np.where(p1_valid)[0]
    if len(valid_idx) == 0:
        raise RuntimeError("Pass 1 multi-person tracker failed to detect Person A on any frame.")
    all_idx = np.arange(n)
    for k in range(4):
        person_a_bboxes[:, k] = np.interp(all_idx, valid_idx, person_a_bboxes[valid_idx, k])

    print(f"  -> Pass 1 locked Person A on {int(p1_valid.sum())}/{n} frames (guided local probe used on {guided_probe_used} frames, striped_target={target_is_striped})")

    return {
        "world": p1_world,
        "image": p1_image,
        "vis": p1_vis,
        "valid": p1_valid,
        "person_a_bboxes": person_a_bboxes,
        "identity_scores": identity_scores,
        "stripe_scores": stripe_scores,
        "head_dark_scores": head_dark_scores,
        "occlusion_flags": occlusion_flags,
        "other_persons_boxes": other_persons_boxes,
        "other_persons_centers": other_persons_centers,
        "total_candidates_per_frame": total_candidates_per_frame,
        "target_is_striped": target_is_striped,
    }


def compute_dynamic_rois(
    p1: dict[str, Any],
) -> np.ndarray:
    """
    Build smooth dynamic ROI crop [x0, y0, x1, y1] around Person A with generous margins
    for raised arms, open legs, and jumps, excluding adjacent bystanders without
    ever clipping Person A's own extremities.
    """
    n = len(p1["valid"])
    raw_rois = np.zeros((n, 4), dtype=np.float64)
    ext_boxes = np.zeros((n, 4), dtype=np.float64)
    valid = p1["valid"]

    for t in range(n):
        if not valid[t]:
            continue
        im = p1["image"][t]
        vs = p1["vis"][t]
        idxs = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
        xs = [float(im[i, 0]) for i in idxs if vs[i] >= 0.22]
        ys = [float(im[i, 1]) for i in idxs if vs[i] >= 0.22]
        if not xs:
            xs = [float(im[11, 0]), float(im[12, 0]), float(im[23, 0]), float(im[24, 0])]
            ys = [float(im[11, 1]), float(im[12, 1]), float(im[23, 1]), float(im[24, 1])]

        cx = 0.5 * float(im[23, 0] + im[24, 0])
        cy = 0.5 * float(im[23, 1] + im[24, 1])
        sh_y = 0.5 * float(im[11, 1] + im[12, 1])
        th = max(0.08, abs(cy - sh_y))

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        # Hard extremity safety envelope around Person A's extremities
        ext_boxes[t] = [
            max(0.0, min_x - 0.16 * th),
            max(0.0, min_y - 0.24 * th),
            min(1.0, max_x + 0.16 * th),
            min(1.0, max_y + 0.18 * th),
        ]

        # Generous vertical margin for raised arms & jumps; balanced horizontal margin
        x0 = max(0.0, min_x - 0.62 * th)
        x1 = min(1.0, max_x + 0.62 * th)
        y0 = max(0.0, min_y - 0.68 * th)
        y1 = min(1.0, max_y + 0.38 * th)

        # Trim excess horizontal padding on sides where a bystander torso sits beside Person A
        for ob in p1["other_persons_boxes"][t]:
            ocx = 0.5 * (ob[0] + ob[2])
            if ocx > cx + 0.08:
                # Bystander on right: stop before bystander torso center while keeping Person A extremities intact
                x1 = min(x1, max(ext_boxes[t, 2] + 0.025, 0.5 * (max_x + ocx)))
            elif ocx < cx - 0.08:
                # Bystander on left: stop before bystander torso center while keeping Person A extremities intact
                x0 = max(x0, min(ext_boxes[t, 0] - 0.025, 0.5 * (min_x + ocx)))

        raw_rois[t] = [x0, y0, max(x0 + 0.20, x1), max(y0 + 0.28, y1)]

    v_idx = np.where(valid)[0]
    all_idx = np.arange(n)
    for k in range(4):
        raw_rois[:, k] = np.interp(all_idx, v_idx, raw_rois[v_idx, k])
        ext_boxes[:, k] = np.interp(all_idx, v_idx, ext_boxes[v_idx, k])

    # Smooth ROI window, then take outer union with hard extremity box so fast jumps/arm raises NEVER clip
    win = min(11, n if n % 2 == 1 else n - 1)
    rois = savgol_filter(raw_rois, window_length=win, polyorder=2, axis=0) if win >= 5 else raw_rois.copy()
    rois[:, 0] = np.clip(np.minimum(rois[:, 0], ext_boxes[:, 0]), 0.0, 0.75)
    rois[:, 1] = np.clip(np.minimum(rois[:, 1], ext_boxes[:, 1]), 0.0, 0.65)
    rois[:, 2] = np.clip(np.maximum(rois[:, 2], ext_boxes[:, 2]), rois[:, 0] + 0.20, 1.0)
    rois[:, 3] = np.clip(np.maximum(rois[:, 3], ext_boxes[:, 3]), rois[:, 1] + 0.28, 1.0)
    return rois


def crop_square_roi(frame_bgr: np.ndarray, box_norm: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int, int]]:
    """Crop frame to ROI and center-pad into a square image for aspect-accurate PoseLandmarker."""
    h, w = frame_bgr.shape[:2]
    px0 = max(0, min(w - 64, int(round(box_norm[0] * w))))
    py0 = max(0, min(h - 64, int(round(box_norm[1] * h))))
    px1 = max(px0 + 64, min(w, int(round(box_norm[2] * w))))
    py1 = max(py0 + 64, min(h, int(round(box_norm[3] * h))))
    cw, ch = px1 - px0, py1 - py0
    crop = frame_bgr[py0:py1, px0:px1]

    side = max(cw, ch)
    pad_l = (side - cw) // 2
    pad_t = (side - ch) // 2
    sq = np.zeros((side, side, 3), dtype=np.uint8)
    sq[pad_t:pad_t + ch, pad_l:pad_l + cw] = crop
    return sq, (px0, py0, pad_l, pad_t, side)


def clean_landmarks_with_status(
    world_arr: np.ndarray,
    image_arr: np.ndarray,
    vis_arr: np.ndarray,
    frame_valid: np.ndarray,
    occlusion_flags: list[bool],
    other_boxes: list[list[list[float]]],
    min_vis_detected: float = 0.45,
    max_interp_gap: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[str]], dict[str, Any]]:
    """
    Outlier rejection, hijack guard, anatomical bone-length priors, and short-gap PCHIP
    interpolation ONLY. Returns (world_clean, image_clean, vis_clean, landmark_status, stats).
    Every landmark entry is explicitly labeled "detected", "interpolated", or "reconstructed".
    """
    n = world_arr.shape[0]
    good = np.broadcast_to(frame_valid[:, None], (n, 33)).copy()
    good &= (vis_arr >= min_vis_detected)

    # 1. Multi-frame spike & other-person hijack rejection
    spikes_rejected = 0
    hijacks_rejected = 0
    for j in range(33):
        v_idx = np.where(good[:, j])[0]
        if len(v_idx) < 5:
            continue
        for k in range(1, len(v_idx) - 1):
            t = int(v_idx[k])
            lo = max(0, k - 2)
            hi = min(len(v_idx) - 1, k + 2)
            neigh = [int(v_idx[m]) for m in range(lo, hi + 1) if m != k and abs(int(v_idx[m]) - t) <= 6]
            if len(neigh) < 2:
                continue
            med_2d = np.median(image_arr[neigh, j, :2], axis=0)
            med_3d = np.median(world_arr[neigh, j], axis=0)
            dev_2d = float(np.linalg.norm(image_arr[t, j, :2] - med_2d))
            dev_3d = float(np.linalg.norm(world_arr[t, j] - med_3d))

            occ_tight = 0.70 if occlusion_flags[t] else 1.0
            base_2d = 0.060 if vis_arr[t, j] < 0.60 else 0.110
            base_3d = 0.15 if vis_arr[t, j] < 0.60 else 0.28
            if dev_2d > base_2d * occ_tight or dev_3d > base_3d * occ_tight:
                good[t, j] = False
                spikes_rejected += 1
                continue

            # Explicit other-person hijack check on distal joints during occlusion
            if occlusion_flags[t] and j in (13, 14, 15, 16, 25, 26, 27, 28) and vis_arr[t, j] < 0.65:
                px, py = float(image_arr[t, j, 0]), float(image_arr[t, j, 1])
                for ob in other_boxes[t]:
                    # Inner 60% of bystander box
                    bw, bh = ob[2] - ob[0], ob[3] - ob[1]
                    if (ob[0] + 0.2 * bw <= px <= ob[2] - 0.2 * bw) and (ob[1] + 0.15 * bh <= py <= ob[3] - 0.15 * bh):
                        if dev_2d > 0.045:
                            good[t, j] = False
                            hijacks_rejected += 1
                            break

    # 2. Compute canonical 3D bone lengths from high-confidence detected frames
    bone_samples: dict[str, list[float]] = {}
    for a, b, _, sym_key in LIMB_CHAINS:
        both_good = good[:, a] & good[:, b] & (vis_arr[:, a] >= 0.60) & (vis_arr[:, b] >= 0.60)
        if np.any(both_good):
            lens = np.linalg.norm(world_arr[both_good, b] - world_arr[both_good, a], axis=1)
            lens = lens[lens > 0.05]
            if len(lens) > 0:
                bone_samples.setdefault(sym_key, []).extend(lens.tolist())

    canon_len: dict[str, float] = {}
    for sym_key, vals in bone_samples.items():
        if vals:
            canon_len[sym_key] = float(np.median(vals))

    # Reject pre-interpolation extreme bone-length outliers on low-confidence distal joints
    bone_outliers_rejected = 0
    for a, b, _, sym_key in LIMB_CHAINS:
        l_ref = canon_len.get(sym_key)
        if not l_ref or l_ref < 0.05:
            continue
        for t in range(n):
            if good[t, a] and good[t, b]:
                cur_l = float(np.linalg.norm(world_arr[t, b] - world_arr[t, a]))
                if (cur_l < 0.58 * l_ref or cur_l > 1.48 * l_ref) and vis_arr[t, b] < 0.62:
                    good[t, b] = False
                    bone_outliers_rejected += 1

    # Raw bone-length CV before cleaning (for reporting)
    def _mean_bone_cv(w_seq: np.ndarray) -> float:
        cvs = []
        for a, b, _, _ in LIMB_CHAINS:
            lens = np.linalg.norm(w_seq[:, b] - w_seq[:, a], axis=1)
            m = float(np.mean(lens))
            if m > 1e-5:
                cvs.append(float(np.std(lens) / m * 100.0))
        return round(float(np.mean(cvs)) if cvs else 0.0, 2)

    raw_bone_cv = _mean_bone_cv(world_arr)

    # 3. Short-gap PCHIP interpolation ONLY (<= max_interp_gap); long/boundary gaps marked "reconstructed"
    w_out = world_arr.copy()
    i_out = image_arr.copy()
    v_out = vis_arr.copy()
    status = [["detected" if good[t, j] else "reconstructed" for j in range(33)] for t in range(n)]

    all_idx = np.arange(n, dtype=np.float64)
    for j in range(33):
        v_idx = np.where(good[:, j])[0]
        if len(v_idx) == 0:
            # Never confidently detected: keep raw/fallback data, explicitly mark ALL as reconstructed
            v_idx_fb = np.where(frame_valid)[0]
            if len(v_idx_fb) > 0 and len(v_idx_fb) < n:
                for c in range(3):
                    w_out[:, j, c] = np.interp(all_idx, v_idx_fb, world_arr[v_idx_fb, j, c])
                    i_out[:, j, c] = np.interp(all_idx, v_idx_fb, image_arr[v_idx_fb, j, c])
                v_out[:, j] = np.interp(all_idx, v_idx_fb, vis_arr[v_idx_fb, j]) * 0.45
            else:
                v_out[:, j] *= 0.45
            for t in range(n):
                status[t][j] = "reconstructed"
            continue

        # Identify contiguous missing runs
        t = 0
        while t < n:
            if good[t, j]:
                status[t][j] = "detected"
                t += 1
                continue
            r = t
            while r < n and not good[r, j]:
                r += 1
            gap_len = r - t
            bounded_both = (t > 0 and r < n)
            is_short_interp = bounded_both and (gap_len <= max_interp_gap)

            # Build interpolation curve using local detected anchors around the gap
            if bounded_both:
                if len(v_idx) >= 3:
                    # PCHIP preserves monotonicity and prevents cubic overshoot
                    for c in range(3):
                        pchip_w = PchipInterpolator(v_idx, world_arr[v_idx, j, c])
                        pchip_i = PchipInterpolator(v_idx, image_arr[v_idx, j, c])
                        w_out[t:r, j, c] = pchip_w(all_idx[t:r])
                        i_out[t:r, j, c] = pchip_i(all_idx[t:r])
                else:
                    for c in range(3):
                        w_out[t:r, j, c] = np.interp(all_idx[t:r], v_idx, world_arr[v_idx, j, c])
                        i_out[t:r, j, c] = np.interp(all_idx[t:r], v_idx, image_arr[v_idx, j, c])
                v_interp = np.interp(all_idx[t:r], v_idx, vis_arr[v_idx, j])
                v_out[t:r, j] = v_interp * (0.75 if is_short_interp else 0.40)
            else:
                # Boundary hold from nearest detected anchor (explicitly reconstructed)
                nearest = int(v_idx[0] if t == 0 else v_idx[-1])
                w_out[t:r, j] = world_arr[nearest, j]
                i_out[t:r, j] = image_arr[nearest, j]
                v_out[t:r, j] = np.minimum(vis_arr[t:r, j], 0.35) * 0.55

            lbl = "interpolated" if is_short_interp else "reconstructed"
            for k in range(t, r):
                status[k][j] = lbl
            t = r

    # 4. Anatomical bone-length consistency projection (clamps extreme residual distortions)
    bone_projections = 0
    for t in range(n):
        for a, b, descs, sym_key in LIMB_CHAINS:
            l_ref = canon_len.get(sym_key)
            if not l_ref or l_ref < 0.05:
                continue
            vec = w_out[t, b] - w_out[t, a]
            cur_l = float(np.linalg.norm(vec))
            if cur_l < 1e-5:
                continue
            lo_l = 0.76 * l_ref
            hi_l = 1.26 * l_ref
            if cur_l < lo_l or cur_l > hi_l:
                target_l = float(np.clip(cur_l, lo_l, hi_l))
                delta = (vec / cur_l) * (target_l - cur_l)
                w_out[t, b] += delta
                for d_idx in descs:
                    w_out[t, d_idx] += delta
                if abs(target_l - cur_l) > 0.15 * l_ref:
                    status[t][b] = "reconstructed"
                    bone_projections += 1

    clean_bone_cv = _mean_bone_cv(w_out)
    stats = {
        "spikes_rejected": spikes_rejected,
        "hijacks_rejected": hijacks_rejected,
        "bone_outliers_rejected": bone_outliers_rejected,
        "bone_length_projections": bone_projections,
        "canonical_bone_lengths_m": {k: round(v, 4) for k, v in canon_len.items()},
        "bone_length_cv_before_pct": raw_bone_cv,
        "bone_length_cv_after_pct": clean_bone_cv,
    }
    return w_out, i_out, v_out, status, stats


def summarize_low_confidence_segments(
    vis: np.ndarray,
    status: list[list[str]],
    occlusion_flags: list[bool],
    timestamps: list[float],
) -> list[dict[str, Any]]:
    """Flag contiguous segments where major body joints have low confidence or reconstruction."""
    n = len(vis)
    flagged = [False] * n
    frame_reasons: list[str] = [""] * n
    frame_bad_joints: list[list[str]] = [[] for _ in range(n)]

    for t in range(n):
        bad_js = []
        for j in MAJOR_JOINTS:
            if vis[t, j] < 0.45 or status[t][j] == "reconstructed":
                bad_js.append(LANDMARK_NAMES[j])
        if len(bad_js) >= 3 or float(np.mean(vis[t, MAJOR_JOINTS])) < 0.45:
            flagged[t] = True
            frame_bad_joints[t] = bad_js
            if occlusion_flags[t]:
                frame_reasons[t] = "other_person_occlusion"
            elif any(status[t][j] == "reconstructed" for j in MAJOR_JOINTS):
                frame_reasons[t] = "long_gap_or_occluded_reconstruction"
            else:
                frame_reasons[t] = "low_visibility"

    segments: list[dict[str, Any]] = []
    t = 0
    while t < n:
        if not flagged[t]:
            t += 1
            continue
        r = t
        while r < n and flagged[r]:
            r += 1
        if r - t >= 2:
            joint_union = sorted({jn for k in range(t, r) for jn in frame_bad_joints[k]})
            reasons = sorted({frame_reasons[k] for k in range(t, r) if frame_reasons[k]})
            segments.append({
                "start_frame": int(t),
                "end_frame": int(r - 1),
                "frame_count": int(r - t),
                "start_t": round(float(timestamps[t]), 4),
                "end_t": round(float(timestamps[r - 1]), 4),
                "affected_joints": joint_union,
                "reasons": reasons,
            })
        t = r
    return segments


def draw_tracking_hud(
    frame: np.ndarray,
    lm_2d: np.ndarray,
    vis: np.ndarray,
    lm_status: list[str],
    person_box: list[float],
    roi_box: np.ndarray,
    other_boxes: list[list[float]],
    id_score: float,
    occluded: bool,
    cam_t: dict[str, Any],
    pelvis_h: float,
    floor_y_norm: float,
    fc: dict[str, Any],
    frame_idx: int,
    total_frames: int,
    src_frame: int,
    t_sec: float,
    src_t_sec: float,
) -> np.ndarray:
    """Draw rich diagnostic HUD on preview frame: Person A skeleton, bbox, ID, camera, jump & foot states."""
    h, w = frame.shape[:2]
    out = frame.copy()

    # 1. Estimated floor line (dashed cyan)
    fy = int(round(np.clip(floor_y_norm, 0.0, 1.0) * h))
    for x in range(0, w, 18):
        cv2.line(out, (x, fy), (min(w - 1, x + 10), fy), (220, 210, 40), 2, cv2.LINE_AA)

    # 2. Other detected bystanders (ignored — subtle gray, orange when occluding)
    for ob in other_boxes:
        ox1, oy1, ox2, oy2 = [int(round(v)) for v in (ob[0] * w, ob[1] * h, ob[2] * w, ob[3] * h)]
        col = (0, 135, 255) if occluded else (115, 115, 130)
        cv2.rectangle(out, (ox1, oy1), (ox2, oy2), col, 1, cv2.LINE_AA)
        cv2.putText(out, "IGN", (ox1 + 3, max(14, oy1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

    # 3. ROI crop box (subtle slate blue) & Person A bbox (green / amber when occluded)
    rx0, ry0, rx1, ry1 = [int(round(v)) for v in (roi_box[0] * w, roi_box[1] * h, roi_box[2] * w, roi_box[3] * h)]
    cv2.rectangle(out, (rx0, ry0), (rx1, ry1), (180, 130, 50), 1, cv2.LINE_AA)

    bx0, by0, bx1, by1 = [int(round(v)) for v in (person_box[0] * w, person_box[1] * h, person_box[2] * w, person_box[3] * h)]
    box_col = (0, 190, 255) if occluded else (60, 240, 110)
    cv2.rectangle(out, (bx0, by0), (bx1, by1), box_col, 2, cv2.LINE_AA)
    tag = f"Person A id={id_score:.2f}" + (" [OCC]" if occluded else "")
    (tw, th_txt), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    ty = max(102, by0 - 5)
    cv2.rectangle(out, (bx0, ty - th_txt - 4), (bx0 + tw + 8, ty + 3), (12, 14, 20), -1)
    cv2.putText(out, tag, (bx0 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 1, cv2.LINE_AA)

    # 4. Person A skeleton color-coded by landmark_status
    def _pt_color(idx: int) -> tuple[int, int, int]:
        st = lm_status[idx]
        if st == "detected":
            return (70, 255, 120) if vis[idx] >= 0.60 else (80, 230, 210)
        if st == "interpolated":
            return (0, 210, 255)
        return (60, 70, 255)

    pts = [(int(round(lm_2d[i, 0] * w)), int(round(lm_2d[i, 1] * h))) for i in range(33)]
    for a, b in POSE_CONNECTIONS:
        if lm_status[a] == "reconstructed" or lm_status[b] == "reconstructed":
            col = (60, 70, 255)
        elif lm_status[a] == "interpolated" or lm_status[b] == "interpolated":
            col = (0, 200, 255)
        else:
            col = (60, 235, 130)
        cv2.line(out, pts[a], pts[b], col, 2, cv2.LINE_AA)

    for i, (x, y) in enumerate(pts):
        cv2.circle(out, (x, y), 3 if i < 11 else 4, _pt_color(i), -1, cv2.LINE_AA)

    # Highlight foot contact markers right at ankles/heels
    state_colors = {
        "planted": (60, 240, 90),
        "stepping": (0, 205, 255),
        "airborne": (255, 120, 255),
    }
    cv2.circle(out, pts[27], 8, state_colors.get(fc["left_state"], (200, 200, 200)), 2, cv2.LINE_AA)
    cv2.circle(out, pts[28], 8, state_colors.get(fc["right_state"], (200, 200, 200)), 2, cv2.LINE_AA)

    # 5. Top HUD banner
    hud_h = 84
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (14, 16, 22), -1)
    cv2.addWeighted(overlay, 0.80, out, 0.20, 0.0, out)

    phase = fc["phase"].upper()
    is_flight = fc["phase"] in ("takeoff", "ascent", "apex", "descent")
    phase_col = (255, 120, 255) if is_flight else ((0, 210, 255) if fc["phase"] in ("preparation", "landing", "recovery") else (150, 240, 170))

    line1 = f"Emote23 | f{frame_idx:03d}/{total_frames-1:03d} ({t_sec:05.2f}s) | Src f{src_frame:04d} ({src_t_sec:05.2f}s)"
    line2 = f"ID:{id_score:.2f} {'OCC' if occluded else 'CLR'} | Cam dx:{cam_t['dx_px']:+4.1f} dy:{cam_t['dy_px']:+4.1f} inl:{cam_t['bg_inliers']} | PelvisH:{pelvis_h:+.2f}th"
    cv2.putText(out, line1, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 244, 252), 1, cv2.LINE_AA)
    cv2.putText(out, line2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 215, 235), 1, cv2.LINE_AA)

    # Phase & Foot contact badges on row 3
    cv2.putText(out, f"PHASE: {phase}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, phase_col, 2, cv2.LINE_AA)
    l_col = state_colors.get(fc["left_state"], (220, 220, 220))
    r_col = state_colors.get(fc["right_state"], (220, 220, 220))
    cv2.putText(out, f"L:{fc['left_state'].upper()[:5]}", (max(185, w - 210), 70), cv2.FONT_HERSHEY_SIMPLEX, 0.46, l_col, 1, cv2.LINE_AA)
    cv2.putText(out, f"R:{fc['right_state'].upper()[:5]}", (max(280, w - 105), 70), cv2.FONT_HERSHEY_SIMPLEX, 0.46, r_col, 1, cv2.LINE_AA)
    return out


def run_tracking23(
    video_path: str,
    out_json: str,
    out_report: str,
    out_preview: str,
    model_path: str = DEFAULT_MODEL,
    start_frame: int = 0,
    end_frame: int = -1,
    probe_json: str | None = None,
    num_poses: int = 5,
    pass1_mode: str = "image",
    seed_center: tuple[float, float] | None = None,
    seed_box: list[float] | None = None,
    max_interp_gap: int = 6,
    overlay_sheet_path: str | None = None,
) -> dict[str, Any]:
    """Run complete Person A multi-person tracking, camera/jump analysis, and diagnostics."""
    # Get true per-frame PTS from ffprobe (or cached probe JSON)
    pts_all: list[float] = []
    probe_info: dict[str, Any] = {}
    if probe_json and os.path.isfile(probe_json):
        with open(probe_json, "r", encoding="utf-8") as pf:
            pdata = json.load(pf)
        active_p = pdata.get("h264_probe") or pdata.get("source_probe") or pdata
        pts_all = active_p.get("frame_pts_sec", [])
        probe_info = active_p
    if not pts_all:
        probe_info = probe_video(video_path)
        pts_all = probe_info.get("frame_pts_sec", [])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    cap_fps = cap.get(cv2.CAP_PROP_FPS) or probe_info.get("effective_fps_from_pts") or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if len(pts_all) > 0:
        total_src = max(total_src, len(pts_all))

    start_frame = max(0, start_frame)
    end_frame = (total_src - 1) if end_frame < 0 else min(total_src - 1, end_frame)

    raw_frames: list[np.ndarray] = []
    src_indices: list[int] = []
    src_timestamps: list[float] = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if start_frame <= idx <= end_frame:
            raw_frames.append(fr)
            src_indices.append(idx)
            t_pts = float(pts_all[idx]) if idx < len(pts_all) else (idx / cap_fps)
            src_timestamps.append(round(t_pts, 6))
        idx += 1
    cap.release()

    n = len(raw_frames)
    if n == 0:
        raise RuntimeError(f"No frames loaded for range [{start_frame}, {end_frame}] from {video_path}")

    end_frame = src_indices[-1]
    t0 = src_timestamps[0]
    frame_timestamps = [round(t - t0, 6) for t in src_timestamps]
    dts = np.diff(frame_timestamps) if n >= 2 else np.array([1.0 / cap_fps])
    pos_dts = dts[dts > 1e-4]
    eff_fps = float(1.0 / np.mean(pos_dts)) if len(pos_dts) > 0 else float(cap_fps)
    duration_sec = float(frame_timestamps[-1] + (1.0 / eff_fps)) if n > 0 else 0.0

    print(f"[Pass 1/4] Multi-person PoseLandmarker (num_poses={num_poses}, mode={pass1_mode}) across {n} frames ({duration_sec:.3f}s)...")
    p1 = _pass1_multi_person_identity(
        raw_frames, frame_timestamps, model_path,
        num_poses=num_poses, pass1_mode=pass1_mode,
        seed_center=seed_center, seed_box=seed_box,
    )

    print("[Pass 2/4] High-res ROI-locked PoseLandmarker (heavy, num_poses=1) on Person A...")
    roi_boxes = compute_dynamic_rois(p1)
    p2_options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.28,
        min_pose_presence_confidence=0.28,
        min_tracking_confidence=0.28,
    )

    world_raw = np.zeros((n, 33, 3), dtype=np.float64)
    image_raw = np.zeros((n, 33, 3), dtype=np.float64)
    vis_raw = np.zeros((n, 33), dtype=np.float64)
    valid_arr = np.zeros(n, dtype=bool)
    p2_fallback_count = 0
    last_ts_ms = -1

    with mp_vision.PoseLandmarker.create_from_options(p2_options) as landmarker:
        for t, frame_bgr in enumerate(raw_frames):
            sq, (px0, py0, pad_l, pad_t, side) = crop_square_roi(frame_bgr, roi_boxes[t])
            rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(last_ts_ms + 1, int(round(frame_timestamps[t] * 1000.0)))
            last_ts_ms = ts_ms

            res = landmarker.detect_for_video(mp_img, ts_ms)
            used_p2 = False
            if res.pose_world_landmarks and res.pose_landmarks:
                w_lms = res.pose_world_landmarks[0]
                i_lms = res.pose_landmarks[0]
                mapped_i = np.array([
                    [
                        (px0 + (p.x * side - pad_l)) / width,
                        (py0 + (p.y * side - pad_t)) / height,
                        p.z * (side / width),
                    ]
                    for p in i_lms
                ], dtype=np.float64)
                mapped_w = np.array([[p.x, p.y, p.z] for p in w_lms], dtype=np.float64)
                mapped_v = np.array([p.visibility if p.visibility is not None else 1.0 for p in i_lms], dtype=np.float64)

                # Identity & appearance consistency check against Pass 1 Person A
                consistent = True
                p2_sig = compute_appearance_signature(frame_bgr, mapped_i[:, :2], mapped_v)
                if p2_sig["yellow_vest_frac"] > 0.08:
                    consistent = False
                if consistent and p1.get("target_is_striped", False):
                    if not (p2_sig["stripe_score"] >= 0.42 or (p2_sig["stripe_score"] >= 0.30 and p2_sig["socks_score"] >= 0.35)):
                        consistent = False
                if consistent and p1["valid"][t]:
                    p1_hip = 0.5 * (p1["image"][t, 23, :2] + p1["image"][t, 24, :2])
                    p2_hip = 0.5 * (mapped_i[23, :2] + mapped_i[24, :2])
                    p1_th = max(0.06, abs(float(p1_hip[1] - 0.5 * (p1["image"][t, 11, 1] + p1["image"][t, 12, 1]))))
                    if float(np.linalg.norm(p2_hip - p1_hip)) > 0.45 * p1_th:
                        consistent = False

                if consistent:
                    world_raw[t] = mapped_w
                    image_raw[t] = mapped_i
                    vis_raw[t] = mapped_v
                    valid_arr[t] = True
                    used_p2 = True

            if (not used_p2) and p1["valid"][t]:
                world_raw[t] = p1["world"][t]
                image_raw[t] = p1["image"][t]
                vis_raw[t] = p1["vis"][t] * 0.90
                valid_arr[t] = True
                p2_fallback_count += 1

    print("[Pass 3/4] Outlier/hijack rejection, anatomical priors, short-gap interpolation & adaptive smoothing...")
    w_clean, i_clean, v_clean, lm_status, clean_stats = clean_landmarks_with_status(
        world_raw, image_raw, vis_raw, valid_arr,
        p1["occlusion_flags"], p1["other_persons_boxes"],
        max_interp_gap=max_interp_gap,
    )

    # Update tight Person A bbox from cleaned Pass 2 landmarks
    person_a_bbox_final = [pose_to_bbox(i_clean[t, :, :2], v_clean[t]) for t in range(n)]

    # Adaptive confidence- & velocity-aware One-Euro smoothing
    wf = AdaptiveOneEuro(freq=eff_fps, base_min_cutoff=2.4, base_beta=0.18)
    imf = AdaptiveOneEuro(freq=eff_fps, base_min_cutoff=2.4, base_beta=0.18)
    w_smooth = np.empty_like(w_clean)
    i_smooth = np.empty_like(i_clean)
    for t in range(n):
        dt_t = (frame_timestamps[t] - frame_timestamps[t - 1]) if t > 0 else (1.0 / eff_fps)
        w_smooth[t] = wf(w_clean[t], v_clean[t], dt=dt_t)
        i_smooth[t] = imf(i_clean[t], v_clean[t], dt=dt_t)

    # Zero-phase quadratic Savitzky-Golay (window=5, poly=2): removes micro-jitter while
    # preserving parabolic jump trajectories with zero attenuation!
    if n >= 7:
        w_smooth = savgol_filter(w_smooth, window_length=5, polyorder=2, axis=0)

    print("[Pass 4/4] Camera motion separation, ground-plane estimation & jump phase segmentation...")
    all_bboxes_per_frame = [
        [person_a_bbox_final[t]] + p1["other_persons_boxes"][t]
        for t in range(n)
    ]
    cam_jump = analyze_camera_and_jumps(
        frames_bgr=raw_frames,
        image_landmarks=i_smooth,
        world_landmarks=w_smooth,
        visibility=v_clean,
        frame_timestamps_sec=frame_timestamps,
        source_timestamps_sec=src_timestamps,
        all_person_bboxes=all_bboxes_per_frame,
    )

    # Build backwards-compatible reconstructed_mask (1 when status != "detected")
    recon_mask = np.array(
        [[0 if lm_status[t][j] == "detected" else 1 for j in range(33)] for t in range(n)],
        dtype=np.int32,
    )
    low_conf_segments = summarize_low_confidence_segments(v_clean, lm_status, p1["occlusion_flags"], frame_timestamps)

    # Render diagnostic tracking preview video (H.264 yuv420p, NO audio)
    Path(out_preview).parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = str(Path(out_preview).with_suffix(".tmp.mp4"))
    scale_prev = min(1.0, 960.0 / max(width, height, 1))
    pw = max(64, int(round(width * scale_prev)) // 2 * 2)
    ph = max(64, int(round(height * scale_prev)) // 2 * 2)

    writer = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), eff_fps, (pw, ph))
    key_sheet_indices = set(np.linspace(0, n - 1, min(18, n), dtype=int).tolist())
    for js in cam_jump["jump_segments"]:
        for k in ("prep_frame", "takeoff_frame", "apex_frame", "landing_frame", "recovery_frame"):
            key_sheet_indices.add(int(js[k]))
    sheet_tiles: list[tuple[int, float, np.ndarray]] = []

    for t, frame_bgr in enumerate(raw_frames):
        resized = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        annotated = draw_tracking_hud(
            resized, i_smooth[t], v_clean[t], lm_status[t],
            person_a_bbox_final[t], roi_boxes[t], p1["other_persons_boxes"][t],
            float(p1["identity_scores"][t]), bool(p1["occlusion_flags"][t]),
            cam_jump["camera_motion"][t], float(cam_jump["pelvis_height_norm"][t]),
            float(cam_jump["floor_y_norm"][t]), cam_jump["foot_contacts"][t],
            t, n, src_indices[t], frame_timestamps[t], src_timestamps[t],
        )
        writer.write(annotated)
        if t in key_sheet_indices:
            sheet_tiles.append((t, frame_timestamps[t], annotated))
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

    sheet_meta = None
    if overlay_sheet_path and sheet_tiles:
        # Cap to 24 evenly distributed tiles if many jumps added
        if len(sheet_tiles) > 24:
            pick = np.linspace(0, len(sheet_tiles) - 1, 24, dtype=int)
            sheet_tiles = [sheet_tiles[i] for i in pick]
        sheet_meta = build_contact_sheet(
            sheet_tiles, overlay_sheet_path, cols=6, tile_w=240,
            title=f"Tracking Overlay Audit ({n}f, {duration_sec:.2f}s, {len(cam_jump['jump_segments'])} jumps)",
        )

    # Aggregate status metrics
    status_flat_major = [lm_status[t][j] for t in range(n) for j in MAJOR_JOINTS]
    total_major = max(1, len(status_flat_major))
    pct_detected = round(100.0 * sum(1 for s in status_flat_major if s == "detected") / total_major, 2)
    pct_interp = round(100.0 * sum(1 for s in status_flat_major if s == "interpolated") / total_major, 2)
    pct_recon = round(100.0 * sum(1 for s in status_flat_major if s == "reconstructed") / total_major, 2)

    lower_leg_vis = np.mean(v_clean[:, [27, 28, 29, 30, 31, 32]], axis=1)
    low_foot_frames = [int(i) for i in range(n) if lower_leg_vis[i] < 0.45]
    detected_frames = int(valid_arr.sum())

    # Backwards-compatible motion_data.json + all Emote #23 schema extensions
    motion_payload: dict[str, Any] = {
        "tracker_version": "v3_emote23_identity_jump_aware",
        "source_video": os.path.abspath(video_path),
        "model": os.path.abspath(model_path),
        "mediapipe_version": mp.__version__,
        "fps": round(eff_fps, 4),
        "source_resolution": [width, height],
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "start_time_sec": round(float(src_timestamps[0]), 4),
        "end_time_sec": round(float(src_timestamps[-1]), 4),
        "frame_count": int(n),
        "duration_sec": round(duration_sec, 4),
        "detected_frames": detected_frames,
        "detection_rate": round(detected_frames / n, 4),
        "low_foot_confidence_frames_count": len(low_foot_frames),
        "low_foot_confidence_range": [low_foot_frames[0], low_foot_frames[-1]] if low_foot_frames else None,
        "mean_upper_body_confidence": round(float(np.mean(v_clean[:, UPPER_JOINTS])), 4),
        "mean_lower_body_confidence": round(float(np.mean(v_clean[:, [25, 26, 27, 28]])), 4),
        "reconstructed_joint_entries_pct": round(float(recon_mask[:, MAJOR_JOINTS].mean() * 100.0), 2),
        "landmark_names": LANDMARK_NAMES,
        "roi_boxes": np.round(roi_boxes, 4).tolist(),
        "world_landmarks": np.round(w_smooth, 5).tolist(),
        "image_landmarks": np.round(i_smooth, 5).tolist(),
        "visibility": np.round(v_clean, 4).tolist(),
        "reconstructed_mask": recon_mask.tolist(),
        # --- Emote #23 Extended Schema ---
        "frame_timestamps_sec": frame_timestamps,
        "source_timestamps_sec": src_timestamps,
        "source_frame_indices": src_indices,
        "landmark_status": lm_status,
        "person_a_bbox": person_a_bbox_final,
        "identity_score": [round(float(x), 4) for x in p1["identity_scores"]],
        "occlusion_by_other_person": [bool(x) for x in p1["occlusion_flags"]],
        "camera_motion": cam_jump["camera_motion"],
        "pelvis_height_norm": cam_jump["pelvis_height_norm"],
        "root_x_comp_norm": cam_jump["root_x_comp_norm"],
        "floor_y_norm": cam_jump["floor_y_norm"],
        "foot_contacts": cam_jump["foot_contacts"],
        "jump_segments": cam_jump["jump_segments"],
    }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(motion_payload, f)

    valid_id_scores = p1["identity_scores"][p1["valid"]]
    occ_frames = [int(i) for i, fl in enumerate(p1["occlusion_flags"]) if fl]

    report_payload: dict[str, Any] = {
        "tracker_version": motion_payload["tracker_version"],
        "source_video": motion_payload["source_video"],
        "outputs": {
            "motion_data_json": os.path.abspath(out_json),
            "tracking_report_json": os.path.abspath(out_report),
            "tracking_preview_mp4": os.path.abspath(out_preview),
            "overlay_sheet": sheet_meta,
        },
        "segment": {
            "start_frame": int(start_frame),
            "end_frame": int(end_frame),
            "source_start_t": round(float(src_timestamps[0]), 4),
            "source_end_t": round(float(src_timestamps[-1]), 4),
            "frame_count": int(n),
            "fps": round(eff_fps, 4),
            "duration_sec": round(duration_sec, 4),
            "under_10s_roblox_spec": bool(duration_sec < 10.0),
            "source_is_vfr": bool(probe_info.get("is_vfr", False)),
        },
        "identity_tracking": {
            "pass1_detected_frames": int(p1["valid"].sum()),
            "pass2_detected_frames": detected_frames,
            "pass2_fallback_to_pass1_frames": int(p2_fallback_count),
            "mean_identity_score": round(float(np.mean(valid_id_scores)) if len(valid_id_scores) else 0.0, 4),
            "min_identity_score": round(float(np.min(valid_id_scores)) if len(valid_id_scores) else 0.0, 4),
            "p10_identity_score": round(float(np.percentile(valid_id_scores, 10)) if len(valid_id_scores) else 0.0, 4),
            "mean_stripe_score": round(float(np.mean(p1["stripe_scores"][p1["valid"]])) if np.any(p1["valid"]) else 0.0, 4),
            "mean_head_dark_score": round(float(np.mean(p1["head_dark_scores"][p1["valid"]])) if np.any(p1["valid"]) else 0.0, 4),
            "frames_with_other_persons": int(sum(1 for b in p1["other_persons_boxes"] if len(b) > 0)),
            "max_simultaneous_poses_detected": int(max(p1["total_candidates_per_frame"]) if p1["total_candidates_per_frame"] else 0),
            "occlusion_frames_count": len(occ_frames),
            "occlusion_frame_range": [occ_frames[0], occ_frames[-1]] if occ_frames else None,
        },
        "landmark_quality": {
            "major_joints_detected_pct": pct_detected,
            "major_joints_interpolated_pct": pct_interp,
            "major_joints_reconstructed_pct": pct_recon,
            "mean_upper_body_confidence": motion_payload["mean_upper_body_confidence"],
            "mean_lower_body_confidence": motion_payload["mean_lower_body_confidence"],
            "low_foot_confidence_frames_count": len(low_foot_frames),
            "low_confidence_segments": low_conf_segments,
            "cleaning_stats": clean_stats,
        },
        "camera_and_jumps": {
            "summary": cam_jump["summary"],
            "jump_segments": cam_jump["jump_segments"],
        },
    }

    Path(out_report).parent.mkdir(parents=True, exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    return report_payload


def _parse_floats(s: str | None, expected: int) -> list[float] | None:
    if not s:
        return None
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != expected:
        raise ValueError(f"Expected {expected} comma-separated floats, got {len(vals)}: {s}")
    return vals


def main() -> None:
    p = argparse.ArgumentParser(description="Person A multi-person identity-aware 3D tracker + camera/jump analyzer for Emote #23.")
    p.add_argument("--video", required=True, help="Input H.264 video path")
    p.add_argument("--out-json", default="/home/antigravity/r15_emote23_project/output/motion_data.json")
    p.add_argument("--out-report", default="/home/antigravity/r15_emote23_project/output/tracking_report.json")
    p.add_argument("--out-preview", default="/home/antigravity/r15_emote23_project/output/tracking_preview.mp4")
    p.add_argument("--overlay-sheet", default="/home/antigravity/r15_emote23_project/tracking/tracking_overlay_sheet.jpg")
    p.add_argument("--probe-json", default="/home/antigravity/r15_emote23_project/logs/ffprobe_report.json")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--end-frame", type=int, default=-1)
    p.add_argument("--num-poses", type=int, default=5)
    p.add_argument("--pass1-mode", default="image", choices=["image", "video"])
    p.add_argument("--seed-center", default=None, help="Optional normalized x,y seed for Person A on start frame (e.g. 0.48,0.52)")
    p.add_argument("--seed-box", default=None, help="Optional normalized x1,y1,x2,y2 seed box for Person A on start frame")
    p.add_argument("--max-interp-gap", type=int, default=6)
    args = p.parse_args()

    sc = _parse_floats(args.seed_center, 2)
    sb = _parse_floats(args.seed_box, 4)
    report = run_tracking23(
        video_path=args.video,
        out_json=args.out_json,
        out_report=args.out_report,
        out_preview=args.out_preview,
        model_path=args.model,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        probe_json=args.probe_json if (args.probe_json and os.path.isfile(args.probe_json)) else None,
        num_poses=args.num_poses,
        pass1_mode=args.pass1_mode,
        seed_center=(sc[0], sc[1]) if sc is not None else None,
        seed_box=sb,
        max_interp_gap=args.max_interp_gap,
        overlay_sheet_path=args.overlay_sheet,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
