#!/usr/bin/env python3
"""
Camera Motion, Ground-Plane Estimation, Foot Contact State & Jump Phase Segmentation
for Roblox R15 Emote #23.

Separates camera pan/tilt/zoom from Person A's root/pelvis/foot motion using static
background feature tracking (optical flow + RANSAC partial-affine/homography on
static floor tiles & corridor with all detected persons masked out), then estimates
a bidirectional camera-warped floor line, camera-compensated pelvis height in
torso-height units, per-foot contact states ("planted" | "stepping" | "airborne"),
and full jump phase segmentation ("grounded" | "preparation" | "takeoff" | "ascent"
| "apex" | "descent" | "landing" | "recovery").

Can be imported by scripts/track_emote23.py OR executed standalone on an existing
video + motion_data.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.signal import savgol_filter


def _safe_savgol(arr: np.ndarray, win: int = 5, poly: int = 2) -> np.ndarray:
    n = len(arr)
    if n < 5:
        return arr.copy()
    w = min(win, n if n % 2 == 1 else n - 1)
    if w <= poly:
        return arr.copy()
    return savgol_filter(arr, window_length=w, polyorder=poly, axis=0)


def _build_bg_mask(
    shape_hw: tuple[int, int],
    person_bboxes_norm: list[list[float]],
    pad_x: float = 0.04,
    pad_y: float = 0.03,
) -> np.ndarray:
    """Create uint8 mask (255 = static background, 0 = excluded people / UI edges)."""
    h, w = shape_hw
    mask = np.full((h, w), 255, dtype=np.uint8)
    # Exclude extreme top/bottom strips where TikTok status bar / captions often sit
    top_margin = int(round(0.04 * h))
    bot_margin = int(round(0.05 * h))
    if top_margin > 0:
        mask[:top_margin, :] = 0
    if bot_margin > 0:
        mask[h - bot_margin:, :] = 0

    for box in person_bboxes_norm:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = box
        bw = max(0.02, x2 - x1)
        bh = max(0.02, y2 - y1)
        ex1 = max(0, int(math.floor((x1 - max(pad_x, 0.14 * bw)) * w)))
        ey1 = max(0, int(math.floor((y1 - max(pad_y, 0.10 * bh)) * h)))
        ex2 = min(w, int(math.ceil((x2 + max(pad_x, 0.14 * bw)) * w)))
        ey2 = min(h, int(math.ceil((y2 + max(pad_y, 0.10 * bh)) * h)))
        if ex2 > ex1 and ey2 > ey1:
            mask[ey1:ey2, ex1:ex2] = 0
    return mask


def estimate_camera_motion(
    frames_bgr: list[np.ndarray],
    all_person_bboxes: list[list[list[float]]] | None = None,
    work_max_side: int = 640,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """
    Estimate frame-to-frame camera motion from static background regions using
    forward-backward Lucas-Kanade optical flow + RANSAC partial-affine fit.

    Returns:
      camera_motion: list[dict] of length N with keys:
          dx_px, dy_px, scale_ratio, rotation_deg, bg_inliers, bg_tracked, homography_ok
      transforms_full: list[np.ndarray (3x3)] mapping full-res static pixel in frame t-1
          to full-res pixel in frame t. (transforms_full[0] = identity).
    """
    n = len(frames_bgr)
    if n == 0:
        return [], []

    full_h, full_w = frames_bgr[0].shape[:2]
    scale_work = min(1.0, float(work_max_side) / max(full_w, full_h, 1))
    sw = max(64, int(round(full_w * scale_work)))
    sh = max(64, int(round(full_h * scale_work)))
    inv_sx = full_w / float(sw)
    inv_sy = full_h / float(sh)

    grays: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for t in range(n):
        fr = frames_bgr[t]
        if sw != full_w or sh != full_h:
            small = cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small = fr
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        boxes_t = all_person_bboxes[t] if (all_person_bboxes is not None and t < len(all_person_bboxes)) else []
        masks.append(_build_bg_mask((sh, sw), boxes_t))

    camera_motion: list[dict[str, Any]] = [{
        "dx_px": 0.0,
        "dy_px": 0.0,
        "scale_ratio": 1.0,
        "rotation_deg": 0.0,
        "bg_inliers": 0,
    }]
    transforms_full: list[np.ndarray] = [np.eye(3, dtype=np.float64)]

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    S_up = np.diag([inv_sx, inv_sy, 1.0])
    S_dn = np.diag([1.0 / inv_sx, 1.0 / inv_sy, 1.0])

    for t in range(1, n):
        g0, g1 = grays[t - 1], grays[t]
        m0, m1 = masks[t - 1], masks[t]

        pts0 = cv2.goodFeaturesToTrack(
            g0, maxCorners=420, qualityLevel=0.01, minDistance=8, mask=m0, blockSize=7
        )
        if pts0 is None or len(pts0) < 8:
            # Fallback without tight margin if frame is extremely crowded
            pts0 = cv2.goodFeaturesToTrack(
                g0, maxCorners=300, qualityLevel=0.008, minDistance=8, blockSize=7
            )

        M_full = np.eye(3, dtype=np.float64)
        dx_px = 0.0
        dy_px = 0.0
        scale_ratio = 1.0
        rot_deg = 0.0
        bg_inliers = 0

        if pts0 is not None and len(pts0) >= 6:
            pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, **lk_params)
            pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(g1, g0, pts1, None, **lk_params)

            if pts1 is not None and pts0_back is not None:
                p0 = pts0.reshape(-1, 2)
                p1 = pts1.reshape(-1, 2)
                pb = pts0_back.reshape(-1, 2)
                fb_err = np.linalg.norm(p0 - pb, axis=1)

                valid = (
                    (st_fwd.reshape(-1) == 1)
                    & (st_bwd.reshape(-1) == 1)
                    & (fb_err < 1.5)
                    & (p1[:, 0] >= 0) & (p1[:, 0] < sw)
                    & (p1[:, 1] >= 0) & (p1[:, 1] < sh)
                )
                # Also verify tracked destination stays on unmasked static background
                if np.any(valid):
                    ix = np.clip(np.round(p1[valid, 0]).astype(int), 0, sw - 1)
                    iy = np.clip(np.round(p1[valid, 1]).astype(int), 0, sh - 1)
                    in_bg1 = m1[iy, ix] > 0
                    valid_idx = np.where(valid)[0][in_bg1]
                else:
                    valid_idx = np.array([], dtype=int)

                if len(valid_idx) >= 6:
                    src_pts = p0[valid_idx].astype(np.float32)
                    dst_pts = p1[valid_idx].astype(np.float32)
                    M_2x3, inl = cv2.estimateAffinePartial2D(
                        src_pts, dst_pts,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=2.2,
                        maxIters=2000,
                        confidence=0.99,
                    )
                    if M_2x3 is not None and inl is not None:
                        inlier_cnt = int(inl.sum())
                        sr = float(math.hypot(M_2x3[0, 0], M_2x3[0, 1]))
                        rd = float(math.degrees(math.atan2(M_2x3[1, 0], M_2x3[0, 0])))
                        # Sanity guard against degenerate transforms
                        if inlier_cnt >= 5 and 0.90 <= sr <= 1.10 and abs(rd) < 12.0:
                            M_3x3 = np.eye(3, dtype=np.float64)
                            M_3x3[:2, :] = M_2x3
                            M_full = S_up @ M_3x3 @ S_dn

                            # Frame-center translation in full-resolution pixels
                            cx_s, cy_s = 0.5 * sw, 0.5 * sh
                            c_next = M_2x3 @ np.array([cx_s, cy_s, 1.0], dtype=np.float64)
                            dx_px = float((c_next[0] - cx_s) * inv_sx)
                            dy_px = float((c_next[1] - cy_s) * inv_sy)
                            scale_ratio = sr
                            rot_deg = rd
                            bg_inliers = inlier_cnt

        camera_motion.append({
            "dx_px": round(dx_px, 3),
            "dy_px": round(dy_px, 3),
            "scale_ratio": round(scale_ratio, 6),
            "rotation_deg": round(rot_deg, 4),
            "bg_inliers": int(bg_inliers),
        })
        transforms_full.append(M_full)

    return camera_motion, transforms_full


def _warp_pt(M: np.ndarray, pt_xy: np.ndarray) -> np.ndarray:
    v = M @ np.array([pt_xy[0], pt_xy[1], 1.0], dtype=np.float64)
    w = v[2] if abs(v[2]) > 1e-9 else 1.0
    return np.array([v[0] / w, v[1] / w], dtype=np.float64)


def _knee_angle_deg(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> float:
    u = hip - knee
    v = ankle - knee
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-6 or nv < 1e-6:
        return 170.0
    cos_a = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def _foot_sole_px(
    img_lm_t: np.ndarray,
    vis_t: np.ndarray,
    full_w: int,
    full_h: int,
    side: str,
) -> tuple[np.ndarray, float]:
    """Return (sole_xy_px, foot_vis) for 'left' or 'right' foot using ankle/heel/toe."""
    idxs = (27, 29, 31) if side == "left" else (28, 30, 32)
    ankle_idx = idxs[0]
    ys = []
    xs = []
    ws = []
    for i in idxs:
        v = float(vis_t[i])
        if v >= 0.30:
            xs.append(float(img_lm_t[i, 0]) * full_w)
            ys.append(float(img_lm_t[i, 1]) * full_h)
            ws.append(v)
    if not ys:
        return (
            np.array([float(img_lm_t[ankle_idx, 0]) * full_w, float(img_lm_t[ankle_idx, 1]) * full_h], dtype=np.float64),
            float(vis_t[ankle_idx]),
        )
    sole_y = max(ys)  # Lowest point in image coords (+Y down)
    sole_x = float(np.average(xs, weights=ws))
    foot_vis = float(max(ws))
    return np.array([sole_x, sole_y], dtype=np.float64), foot_vis


def _bidirectional_camera_floor_line(
    anchor_mask: np.ndarray,
    anchor_pts_xy: np.ndarray,
    transforms_full: list[np.ndarray],
) -> np.ndarray:
    """
    Estimate floor_y_px[t] at every frame by propagating anchored ground contacts
    forward and backward across unanchored/airborne gaps via frame-to-frame camera warps.
    """
    n = len(anchor_mask)
    anchor_idx = np.where(anchor_mask)[0]
    if len(anchor_idx) == 0:
        return anchor_pts_xy[:, 1].copy()

    # Forward propagation from most recent anchor
    fwd_y = np.full(n, np.nan, dtype=np.float64)
    fwd_dist = np.full(n, 1e9, dtype=np.float64)
    cur_pt: np.ndarray | None = None
    last_a = -1
    for t in range(n):
        if anchor_mask[t]:
            cur_pt = anchor_pts_xy[t].copy()
            last_a = t
            fwd_y[t] = cur_pt[1]
            fwd_dist[t] = 0.0
        elif cur_pt is not None:
            cur_pt = _warp_pt(transforms_full[t], cur_pt)
            fwd_y[t] = cur_pt[1]
            fwd_dist[t] = float(t - last_a)

    # Backward propagation from next anchor
    bwd_y = np.full(n, np.nan, dtype=np.float64)
    bwd_dist = np.full(n, 1e9, dtype=np.float64)
    cur_pt = None
    next_a = -1
    for t in range(n - 1, -1, -1):
        if anchor_mask[t]:
            cur_pt = anchor_pts_xy[t].copy()
            next_a = t
            bwd_y[t] = cur_pt[1]
            bwd_dist[t] = 0.0
        elif cur_pt is not None:
            # Map from frame t+1 back to frame t via inverse of transforms_full[t+1]
            M_inv = np.linalg.inv(transforms_full[t + 1])
            cur_pt = _warp_pt(M_inv, cur_pt)
            bwd_y[t] = cur_pt[1]
            bwd_dist[t] = float(next_a - t)

    floor_y = np.empty(n, dtype=np.float64)
    for t in range(n):
        has_f = not math.isnan(fwd_y[t])
        has_b = not math.isnan(bwd_y[t])
        if has_f and has_b:
            if fwd_dist[t] == 0.0:
                floor_y[t] = fwd_y[t]
            else:
                # Inverse-distance blend across airborne gaps
                wf = bwd_dist[t] / (fwd_dist[t] + bwd_dist[t])
                floor_y[t] = wf * fwd_y[t] + (1.0 - wf) * bwd_y[t]
        elif has_f:
            floor_y[t] = fwd_y[t]
        elif has_b:
            floor_y[t] = bwd_y[t]
        else:
            floor_y[t] = anchor_pts_xy[t, 1]

    # Mild smoothing only across anchored segments so camera-warped airborne spans stay crisp
    return _safe_savgol(floor_y, win=7, poly=2)


def _smooth_binary_runs(flags: list[bool], min_run: int = 2) -> list[bool]:
    """Remove 1-frame isolated glitches in boolean contact states."""
    n = len(flags)
    if n < 3 or min_run <= 1:
        return list(flags)
    out = list(flags)
    for t in range(1, n - 1):
        if out[t - 1] == out[t + 1] and out[t] != out[t - 1]:
            out[t] = out[t - 1]
    return out


def analyze_camera_and_jumps(
    frames_bgr: list[np.ndarray],
    image_landmarks: np.ndarray,
    world_landmarks: np.ndarray,
    visibility: np.ndarray,
    frame_timestamps_sec: list[float],
    source_timestamps_sec: list[float] | None = None,
    all_person_bboxes: list[list[list[float]]] | None = None,
    precomputed_camera: tuple[list[dict[str, Any]], list[np.ndarray]] | None = None,
) -> dict[str, Any]:
    """
    Full camera motion, ground-plane, pelvis elevation, foot contact, and jump phase analysis.
    """
    n = len(image_landmarks)
    if n == 0:
        raise ValueError("Empty landmark sequence.")

    full_h, full_w = frames_bgr[0].shape[:2] if frames_bgr else (1920, 1080)
    ts = np.asarray(frame_timestamps_sec, dtype=np.float64)
    src_ts = np.asarray(source_timestamps_sec if source_timestamps_sec is not None else frame_timestamps_sec, dtype=np.float64)

    dts = np.ones(n, dtype=np.float64) / 30.0
    if n >= 2:
        raw_dt = np.diff(ts)
        med_dt = float(np.median(raw_dt[raw_dt > 1e-4])) if np.any(raw_dt > 1e-4) else (1.0 / 30.0)
        dts[0] = med_dt
        dts[1:] = np.where(raw_dt > 1e-4, raw_dt, med_dt)
    eff_fps = float(1.0 / np.median(dts))

    # 1. Camera motion estimation
    if precomputed_camera is not None:
        camera_motion, transforms_full = precomputed_camera
    elif frames_bgr:
        camera_motion, transforms_full = estimate_camera_motion(frames_bgr, all_person_bboxes)
    else:
        camera_motion = [
            {"dx_px": 0.0, "dy_px": 0.0, "scale_ratio": 1.0, "rotation_deg": 0.0, "bg_inliers": 0}
            for _ in range(n)
        ]
        transforms_full = [np.eye(3, dtype=np.float64) for _ in range(n)]

    # Cumulative camera scale (used for lean-invariant torso-height ruler)
    cum_scale = np.ones(n, dtype=np.float64)
    for t in range(1, n):
        cum_scale[t] = cum_scale[t - 1] * float(camera_motion[t]["scale_ratio"])

    # 2. Extract pelvis, shoulder, knee angles, and foot soles in full pixel coordinates
    pelvis_px = np.zeros((n, 2), dtype=np.float64)
    sh_px = np.zeros((n, 2), dtype=np.float64)
    raw_torso_h_px = np.zeros(n, dtype=np.float64)
    torso_valid = np.zeros(n, dtype=bool)
    l_sole_px = np.zeros((n, 2), dtype=np.float64)
    r_sole_px = np.zeros((n, 2), dtype=np.float64)
    l_foot_vis = np.zeros(n, dtype=np.float64)
    r_foot_vis = np.zeros(n, dtype=np.float64)
    l_knee_deg = np.full(n, 170.0, dtype=np.float64)
    r_knee_deg = np.full(n, 170.0, dtype=np.float64)

    for t in range(n):
        im = image_landmarks[t]
        wm = world_landmarks[t]
        vs = visibility[t]

        pelvis_px[t] = [
            0.5 * (im[23, 0] + im[24, 0]) * full_w,
            0.5 * (im[23, 1] + im[24, 1]) * full_h,
        ]
        sh_px[t] = [
            0.5 * (im[11, 0] + im[12, 0]) * full_w,
            0.5 * (im[11, 1] + im[12, 1]) * full_h,
        ]
        th = float(np.linalg.norm(sh_px[t] - pelvis_px[t]))
        raw_torso_h_px[t] = max(th, 12.0)
        if min(vs[11], vs[12], vs[23], vs[24]) >= 0.40 and th > 15.0:
            torso_valid[t] = True

        l_sole_px[t], l_foot_vis[t] = _foot_sole_px(im, vs, full_w, full_h, "left")
        r_sole_px[t], r_foot_vis[t] = _foot_sole_px(im, vs, full_w, full_h, "right")

        # Prefer 3D world knee angle if visible, fallback to 2D
        if min(vs[23], vs[25], vs[27]) >= 0.35:
            l_knee_deg[t] = _knee_angle_deg(wm[23], wm[25], wm[27])
        if min(vs[24], vs[26], vs[28]) >= 0.35:
            r_knee_deg[t] = _knee_angle_deg(wm[24], wm[26], wm[28])

    # Local scale-adaptive upright torso height ruler (tracks both camera zoom AND dancer
    # stepping closer/farther while ignoring brief forward-lean foreshortening)
    if np.any(torso_valid):
        canonical_th = float(np.percentile(raw_torso_h_px[torso_valid] / cum_scale[torso_valid], 70))
    else:
        canonical_th = float(np.median(raw_torso_h_px / cum_scale))
    canonical_th = max(canonical_th, 20.0)
    torso_h_cam = canonical_th * cum_scale
    depth_ratio_raw = np.ones(n, dtype=np.float64)
    if np.any(torso_valid):
        tv_idx = np.where(torso_valid)[0]
        raw_ratio = raw_torso_h_px[tv_idx] / np.maximum(torso_h_cam[tv_idx], 1.0)
        # Rolling 75th percentile over +/- 1.2s tracks real depth changes without lean dip
        win_r = max(12, int(round(1.2 * eff_fps)))
        smooth_r = np.empty(n, dtype=np.float64)
        for t in range(n):
            in_w = (tv_idx >= t - win_r) & (tv_idx <= t + win_r)
            if np.any(in_w):
                smooth_r[t] = float(np.percentile(raw_ratio[in_w], 75))
            else:
                smooth_r[t] = 1.0
        depth_ratio_raw = np.clip(_safe_savgol(smooth_r, win=15, poly=2), 0.90, 1.10)
    torso_h_ref_px = torso_h_cam * depth_ratio_raw

    # 3. Camera-compensated velocities (in torso-heights / second)
    # Positive vy_comp_norm means moving UPWARD in the scene (-Y in image coords).
    v_pelvis_comp = np.zeros((n, 2), dtype=np.float64)
    v_lfoot_comp = np.zeros((n, 2), dtype=np.float64)
    v_rfoot_comp = np.zeros((n, 2), dtype=np.float64)

    for t in range(1, n):
        M = transforms_full[t]
        dt = dts[t]
        th = torso_h_ref_px[t]
        dp_pel = pelvis_px[t] - _warp_pt(M, pelvis_px[t - 1])
        dp_lf = l_sole_px[t] - _warp_pt(M, l_sole_px[t - 1])
        dp_rf = r_sole_px[t] - _warp_pt(M, r_sole_px[t - 1])

        v_pelvis_comp[t] = [dp_pel[0] / (th * dt), -dp_pel[1] / (th * dt)]
        v_lfoot_comp[t] = [dp_lf[0] / (th * dt), -dp_lf[1] / (th * dt)]
        v_rfoot_comp[t] = [dp_rf[0] / (th * dt), -dp_rf[1] / (th * dt)]

    l_speed_norm = np.linalg.norm(v_lfoot_comp, axis=1)
    r_speed_norm = np.linalg.norm(v_rfoot_comp, axis=1)

    # Integrated camera-compensated horizontal root displacement (torso-height units)
    root_x_comp = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        root_x_comp[t] = root_x_comp[t - 1] + v_pelvis_comp[t, 0] * dts[t]
    root_x_comp -= float(np.median(root_x_comp))

    # 4. Iterative two-pass bidirectional camera-warped floor-line estimation
    lowest_foot_xy = np.zeros((n, 2), dtype=np.float64)
    lowest_foot_vis = np.zeros(n, dtype=np.float64)
    lowest_foot_speed = np.zeros(n, dtype=np.float64)
    lowest_foot_vy = np.zeros(n, dtype=np.float64)
    for t in range(n):
        l_ok = l_foot_vis[t] >= 0.30
        r_ok = r_foot_vis[t] >= 0.30
        use_left = (l_ok and not r_ok) or (l_ok and r_ok and l_sole_px[t, 1] >= r_sole_px[t, 1]) or (not l_ok and not r_ok and l_sole_px[t, 1] >= r_sole_px[t, 1])
        if use_left:
            lowest_foot_xy[t] = l_sole_px[t]
            lowest_foot_vis[t] = l_foot_vis[t]
            lowest_foot_speed[t] = l_speed_norm[t]
            lowest_foot_vy[t] = abs(v_lfoot_comp[t, 1])
        else:
            lowest_foot_xy[t] = r_sole_px[t]
            lowest_foot_vis[t] = r_foot_vis[t]
            lowest_foot_speed[t] = r_speed_norm[t]
            lowest_foot_vy[t] = abs(v_rfoot_comp[t, 1])

    # Pass 1 anchors: stationary visible lowest feet
    anchor_mask = (lowest_foot_vis >= 0.40) & (lowest_foot_speed < 0.95) & (lowest_foot_vy < 0.65)
    if int(anchor_mask.sum()) < max(3, int(0.08 * n)):
        anchor_mask = (lowest_foot_vis >= 0.25) & (lowest_foot_speed < 1.60)
    if int(anchor_mask.sum()) == 0:
        anchor_mask = np.ones(n, dtype=bool)

    # First-pass floor anchor outlier rejection:
    # A genuine airborne apex near vy≈0 is a BRIEF upward spike (< 0.65s) flanked on BOTH sides
    # by lower grounded contacts! Requiring BOTH a preceding AND succeeding lower anchor prevents
    # monotonic camera parallax or stepping closer/farther at clip boundaries from ever deleting
    # real stationary grounded feet!
    C_cum = [np.eye(3, dtype=np.float64)]
    for t in range(1, n):
        C_cum.append(transforms_full[t] @ C_cum[-1])
    stab_low_y = np.zeros(n, dtype=np.float64)
    for t in range(n):
        p0 = _warp_pt(np.linalg.inv(C_cum[t]), lowest_foot_xy[t])
        stab_low_y[t] = p0[1]

    flank_win = max(8, int(round(0.75 * eff_fps)))
    anchor_mask_clean = anchor_mask.copy()
    for t in range(n):
        if not anchor_mask[t]:
            continue
        # Never reject a steady stationary run (>= 4 consecutive low-speed frames) as an apex
        r_lo = max(0, t - 2)
        r_hi = min(n, t + 3)
        if int(np.sum((lowest_foot_speed[r_lo:r_hi] < 0.60) & (lowest_foot_vis[r_lo:r_hi] >= 0.40))) >= 4:
            continue

        pre_lo = max(0, t - flank_win)
        post_hi = min(n, t + flank_win + 1)
        pre_anc = stab_low_y[pre_lo:t][anchor_mask[pre_lo:t]]
        post_anc = stab_low_y[t + 1:post_hi][anchor_mask[t + 1:post_hi]]
        if len(pre_anc) >= 1 and len(post_anc) >= 1:
            pre_ref = float(np.percentile(pre_anc, 80))
            post_ref = float(np.percentile(post_anc, 80))
            # Must sit clearly higher (smaller Y) than BOTH preceding and succeeding floor contacts
            flank_ref = min(pre_ref, post_ref)
            if (flank_ref - stab_low_y[t]) > 0.13 * canonical_th:
                anchor_mask_clean[t] = False
    if int(anchor_mask_clean.sum()) >= 3:
        anchor_mask = anchor_mask_clean

    floor_y_px = _bidirectional_camera_floor_line(anchor_mask, lowest_foot_xy, transforms_full)

    # Pass 2 refinement: drop isolated brief anchors floating > 0.12 torso-heights above Pass 1 floor
    low_h_pass1 = (floor_y_px - lowest_foot_xy[:, 1]) / torso_h_ref_px
    anchor_mask_p2 = anchor_mask & (low_h_pass1 < 0.12) & (low_h_pass1 > -0.22)
    if int(anchor_mask_p2.sum()) >= 3:
        floor_y_px = _bidirectional_camera_floor_line(anchor_mask_p2, lowest_foot_xy, transforms_full)
        anchor_mask = anchor_mask_p2

    # 5. Pelvis & foot elevations above estimated floor line (in torso-height units)
    l_foot_h = (floor_y_px - l_sole_px[:, 1]) / torso_h_ref_px
    r_foot_h = (floor_y_px - r_sole_px[:, 1]) / torso_h_ref_px
    pelvis_above_floor = (floor_y_px - pelvis_px[:, 1]) / torso_h_ref_px

    # Remove tiny residual constant bias on anchored feet so planted feet average 0.00
    anc_low_h = np.minimum(l_foot_h[anchor_mask], r_foot_h[anchor_mask])
    if len(anc_low_h) > 0:
        foot_zero_bias = float(np.median(anc_low_h))
        l_foot_h = l_foot_h - foot_zero_bias
        r_foot_h = r_foot_h - foot_zero_bias

    # Standing pelvis baseline above floor: upright anchored frames (mean knee > 148 deg)
    mean_knee = 0.5 * (l_knee_deg + r_knee_deg)
    upright_mask = anchor_mask & (mean_knee >= 148.0) & (np.abs(v_pelvis_comp[:, 1]) < 0.60)
    if int(upright_mask.sum()) >= 3:
        pelvis_baseline_th = float(np.median(pelvis_above_floor[upright_mask]))
    elif int(anchor_mask.sum()) >= 3:
        pelvis_baseline_th = float(np.percentile(pelvis_above_floor[anchor_mask], 60))
    else:
        pelvis_baseline_th = float(np.median(pelvis_above_floor))

    pelvis_h_raw = pelvis_above_floor - pelvis_baseline_th
    pelvis_h_smooth = _safe_savgol(pelvis_h_raw, win=5, poly=2)
    l_foot_h_smooth = _safe_savgol(l_foot_h, win=5, poly=2)
    r_foot_h_smooth = _safe_savgol(r_foot_h, win=5, poly=2)

    # Smoothed pelvis vertical velocity & acceleration (torso-heights/s & /s^2)
    vy_pel = np.gradient(pelvis_h_smooth, ts) if n >= 3 else np.zeros(n)
    ay_pel = np.gradient(vy_pel, ts) if n >= 3 else np.zeros(n)

    # 6. Jump detection via hysteresis seed-and-grow + ballistic physics check
    #    (cleanly distinguishes real jumps/hops from 1-leg knee lifts AND perspective walking!)
    min_foot_h = np.minimum(l_foot_h_smooth, r_foot_h_smooth)
    both_feet_vis = (l_foot_vis >= 0.30) & (r_foot_vis >= 0.30)

    # Seed frames: unmistakable airborne frames
    seed_air = np.zeros(n, dtype=bool)
    for t in range(n):
        if both_feet_vis[t]:
            # BOTH feet clearly off floor AND pelvis elevated above standing baseline
            if min_foot_h[t] > 0.13 and pelvis_h_smooth[t] > 0.09:
                seed_air[t] = True
            # Or tuck/squat hop where BOTH feet clear floor markedly while knees bend open!
            elif min_foot_h[t] > 0.17 and pelvis_h_smooth[t] > -0.02:
                seed_air[t] = True
        else:
            if pelvis_h_smooth[t] > 0.24 and ay_pel[t] < -1.5:
                seed_air[t] = True

    # Grow mask: exact liftoff to touchdown extent around seeds
    grow_air = np.zeros(n, dtype=bool)
    for t in range(n):
        if both_feet_vis[t]:
            if min_foot_h[t] > 0.075 and pelvis_h_smooth[t] > -0.10:
                grow_air[t] = True
        else:
            if pelvis_h_smooth[t] > 0.10:
                grow_air[t] = True

    # Keep only connected components of grow_air that contain at least one seed_air frame
    airborne_mask = np.zeros(n, dtype=bool)
    t = 0
    while t < n:
        if grow_air[t]:
            j = t
            while j < n and grow_air[j]:
                j += 1
            if np.any(seed_air[t:j]):
                airborne_mask[t:j] = True
            t = j
        else:
            t += 1

    # Bridge tiny <= 1-frame noise dips inside a jump (do NOT merge consecutive distinct hops!)
    t = 0
    while t < n:
        if not airborne_mask[t]:
            j = t
            while j < n and not airborne_mask[j]:
                j += 1
            if t > 0 and j < n and (j - t) <= 1:
                airborne_mask[t:j] = True
            t = j
        else:
            t += 1

    # Extract jump intervals [takeoff_frame, landing_frame] & validate ballistic jump dynamics
    raw_jumps: list[tuple[int, int]] = []
    t = 0
    while t < n:
        if airborne_mask[t]:
            j = t
            while j < n and airborne_mask[j]:
                j += 1
            dur_frames = j - t
            land_idx = min(j, n - 1)
            dur_sec = float(ts[land_idx] - ts[t])
            trunc_end = (j >= n)

            up_lo = max(0, t - 3)
            up_hi = min(n, j)
            peak_up_vy = float(np.max(vy_pel[up_lo:up_hi])) if up_hi > up_lo else 0.0
            dn_lo = t
            dn_hi = min(n, j + 3)
            peak_dn_vy = float(np.min(vy_pel[dn_lo:dn_hi])) if dn_hi > dn_lo else 0.0
            min_ay = float(np.min(ay_pel[t:j])) if j > t else 0.0
            max_min_foot = float(np.max(min_foot_h[t:j])) if j > t else 0.0
            # Foot upward/downward velocity also captures squat-tuck hops where pelvis rises less than knees/feet!
            vy_minf = np.gradient(min_foot_h, ts) if n >= 3 else np.zeros(n)
            foot_up_vy = float(np.max(vy_minf[up_lo:up_hi])) if up_hi > up_lo else 0.0
            foot_dn_vy = float(np.min(vy_minf[dn_lo:dn_hi])) if dn_hi > dn_lo else 0.0

            if not trunc_end:
                pel_ballistic = (peak_up_vy >= 0.55 and peak_dn_vy <= -0.50 and min_ay <= -1.2)
                tuck_hop_ballistic = (max_min_foot >= 0.17 and foot_up_vy >= 0.70 and foot_dn_vy <= -0.65)
                is_ballistic = (pel_ballistic or tuck_hop_ballistic) and (dur_sec <= 0.75)
            else:
                is_ballistic = (peak_up_vy >= 1.15 and max_min_foot >= 0.20 and dur_sec <= 0.65)

            if dur_frames >= 3 and dur_sec >= 0.07 and is_ballistic:
                raw_jumps.append((t, land_idx))
            else:
                airborne_mask[t:j] = False
            t = j
        else:
            t += 1

    # 7. Segment each jump into prep / takeoff / ascent / apex / descent / landing / recovery
    phases = ["grounded"] * n
    jump_segments: list[dict[str, Any]] = []
    prep_look = max(4, int(round(0.32 * eff_fps)))
    rec_look = max(4, int(round(0.36 * eff_fps)))

    for jid, (takeoff_f, landing_f) in enumerate(raw_jumps, start=1):
        truncated_landing = (landing_f == n - 1 and airborne_mask[n - 1])
        flight_end = landing_f if truncated_landing else max(takeoff_f, landing_f - 1)

        # Apex: highest combined pelvis + mean foot elevation in flight
        flight_slice = np.arange(takeoff_f, flight_end + 1)
        apex_scores = pelvis_h_smooth[flight_slice] + 0.25 * (l_foot_h_smooth[flight_slice] + r_foot_h_smooth[flight_slice])
        apex_f = int(flight_slice[int(np.argmax(apex_scores))])
        peak_h = float(pelvis_h_smooth[apex_f])

        # Preparation: countermovement crouch leading into takeoff
        prev_limit = jump_segments[-1]["recovery_frame"] + 1 if jump_segments else 0
        search_lo = max(prev_limit, takeoff_f - prep_look)
        if takeoff_f > search_lo:
            crouch_f = int(search_lo + np.argmin(pelvis_h_smooth[search_lo:takeoff_f]))
            prep_f = crouch_f
            while prep_f > search_lo and (vy_pel[prep_f] < -0.05 or pelvis_h_smooth[prep_f - 1] > pelvis_h_smooth[prep_f] + 0.005):
                prep_f -= 1
            prep_f = min(prep_f, max(search_lo, takeoff_f - 2))
        else:
            prep_f = takeoff_f

        # Recovery: landing shock absorption dip + rebound after touchdown (reserving prep room before next jump)
        if jid < len(raw_jumps):
            next_limit = max(landing_f, raw_jumps[jid][0] - 4)
        else:
            next_limit = n - 1
        search_hi = min(next_limit, landing_f + rec_look)
        truncated_recovery = False
        if truncated_landing:
            recovery_f = n - 1
            truncated_recovery = True
        elif search_hi > landing_f:
            absorb_f = int(landing_f + np.argmin(pelvis_h_smooth[landing_f:search_hi + 1]))
            recovery_f = absorb_f
            while recovery_f < search_hi and (vy_pel[recovery_f] > 0.05 or pelvis_h_smooth[recovery_f] < -0.06):
                recovery_f += 1
            recovery_f = max(recovery_f, min(search_hi, landing_f + 2))
            if recovery_f == n - 1 and pelvis_h_smooth[n - 1] < -0.10:
                truncated_recovery = True
        else:
            recovery_f = landing_f
            truncated_recovery = True

        # Assign per-frame phase labels cleanly
        for f in range(prep_f, takeoff_f):
            if phases[f] == "grounded":
                phases[f] = "preparation"

        phases[takeoff_f] = "takeoff"
        # Apex window: apex frame (and immediate neighbors >= 93% of peak strictly inside flight)
        apex_lo = apex_f
        apex_hi = apex_f
        if apex_f - 1 > takeoff_f and pelvis_h_smooth[apex_f - 1] >= 0.93 * peak_h:
            apex_lo = apex_f - 1
        if apex_f + 1 < flight_end and pelvis_h_smooth[apex_f + 1] >= 0.93 * peak_h:
            apex_hi = apex_f + 1

        for f in range(takeoff_f + 1, apex_lo):
            phases[f] = "ascent"
        for f in range(apex_lo, apex_hi + 1):
            phases[f] = "apex"
        for f in range(apex_hi + 1, flight_end + 1):
            phases[f] = "descent"

        if not truncated_landing:
            phases[landing_f] = "landing"
            # Optional 2nd landing impact frame if pelvis still decelerating sharply downward
            land_end = landing_f
            if landing_f + 1 <= recovery_f and vy_pel[landing_f + 1] < -0.30:
                phases[landing_f + 1] = "landing"
                land_end = landing_f + 1
            for f in range(land_end + 1, recovery_f + 1):
                phases[f] = "recovery"

        jump_segments.append({
            "jump_id": jid,
            "prep_frame": int(prep_f),
            "takeoff_frame": int(takeoff_f),
            "apex_frame": int(apex_f),
            "landing_frame": int(landing_f),
            "recovery_frame": int(recovery_f),
            "prep_t": round(float(ts[prep_f]), 4),
            "takeoff_t": round(float(ts[takeoff_f]), 4),
            "apex_t": round(float(ts[apex_f]), 4),
            "landing_t": round(float(ts[landing_f]), 4),
            "recovery_t": round(float(ts[recovery_f]), 4),
            "source_prep_t": round(float(src_ts[prep_f]), 4),
            "source_takeoff_t": round(float(src_ts[takeoff_f]), 4),
            "source_apex_t": round(float(src_ts[apex_f]), 4),
            "source_landing_t": round(float(src_ts[landing_f]), 4),
            "source_recovery_t": round(float(src_ts[recovery_f]), 4),
            "peak_height_norm": round(peak_h, 4),
            "airtime_sec": round(float(ts[landing_f] - ts[takeoff_f]), 4),
            "truncated_landing": bool(truncated_landing),
            "truncated_recovery": bool(truncated_recovery),
        })

    # 8. Per-foot contact state classification ("planted" | "stepping" | "airborne")
    l_planted_raw = [False] * n
    r_planted_raw = [False] * n
    flight_phases = {"takeoff", "ascent", "apex", "descent"}

    for t in range(n):
        if phases[t] in flight_phases:
            l_planted_raw[t] = False
            r_planted_raw[t] = False
        else:
            l_planted_raw[t] = bool(l_foot_h_smooth[t] <= 0.105 and l_speed_norm[t] <= 0.95)
            r_planted_raw[t] = bool(r_foot_h_smooth[t] <= 0.105 and r_speed_norm[t] <= 0.95)

    # Debounce 1-frame contact glitches on non-flight frames
    l_planted_clean = _smooth_binary_runs(l_planted_raw)
    r_planted_clean = _smooth_binary_runs(r_planted_raw)

    foot_contacts: list[dict[str, Any]] = []
    for t in range(n):
        ph = phases[t]
        if ph in flight_phases:
            l_pl = False
            r_pl = False
            l_st = "airborne"
            r_st = "airborne"
        else:
            l_pl = bool(l_planted_clean[t])
            r_pl = bool(r_planted_clean[t])
            # On landing or grounded frames with low pelvis & low foot, guarantee supporting foot isn't dropped
            if not l_pl and not r_pl and pelvis_h_smooth[t] < 0.08 and min_foot_h[t] < 0.10:
                if l_foot_h_smooth[t] <= r_foot_h_smooth[t]:
                    l_pl = True
                else:
                    r_pl = True
            l_st = "planted" if l_pl else "stepping"
            r_st = "planted" if r_pl else "stepping"

        foot_contacts.append({
            "left_state": l_st,
            "right_state": r_st,
            "left_planted": l_pl,
            "right_planted": r_pl,
            "phase": ph,
            "left_height_norm": round(float(l_foot_h_smooth[t]), 4),
            "right_height_norm": round(float(r_foot_h_smooth[t]), 4),
            "left_speed_norm": round(float(l_speed_norm[t]), 4),
            "right_speed_norm": round(float(r_speed_norm[t]), 4),
        })

    # Summary statistics for tracking_report.json
    inliers_arr = np.array([c["bg_inliers"] for c in camera_motion[1:]], dtype=np.float64) if n > 1 else np.array([0.0])
    cum_dx = float(sum(c["dx_px"] for c in camera_motion))
    cum_dy = float(sum(c["dy_px"] for c in camera_motion))
    state_counts = {
        "left": {s: sum(1 for fc in foot_contacts if fc["left_state"] == s) for s in ("planted", "stepping", "airborne")},
        "right": {s: sum(1 for fc in foot_contacts if fc["right_state"] == s) for s in ("planted", "stepping", "airborne")},
        "phases": {
            p: sum(1 for fc in foot_contacts if fc["phase"] == p)
            for p in ("grounded", "preparation", "takeoff", "ascent", "apex", "descent", "landing", "recovery")
        },
    }

    return {
        "camera_motion": camera_motion,
        "pelvis_height_norm": [round(float(v), 4) for v in pelvis_h_smooth],
        "root_x_comp_norm": [round(float(v), 4) for v in root_x_comp],
        "floor_y_norm": [round(float(y / full_h), 4) for y in floor_y_px],
        "foot_contacts": foot_contacts,
        "jump_segments": jump_segments,
        "summary": {
            "effective_fps": round(eff_fps, 4),
            "canonical_torso_height_px": round(canonical_th, 2),
            "pelvis_baseline_above_floor_th": round(pelvis_baseline_th, 4),
            "pelvis_height_norm_range": [round(float(np.min(pelvis_h_smooth)), 4), round(float(np.max(pelvis_h_smooth)), 4)],
            "camera_cumulative_pan_px": [round(cum_dx, 2), round(cum_dy, 2)],
            "camera_scale_range": [round(float(np.min(cum_scale)), 4), round(float(np.max(cum_scale)), 4)],
            "camera_mean_bg_inliers": round(float(np.mean(inliers_arr)), 1),
            "floor_anchor_frames": int(anchor_mask.sum()),
            "jump_count": len(jump_segments),
            "foot_state_counts": state_counts,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone camera motion, ground-plane & jump analyzer for Emote #23.")
    p.add_argument("--video", required=True, help="Video file covering the tracked segment (or full video)")
    p.add_argument("--motion-json", required=True, help="Input motion_data.json")
    p.add_argument("--out-json", required=True, help="Output JSON (camera & jump analysis or updated motion_data)")
    p.add_argument("--merge-into-motion", action="store_true", help="Write full merged motion_data.json instead of standalone analysis")
    args = p.parse_args()

    with open(args.motion_json, "r", encoding="utf-8") as f:
        md = json.load(f)

    start_f = int(md.get("start_frame", 0))
    end_f = int(md.get("end_frame", len(md["image_landmarks"]) - 1))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")
    frames_bgr: list[np.ndarray] = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if start_f <= idx <= end_f:
            frames_bgr.append(fr)
        idx += 1
    cap.release()

    ilm = np.asarray(md["image_landmarks"], dtype=np.float64)
    wlm = np.asarray(md["world_landmarks"], dtype=np.float64)
    vis = np.asarray(md["visibility"], dtype=np.float64)
    n = min(len(frames_bgr), len(ilm))
    frames_bgr = frames_bgr[:n]
    ilm, wlm, vis = ilm[:n], wlm[:n], vis[:n]

    fps = float(md.get("fps", 30.0))
    ts = md.get("frame_timestamps_sec") or [round(i / fps, 6) for i in range(n)]
    src_ts = md.get("source_timestamps_sec") or [round((start_f + i) / fps, 6) for i in range(n)]

    all_boxes = None
    if "person_a_bbox" in md:
        all_boxes = [[md["person_a_bbox"][t]] for t in range(n)]

    res = analyze_camera_and_jumps(
        frames_bgr=frames_bgr,
        image_landmarks=ilm,
        world_landmarks=wlm,
        visibility=vis,
        frame_timestamps_sec=ts[:n],
        source_timestamps_sec=src_ts[:n],
        all_person_bboxes=all_boxes,
    )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    if args.merge_into_motion:
        for k in ("camera_motion", "pelvis_height_norm", "root_x_comp_norm", "floor_y_norm", "foot_contacts", "jump_segments"):
            md[k] = res[k]
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(md, f)
    else:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    print(json.dumps({"summary": res["summary"], "jump_segments": res["jump_segments"]}, indent=2))


if __name__ == "__main__":
    main()
