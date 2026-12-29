#!/usr/bin/env python3
"""
Emote #23 Side-by-Side Visual Comparison Renderer & Audit Contact-Sheet Generator.

Renders the exact baked Roblox R15 FBX animation (from export_preview_data23.py JSON)
from a FIXED camera angle aligned to the reference view (camera never drifts/orbits,
so jumps, floating, foot sliding, and root drift stay clearly visible):
  - Studio floor grid + vertical height reference pole (0.0m .. 2.0m)
  - Jump-responsive root contact shadow
  - 3-state foot contact markers (planted = emerald, stepping = amber, airborne = violet + drop-line)
  - Solid-shaded 16-bone R15 blocks + optional skeleton overlay
  - Per-frame HUD: timestamp, frame index, jump phase badge, per-foot state & sole height, root Y

Subcommands:
  sheet  Multi-timestamp audit contact sheet (REF vs R15, or REF vs BASELINE vs FINAL)
  video  Synchronized comparison_preview.mp4 (REF | BASELINE | FINAL, H.264 yuv420p, NO audio)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

LIGHT_DIR = np.array([0.45, 0.85, 0.55], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

CUBE_FACES = [
    (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
    (2, 6, 7, 3), (0, 3, 7, 4), (1, 5, 6, 2),
]

SIGNS = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
], dtype=np.float64)

# BGR colors for 8 jump phases
PHASE_STYLE: dict[str, tuple[str, tuple[int, int, int], tuple[int, int, int]]] = {
    "grounded":    ("GROUNDED", (55, 62, 74),   (210, 220, 232)),
    "preparation": ("PREP",     (35, 120, 195), (255, 248, 235)),
    "takeoff":     ("TAKEOFF",  (30, 115, 235), (255, 250, 240)),
    "ascent":      ("ASCENT",   (205, 145, 35), (255, 252, 245)),
    "apex":        ("APEX",     (210, 70, 175), (255, 245, 255)),
    "descent":     ("DESCENT",  (195, 165, 35), (255, 252, 245)),
    "landing":     ("LANDING",  (85, 165, 45),  (245, 255, 245)),
    "recovery":    ("RECOVERY", (135, 155, 55), (245, 255, 250)),
}

# BGR colors for 3-state foot markers
FOOT_STATE_BGR: dict[str, tuple[int, int, int]] = {
    "planted":  (110, 235, 80),   # Emerald
    "stepping": (45, 175, 250),   # Amber/Orange
    "airborne": (245, 130, 195),  # Violet/Magenta
}


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    v = int(hex_str.lstrip("#"), 16)
    return (v & 255, (v >> 8) & 255, (v >> 16) & 255)


def shade_bgr(bgr: tuple[int, int, int], intensity: float) -> tuple[int, int, int]:
    k = max(0.30, min(1.22, intensity))
    return (min(255, int(bgr[0] * k)), min(255, int(bgr[1] * k)), min(255, int(bgr[2] * k)))


def make_camera(yaw: float, pitch: float, dist: float, target_y: float = 0.96):
    target = np.array([0.0, target_y, 0.0], dtype=np.float64)
    cam_pos = np.array([
        dist * math.cos(pitch) * math.sin(yaw),
        target_y + dist * math.sin(pitch),
        dist * math.cos(pitch) * math.cos(yaw),
    ], dtype=np.float64)
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return cam_pos, right, up, fwd


def project_pts(pts: np.ndarray, cam_pos, right, up, fwd, w: int, h: int, fov: float):
    rel = pts - cam_pos
    z = rel @ fwd
    if np.any(z < 0.08):
        return None
    x = rel @ right
    y = rel @ up
    sx = w * 0.5 + (x / z) * fov
    sy = h * 0.5 - (y / z) * fov
    return np.stack([sx, sy, z], axis=-1)


def fit_frame_to_panel(frame: np.ndarray, pw: int, ph: int, bg_bgr: tuple[int, int, int] = (14, 16, 22)) -> np.ndarray:
    """Resize reference video frame preserving aspect ratio (letterbox/pillarbox without distortion)."""
    fh, fw = frame.shape[:2]
    scale = min(pw / max(fw, 1), ph / max(fh, 1))
    nw = max(1, int(round(fw * scale)))
    nh = max(1, int(round(fh * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((ph, pw, 3), bg_bgr, dtype=np.uint8)
    ox = (pw - nw) // 2
    oy = (ph - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def draw_phase_pill(img: np.ndarray, phase: str, right_x: int, top_y: int, font_scale: float = 0.44) -> None:
    label, bg_col, fg_col = PHASE_STYLE.get(phase, PHASE_STYLE["grounded"])
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    pad_x, pad_y = 7, 4
    x2 = right_x
    x1 = max(2, x2 - tw - pad_x * 2)
    y1 = top_y
    y2 = y1 + th + pad_y * 2
    cv2.rectangle(img, (x1, y1), (x2, y2), bg_col, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
    cv2.putText(img, label, (x1 + pad_x, y2 - pad_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg_col, 1, cv2.LINE_AA)


def _get_frame_time(anim_data: dict, frame_idx: int) -> float:
    ts = anim_data.get("timestamps")
    if isinstance(ts, list) and frame_idx < len(ts):
        return float(ts[frame_idx])
    fps = float(anim_data.get("fps", 30.0) or 30.0)
    return frame_idx / fps


def _get_foot_states(anim_data: dict, frame_idx: int, lf_y: float, rf_y: float) -> tuple[str, str]:
    fs = anim_data.get("foot_states")
    if isinstance(fs, list) and frame_idx < len(fs) and len(fs[frame_idx]) >= 2:
        return str(fs[frame_idx][0]), str(fs[frame_idx][1])
    fc = anim_data.get("foot_contacts")
    if isinstance(fc, list) and frame_idx < len(fc) and len(fc[frame_idx]) >= 2:
        ls = "planted" if fc[frame_idx][0] > 0.5 else ("airborne" if lf_y > 0.08 and rf_y > 0.08 else "stepping")
        rs = "planted" if fc[frame_idx][1] > 0.5 else ("airborne" if lf_y > 0.08 and rf_y > 0.08 else "stepping")
        return ls, rs
    both_air = lf_y > 0.08 and rf_y > 0.08
    return (
        "airborne" if both_air else ("planted" if lf_y < 0.03 else "stepping"),
        "airborne" if both_air else ("planted" if rf_y < 0.03 else "stepping"),
    )


def _draw_dashed_line(img: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], color: tuple[int, int, int], thickness: int = 1, dash_px: int = 6) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 2:
        return
    steps = max(1, int(dist // dash_px))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        a = (int(p0[0] + dx * t0), int(p0[1] + dy * t0))
        b = (int(p0[0] + dx * t1), int(p0[1] + dy * t1))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def render_r15_panel(
    anim_data: dict,
    frame_idx: int,
    w: int = 420,
    h: int = 720,
    yaw: float = 0.0,
    pitch: float = 0.06,
    dist: float = 3.15,
    target_y: float = 0.96,
    show_skeleton: bool = False,
    label: str = "Roblox R15",
    accent_bgr: tuple[int, int, int] = (240, 180, 50),
    tint_torso_hex: str | None = None,
) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Neutral studio vertical gradient background (dark charcoal-slate)
    ys = np.linspace(0.0, 1.0, h)[:, None]
    bg_top = np.array([42, 34, 28], dtype=np.float64)
    bg_bot = np.array([20, 16, 13], dtype=np.float64)
    grad = (bg_top * (1.0 - ys) + bg_bot * ys).astype(np.uint8)
    img[:, :, :] = grad[:, None, :]

    cam_pos, right, up, fwd = make_camera(yaw, pitch, dist, target_y=target_y)
    fov = min(w, h) * 0.92

    # Floor grid (y = 0)
    for g in np.linspace(-1.6, 1.6, 9):
        col = (95, 76, 52) if abs(g) < 0.01 else (48, 42, 36)
        for p_pair in (np.array([[g, 0.0, -1.6], [g, 0.0, 1.6]]), np.array([[-1.6, 0.0, g], [1.6, 0.0, g]])):
            pp = project_pts(p_pair, cam_pos, right, up, fwd, w, h, fov)
            if pp is not None:
                cv2.line(img, (int(pp[0, 0]), int(pp[0, 1])), (int(pp[1, 0]), int(pp[1, 1])), col, 1, cv2.LINE_AA)

    # Vertical height reference pole at back-left (x=-1.15, z=-1.10, y=0.0..2.0m)
    pole_x, pole_z = -1.15, -1.10
    p_pole = project_pts(np.array([[pole_x, 0.0, pole_z], [pole_x, 2.0, pole_z]]), cam_pos, right, up, fwd, w, h, fov)
    if p_pole is not None:
        cv2.line(img, (int(p_pole[0, 0]), int(p_pole[0, 1])), (int(p_pole[1, 0]), int(p_pole[1, 1])), (78, 86, 102), 1, cv2.LINE_AA)
        for hm in (0.0, 0.5, 1.0, 1.5, 2.0):
            ptick = project_pts(np.array([[pole_x, hm, pole_z], [pole_x + 0.09, hm, pole_z]]), cam_pos, right, up, fwd, w, h, fov)
            if ptick is not None:
                t0 = (int(ptick[0, 0]), int(ptick[0, 1]))
                t1 = (int(ptick[1, 0]), int(ptick[1, 1]))
                cv2.line(img, t0, t1, (110, 120, 140), 1, cv2.LINE_AA)
                if w >= 300:
                    cv2.putText(img, f"{hm:.1f}m", (max(4, t0[0] - 32), t0[1] + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (130, 140, 160), 1, cv2.LINE_AA)

    frame_bones = anim_data["frames"][frame_idx]
    bones = anim_data["bones"]
    boxes = anim_data["boxes"]
    jump_phases = anim_data.get("jump_phases") or []
    phase = str(jump_phases[frame_idx]) if frame_idx < len(jump_phases) else "grounded"

    # Build evaluated bone frames
    evals = []
    for i in range(len(bones)):
        a = frame_bones[i]
        head = np.array(a[0:3], dtype=np.float64)
        tail = np.array(a[3:6], dtype=np.float64)
        ax_x = np.array(a[6:9], dtype=np.float64)
        ax_x /= max(np.linalg.norm(ax_x), 1e-8)
        ax_y = tail - head
        ax_y /= max(np.linalg.norm(ax_y), 1e-8)
        ax_z = np.cross(ax_x, ax_y)
        ax_z /= max(np.linalg.norm(ax_z), 1e-8)
        ax_x = np.cross(ax_y, ax_z)
        ax_x /= max(np.linalg.norm(ax_x), 1e-8)
        evals.append((head, tail, 0.5 * (head + tail), ax_x, ax_y, ax_z))

    b_map = {n: i for i, n in enumerate(bones)}
    root_head = evals[0][0]
    root_y = float(root_head[1])

    # Sole heights (prefer exact exported fbx_foot_sole_y if present)
    fbx_soles = anim_data.get("fbx_foot_sole_y")
    if isinstance(fbx_soles, list) and frame_idx < len(fbx_soles):
        lf_y, rf_y = float(fbx_soles[frame_idx][0]), float(fbx_soles[frame_idx][1])
    else:
        lf_y = min(evals[b_map["LeftFoot"]][0][1], evals[b_map["LeftFoot"]][1][1]) - 0.04
        rf_y = min(evals[b_map["RightFoot"]][0][1], evals[b_map["RightFoot"]][1][1]) - 0.04

    l_state, r_state = _get_foot_states(anim_data, frame_idx, lf_y, rf_y)

    # Jump-responsive contact shadow under root
    jump_lift = max(0.0, root_y - 0.96)
    sh_scale = max(0.55, 1.0 - jump_lift * 0.65)
    sh_alpha = max(0.18, 0.46 - jump_lift * 0.40)
    ang = np.linspace(0, 2 * math.pi, 20, endpoint=False)
    sh_3d = np.stack([
        root_head[0] + np.cos(ang) * 0.34 * sh_scale,
        np.full_like(ang, 0.002),
        root_head[2] + np.sin(ang) * 0.25 * sh_scale,
    ], axis=-1)
    sh_p = project_pts(sh_3d, cam_pos, right, up, fwd, w, h, fov)
    if sh_p is not None:
        overlay = img.copy()
        cv2.fillPoly(overlay, [sh_p[:, :2].astype(np.int32)], (8, 8, 10))
        cv2.addWeighted(overlay, sh_alpha, img, 1.0 - sh_alpha, 0, img)

    # 3-state Foot contact rings & airborne drop lines on floor
    for fname, state, sole_y in (("LeftFoot", l_state, lf_y), ("RightFoot", r_state, rf_y)):
        fi = b_map[fname]
        fhead, ftail, fmid, *_ = evals[fi]
        ring_col = FOOT_STATE_BGR.get(state, FOOT_STATE_BGR["planted"])
        ring_3d = np.stack([
            fmid[0] + np.cos(ang) * 0.11,
            np.full_like(ang, 0.004),
            fmid[2] + np.sin(ang) * 0.14,
        ], axis=-1)
        rp = project_pts(ring_3d, cam_pos, right, up, fwd, w, h, fov)
        if rp is not None:
            pts2d = rp[:, :2].astype(np.int32)
            if state == "planted":
                ov = img.copy()
                cv2.fillPoly(ov, [pts2d], ring_col)
                cv2.addWeighted(ov, 0.22, img, 0.78, 0, img)
                cv2.polylines(img, [pts2d], True, ring_col, 2, cv2.LINE_AA)
            else:
                cv2.polylines(img, [pts2d], True, ring_col, 1, cv2.LINE_AA)
        if state in ("airborne", "stepping") and sole_y > 0.025:
            drop_p = project_pts(
                np.array([[fmid[0], max(0.004, fmid[1] - 0.04), fmid[2]], [fmid[0], 0.004, fmid[2]]]),
                cam_pos, right, up, fwd, w, h, fov,
            )
            if drop_p is not None:
                _draw_dashed_line(
                    img,
                    (int(drop_p[0, 0]), int(drop_p[0, 1])),
                    (int(drop_p[1, 0]), int(drop_p[1, 1])),
                    ring_col,
                    thickness=2 if state == "airborne" else 1,
                    dash_px=5,
                )

    # Collect 3D box quads
    quads = []

    def add_box(center, ax_x, ax_y, ax_z, sx, sy, sz, color_hex):
        bgr = hex_to_bgr(color_hex)
        half = np.array([sx * 0.5, sy * 0.5, sz * 0.5])
        basis = np.stack([ax_x, ax_y, ax_z], axis=0)
        verts = center + (SIGNS * half) @ basis
        for f_idx in CUBE_FACES:
            v4 = verts[list(f_idx)]
            n = np.cross(v4[1] - v4[0], v4[2] - v4[0])
            nl = np.linalg.norm(n)
            if nl < 1e-8:
                continue
            n /= nl
            pp = project_pts(v4, cam_pos, right, up, fwd, w, h, fov)
            if pp is None:
                continue
            area = (pp[1, 0] - pp[0, 0]) * (pp[2, 1] - pp[0, 1]) - (pp[1, 1] - pp[0, 1]) * (pp[2, 0] - pp[0, 0])
            if area >= 0:
                continue
            lit = 0.44 + 0.62 * max(0.0, float(np.dot(n, LIGHT_DIR)))
            quads.append((float(pp[:, 2].mean()), pp[:, :2].astype(np.int32), shade_bgr(bgr, lit)))

    for i, bname in enumerate(bones):
        box = boxes[i]
        if not box:
            continue
        head, tail, mid, ax_x, ax_y, ax_z = evals[i]
        sx, sz, sy = box["size"]
        col_hex = tint_torso_hex if (tint_torso_hex and (bname == "UpperTorso" or bname.endswith("UpperArm"))) else box["color"]
        add_box(mid, ax_x, ax_y, ax_z, sx, sy, sz, col_hex)
        if bname == "Head":
            visor_pos = mid + ax_z * 0.125 + ax_y * 0.01
            add_box(visor_pos, ax_x, ax_y, ax_z, 0.16, 0.06, 0.025, "#111827")

    quads.sort(key=lambda x: x[0], reverse=True)
    for _, poly, col in quads:
        cv2.fillPoly(img, [poly], col, cv2.LINE_AA)
        cv2.polylines(img, [poly], True, (20, 20, 24), 1, cv2.LINE_AA)

    if show_skeleton:
        for head, tail, *_ in evals:
            pp = project_pts(np.stack([head, tail], axis=0), cam_pos, right, up, fwd, w, h, fov)
            if pp is not None:
                p0, p1 = (int(pp[0, 0]), int(pp[0, 1])), (int(pp[1, 0]), int(pp[1, 1]))
                cv2.line(img, p0, p1, (120, 245, 160), 2, cv2.LINE_AA)
                cv2.circle(img, p0, 3, (60, 210, 255), -1, cv2.LINE_AA)

    # Top Header HUD bar
    bar_h = 36 if w >= 300 else 28
    cv2.rectangle(img, (0, 0), (w, bar_h), (14, 16, 22), -1)
    t_sec = _get_frame_time(anim_data, frame_idx)
    if w >= 300:
        cv2.putText(img, f"{label} | f{frame_idx:03d} ({t_sec:05.2f}s)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, accent_bgr, 1, cv2.LINE_AA)
        draw_phase_pill(img, phase, w - 8, 7, font_scale=0.42)
    else:
        cv2.putText(img, f"{label} f{frame_idx:03d}", (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, accent_bgr, 1, cv2.LINE_AA)
        draw_phase_pill(img, phase, w - 4, 4, font_scale=0.33)

    # Bottom Telemetry HUD bar (foot states + sole Y + root elevation)
    bot_h = 28 if w >= 300 else 22
    cv2.rectangle(img, (0, h - bot_h), (w, h), (14, 16, 22), -1)
    if w >= 300:
        l_short = l_state[:3].upper()
        r_short = r_state[:3].upper()
        cv2.putText(img, f"L:{l_short}({lf_y*100:+.0f}cm)", (10, h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, FOOT_STATE_BGR.get(l_state, (200, 200, 200)), 1, cv2.LINE_AA)
        cv2.putText(img, f"R:{r_short}({rf_y*100:+.0f}cm)", (155, h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, FOOT_STATE_BGR.get(r_state, (200, 200, 200)), 1, cv2.LINE_AA)
        cv2.putText(img, f"Root:{root_y:.2f}m", (305, h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 205, 220), 1, cv2.LINE_AA)
    else:
        cv2.putText(img, f"L:{l_state[0].upper()}({lf_y*100:+.0f}) R:{r_state[0].upper()}({rf_y*100:+.0f}) Y:{root_y:.2f}",
                    (5, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (195, 205, 220), 1, cv2.LINE_AA)
    return img


def _load_video_segment(video_path: str, n_needed: int, start_frame: int | None, meta_start: int | None) -> tuple[list[np.ndarray], int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open reference video: {video_path}")
    total_vframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if start_frame is not None:
        eff_start = max(0, int(start_frame))
    else:
        cand = int(meta_start) if isinstance(meta_start, (int, float)) else 0
        # If the input video is already trimmed to the emote segment (e.g. tracking_preview.mp4),
        # start at 0 rather than seeking past EOF.
        if cand > 0 and total_vframes > 0 and total_vframes < cand + max(1, n_needed // 2):
            eff_start = 0
        else:
            eff_start = max(0, cand)

    src_frames: list[np.ndarray] = []
    idx = 0
    end_idx = eff_start + n_needed - 1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if eff_start <= idx <= end_idx:
            src_frames.append(fr)
            if len(src_frames) >= n_needed:
                break
        idx += 1
    cap.release()
    if not src_frames:
        raise RuntimeError(f"Loaded 0 frames from {video_path} starting at frame {eff_start} (total={total_vframes}).")
    return src_frames, eff_start


def _pick_sheet_frames(ad: dict, n: int, step: int, explicit_frames: list[int] | None, include_jumps: bool, max_tiles: int) -> list[int]:
    if explicit_frames:
        return [f for f in explicit_frames if 0 <= f < n][:max_tiles]

    picks: set[int] = set(range(0, n, max(1, step)))
    picks.add(n - 1)
    if include_jumps:
        for seg in ad.get("jump_segments") or []:
            if not isinstance(seg, dict):
                continue
            for key in ("prep_frame", "takeoff_frame", "apex_frame", "landing_frame"):
                fv = seg.get(key)
                if isinstance(fv, (int, float)) and 0 <= int(fv) < n:
                    picks.add(int(fv))

    ordered = sorted(picks)
    if len(ordered) <= max_tiles:
        return ordered

    # Keep all jump event frames first, then fill evenly from uniform picks
    must_keep: set[int] = {0, n - 1}
    if include_jumps:
        for seg in ad.get("jump_segments") or []:
            if isinstance(seg, dict):
                for key in ("takeoff_frame", "apex_frame", "landing_frame"):
                    fv = seg.get(key)
                    if isinstance(fv, (int, float)) and 0 <= int(fv) < n:
                        must_keep.add(int(fv))
    rem_budget = max(0, max_tiles - len(must_keep))
    others = [f for f in ordered if f not in must_keep]
    if rem_budget > 0 and others:
        idxs = np.linspace(0, len(others) - 1, min(rem_budget, len(others))).round().astype(int)
        for ix in idxs:
            must_keep.add(others[int(ix)])
    return sorted(must_keep)[:max_tiles]


def make_audit_sheet(
    video_path: str,
    anim_json: str,
    out_img: str,
    baseline_json: str | None = None,
    start_frame: int | None = None,
    label: str = "R15",
    step: int = 16,
    explicit_frames: list[int] | None = None,
    include_jumps: bool = True,
    max_tiles: int = 16,
    yaw: float = 0.0,
    pitch: float = 0.06,
    dist: float = 3.15,
    show_skeleton: bool = False,
) -> None:
    with open(anim_json, "r", encoding="utf-8") as f:
        ad = json.load(f)

    base_ad = None
    if baseline_json and os.path.isfile(baseline_json):
        with open(baseline_json, "r", encoding="utf-8") as f:
            base_ad = json.load(f)

    meta_start = (ad.get("meta") or {}).get("start_frame")
    src_frames, eff_start = _load_video_segment(video_path, ad["frames_count"], start_frame, meta_start)

    n = min(len(src_frames), ad["frames_count"])
    if base_ad:
        n = min(n, base_ad["frames_count"])

    picks = _pick_sheet_frames(ad, n, step, explicit_frames, include_jumps, max_tiles)

    pw, ph = 224, 340
    sub_panels = 3 if base_ad else 2
    cols = 3 if base_ad else 4
    rows = math.ceil(len(picks) / cols)
    tile_w = pw * sub_panels
    sheet = np.full((rows * ph, cols * tile_w, 3), (12, 14, 20), dtype=np.uint8)

    jump_phases = ad.get("jump_phases") or []
    for k, fidx in enumerate(picks):
        r, c = divmod(k, cols)
        t_sec = _get_frame_time(ad, fidx)
        phase = str(jump_phases[fidx]) if fidx < len(jump_phases) else "grounded"

        v = fit_frame_to_panel(src_frames[fidx], pw, ph)
        cv2.rectangle(v, (0, 0), (pw, 28), (14, 16, 22), -1)
        cv2.putText(v, f"REF f{fidx:03d} ({t_sec:.2f}s)", (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 255, 180), 1, cv2.LINE_AA)
        draw_phase_pill(v, phase, pw - 4, 4, font_scale=0.33)

        r15 = render_r15_panel(
            ad, fidx, w=pw, h=ph, yaw=yaw, pitch=pitch, dist=dist,
            show_skeleton=show_skeleton, label=label, accent_bgr=(255, 200, 70),
        )
        if base_ad:
            b15 = render_r15_panel(
                base_ad, fidx, w=pw, h=ph, yaw=yaw, pitch=pitch, dist=dist,
                show_skeleton=show_skeleton, label="BASE", accent_bgr=(175, 180, 195),
                tint_torso_hex="#64748b",
            )
            tile = np.hstack([v, b15, r15])
        else:
            tile = np.hstack([v, r15])

        cv2.rectangle(tile, (0, 0), (tile_w - 1, ph - 1), (70, 76, 92), 1)
        sheet[r * ph:(r + 1) * ph, c * tile_w:(c + 1) * tile_w] = tile

    Path(out_img).parent.mkdir(parents=True, exist_ok=True)
    ext = Path(out_img).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        cv2.imwrite(out_img, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    else:
        cv2.imwrite(out_img, sheet)
    print(
        f"Saved audit sheet: {out_img} ({len(picks)} tiles, start_frame={eff_start}, "
        f"{sheet.shape[1]}x{sheet.shape[0]}, frames={picks})"
    )


def render_comparison_video(
    ref_video_path: str,
    final_anim_json: str,
    out_mp4: str,
    baseline_anim_json: str | None = None,
    start_frame: int | None = None,
    yaw: float = 0.0,
    pitch: float = 0.06,
    dist: float = 3.15,
    show_skeleton: bool = False,
    final_label: str = "FINAL R15",
    baseline_label: str = "BASELINE R15",
) -> None:
    with open(final_anim_json, "r", encoding="utf-8") as f:
        final_ad = json.load(f)

    base_ad = None
    if baseline_anim_json and os.path.isfile(baseline_anim_json):
        with open(baseline_anim_json, "r", encoding="utf-8") as f:
            base_ad = json.load(f)

    meta_start = (final_ad.get("meta") or {}).get("start_frame")
    src_frames, eff_start = _load_video_segment(ref_video_path, final_ad["frames_count"], start_frame, meta_start)

    n = min(len(src_frames), final_ad["frames_count"])
    if base_ad:
        n = min(n, base_ad["frames_count"])

    fps = float(final_ad.get("fps", 30.0) or 30.0)
    pw, ph = 420, 720
    panels = 3 if base_ad else 2
    out_w = pw * panels
    # Ensure even dimensions for H.264 yuv420p
    out_w += out_w % 2
    ph += ph % 2

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(Path(out_mp4).with_suffix(".tmp.mp4"))
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, ph))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter failed to open {tmp}")

    jump_phases = final_ad.get("jump_phases") or []
    frame_conf = final_ad.get("frame_confidence") or []

    for fidx in range(n):
        t_sec = _get_frame_time(final_ad, fidx)
        phase = str(jump_phases[fidx]) if fidx < len(jump_phases) else "grounded"

        ref_panel = fit_frame_to_panel(src_frames[fidx], pw, ph)
        cv2.rectangle(ref_panel, (0, 0), (pw, 36), (14, 16, 22), -1)
        cv2.putText(ref_panel, f"REF | f{fidx:03d} ({t_sec:05.2f}s)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 255, 180), 1, cv2.LINE_AA)
        draw_phase_pill(ref_panel, phase, pw - 8, 7, font_scale=0.42)

        # Bottom tracking telemetry bar on REF panel
        cv2.rectangle(ref_panel, (0, ph - 28), (pw, ph), (14, 16, 22), -1)
        if fidx < len(frame_conf) and len(frame_conf[fidx]) >= 5:
            mv, lv, rc, occ, ids = frame_conf[fidx]
            id_txt = f"ID:{ids:.2f}" if isinstance(ids, (int, float)) and ids >= 0 else "Person A"
            occ_txt = " | REC" if rc > 0 else (" | BG-Ovlp" if occ else "")
            col = (100, 130, 255) if rc > 0 else ((100, 200, 245) if occ else (195, 205, 220))
            cv2.putText(ref_panel, f"{id_txt} | Vis:{int(mv*100)}% (Low:{int(lv*100)}%) | Rec:{rc}{occ_txt}",
                        (10, ph - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
        else:
            cv2.putText(ref_panel, "Reference Video (Fixed View)", (10, ph - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (195, 205, 220), 1, cv2.LINE_AA)

        final_panel = render_r15_panel(
            final_ad, fidx, w=pw, h=ph, yaw=yaw, pitch=pitch, dist=dist,
            show_skeleton=show_skeleton, label=final_label, accent_bgr=(255, 200, 70),
        )

        if base_ad:
            base_panel = render_r15_panel(
                base_ad, fidx, w=pw, h=ph, yaw=yaw, pitch=pitch, dist=dist,
                show_skeleton=show_skeleton, label=baseline_label, accent_bgr=(175, 180, 195),
                tint_torso_hex="#64748b",
            )
            composed = np.hstack([ref_panel, base_panel, final_panel])
        else:
            composed = np.hstack([ref_panel, final_panel])

        # Vertical divider lines between panels
        for p_i in range(1, panels):
            cv2.line(composed, (p_i * pw, 0), (p_i * pw, ph), (60, 68, 84), 1)
        writer.write(composed)

    writer.release()

    # Re-encode to H.264 yuv420p, NO audio (-an), faststart for Android & browser compatibility
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", tmp, "-an",
            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_mp4,
        ],
        check=True,
    )
    os.remove(tmp)
    print(
        f"Rendered comparison video: {out_mp4} | {n} frames @ {fps:.2f} FPS ({n/fps:.2f}s) | "
        f"{out_w}x{ph} ({'REF|BASE|FINAL' if base_ad else 'REF|FINAL'}) | "
        f"start_frame={eff_start} | {os.path.getsize(out_mp4):,} bytes (H.264 yuv420p, no audio)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Emote #23 Fixed-Camera Comparison Renderer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("sheet", help="Render multi-timestamp audit contact sheet.")
    p1.add_argument("--video", required=True, help="Reference or tracking video path.")
    p1.add_argument("--anim-json", required=True, help="Preview animation JSON (final or candidate).")
    p1.add_argument("--baseline-json", default=None, help="Optional baseline JSON for 3-way sheet.")
    p1.add_argument("--out", required=True, help="Output image path (.jpg or .png).")
    p1.add_argument("--start-frame", type=int, default=None, help="Override start frame in video.")
    p1.add_argument("--label", default="R15", help="Label for R15 panel.")
    p1.add_argument("--step", type=int, default=16, help="Uniform frame sampling stride.")
    p1.add_argument("--frames", default=None, help="Explicit comma-separated frame indices (e.g. 0,24,48).")
    p1.add_argument("--no-include-jumps", action="store_true", help="Do not auto-include jump event frames.")
    p1.add_argument("--max-tiles", type=int, default=16, help="Maximum tiles on sheet.")
    p1.add_argument("--yaw", type=float, default=0.0)
    p1.add_argument("--pitch", type=float, default=0.06)
    p1.add_argument("--dist", type=float, default=3.15)
    p1.add_argument("--show-skeleton", action="store_true")

    p2 = sub.add_parser("video", help="Render synchronized comparison_preview.mp4 (H.264 yuv420p, no audio).")
    p2.add_argument("--video", required=True, help="Reference or tracking video path.")
    p2.add_argument("--final-json", required=True, help="Final R15 animation JSON.")
    p2.add_argument("--baseline-json", default=None, help="Optional Baseline R15 animation JSON.")
    p2.add_argument("--out", required=True, help="Output MP4 path.")
    p2.add_argument("--start-frame", type=int, default=None, help="Override start frame in video.")
    p2.add_argument("--yaw", type=float, default=0.0)
    p2.add_argument("--pitch", type=float, default=0.06)
    p2.add_argument("--dist", type=float, default=3.15)
    p2.add_argument("--show-skeleton", action="store_true")
    p2.add_argument("--final-label", default="FINAL R15")
    p2.add_argument("--baseline-label", default="BASELINE R15")

    args = parser.parse_args()
    if args.cmd == "sheet":
        explicit = [int(x.strip()) for x in args.frames.split(",") if x.strip()] if args.frames else None
        make_audit_sheet(
            video_path=args.video,
            anim_json=args.anim_json,
            out_img=args.out,
            baseline_json=args.baseline_json,
            start_frame=args.start_frame,
            label=args.label,
            step=args.step,
            explicit_frames=explicit,
            include_jumps=not args.no_include_jumps,
            max_tiles=args.max_tiles,
            yaw=args.yaw,
            pitch=args.pitch,
            dist=args.dist,
            show_skeleton=args.show_skeleton,
        )
    else:
        render_comparison_video(
            ref_video_path=args.video,
            final_anim_json=args.final_json,
            out_mp4=args.out,
            baseline_anim_json=args.baseline_json,
            start_frame=args.start_frame,
            yaw=args.yaw,
            pitch=args.pitch,
            dist=args.dist,
            show_skeleton=args.show_skeleton,
            final_label=args.final_label,
            baseline_label=args.baseline_label,
        )


if __name__ == "__main__":
    main()
