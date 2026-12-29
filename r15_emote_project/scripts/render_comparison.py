#!/usr/bin/env python3
"""
High-quality side-by-side renderer & contact-sheet generator.
Renders the exact baked Roblox R15 FBX animation (from animation_data.json)
with solid shading, floor grid, contact shadow, foot-contact indicators,
and optional skeleton overlay next to the real reference video frame.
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


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    v = int(hex_str.lstrip("#"), 16)
    return (v & 255, (v >> 8) & 255, (v >> 16) & 255)


def shade_bgr(bgr: tuple[int, int, int], intensity: float) -> tuple[int, int, int]:
    k = max(0.30, min(1.22, intensity))
    return (min(255, int(bgr[0] * k)), min(255, int(bgr[1] * k)), min(255, int(bgr[2] * k)))


def make_camera(yaw: float, pitch: float, dist: float, target_y: float = 0.92):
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


def render_r15_panel(
    anim_data: dict,
    frame_idx: int,
    w: int = 540,
    h: int = 720,
    yaw: float = 0.0,
    pitch: float = 0.07,
    dist: float = 3.05,
    show_skeleton: bool = False,
    label: str = "Roblox R15",
    accent_bgr: tuple[int, int, int] = (240, 180, 50),
) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Subtle studio vertical gradient background
    ys = np.linspace(0.0, 1.0, h)[:, None]
    bg_top = np.array([42, 33, 26], dtype=np.float64)
    bg_bot = np.array([22, 16, 13], dtype=np.float64)
    grad = (bg_top * (1.0 - ys) + bg_bot * ys).astype(np.uint8)
    img[:, :, :] = grad[:, None, :]

    cam_pos, right, up, fwd = make_camera(yaw, pitch, dist, target_y=0.92)
    fov = min(w, h) * 0.96

    # Floor grid (y = 0)
    for g in np.linspace(-1.6, 1.6, 9):
        col = (95, 72, 48) if abs(g) < 0.01 else (48, 42, 36)
        for p_pair in (np.array([[g, 0.0, -1.6], [g, 0.0, 1.6]]), np.array([[-1.6, 0.0, g], [1.6, 0.0, g]])):
            pp = project_pts(p_pair, cam_pos, right, up, fwd, w, h, fov)
            if pp is not None:
                cv2.line(img, (int(pp[0, 0]), int(pp[0, 1])), (int(pp[1, 0]), int(pp[1, 1])), col, 1, cv2.LINE_AA)

    frame_bones = anim_data["frames"][frame_idx]
    bones = anim_data["bones"]
    boxes = anim_data["boxes"]
    foot_contacts = anim_data.get("foot_contacts", None)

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

    # Contact shadow under root
    root_mid = evals[0][2]
    ang = np.linspace(0, 2 * math.pi, 20, endpoint=False)
    sh_3d = np.stack([root_mid[0] + np.cos(ang) * 0.34, np.full_like(ang, 0.002), root_mid[2] + np.sin(ang) * 0.25], axis=-1)
    sh_p = project_pts(sh_3d, cam_pos, right, up, fwd, w, h, fov)
    if sh_p is not None:
        overlay = img.copy()
        cv2.fillPoly(overlay, [sh_p[:, :2].astype(np.int32)], (8, 8, 10))
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # Foot contact rings on floor
    b_map = {n: i for i, n in enumerate(bones)}
    for side_idx, fname in enumerate(("LeftFoot", "RightFoot")):
        fi = b_map[fname]
        fhead, ftail, fmid, *_ = evals[fi]
        fy_min = min(fhead[1], ftail[1])
        is_planted = (foot_contacts[frame_idx][side_idx] > 0.5) if foot_contacts else (fy_min < 0.045)
        ring_col = (80, 235, 110) if is_planted else (90, 140, 240)
        ring_3d = np.stack([fmid[0] + np.cos(ang) * 0.11, np.full_like(ang, 0.004), fmid[2] + np.sin(ang) * 0.14], axis=-1)
        rp = project_pts(ring_3d, cam_pos, right, up, fwd, w, h, fov)
        if rp is not None:
            cv2.polylines(img, [rp[:, :2].astype(np.int32)], True, ring_col, 2 if is_planted else 1, cv2.LINE_AA)

    # Collect 3D box quads
    quads = []

    def add_box(center, ax_x, ax_y, ax_z, sx, sy, sz, color_hex):
        bgr = hex_to_bgr(color_hex)
        half = np.array([sx * 0.5, sy * 0.5, sz * 0.5])
        basis = np.stack([ax_x, ax_y, ax_z], axis=0)  # (3,3)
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
            # Back-face cull in screen space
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
        add_box(mid, ax_x, ax_y, ax_z, sx, sy, sz, box["color"])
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

    # Header bar
    cv2.rectangle(img, (0, 0), (w, 38), (16, 18, 24), -1)
    fps = anim_data.get("fps", 30)
    txt = f"{label} | f{frame_idx:03d} ({frame_idx/fps:05.2f}s)"
    cv2.putText(img, txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, accent_bgr, 2, cv2.LINE_AA)

    # Foot Y telemetry at bottom
    lf_y = min(evals[b_map["LeftFoot"]][0][1], evals[b_map["LeftFoot"]][1][1])
    rf_y = min(evals[b_map["RightFoot"]][0][1], evals[b_map["RightFoot"]][1][1])
    cv2.putText(img, f"LF_y:{lf_y:+.2f}m  RF_y:{rf_y:+.2f}m", (12, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 200, 215), 1, cv2.LINE_AA)
    return img


def make_audit_sheet(
    video_path: str,
    anim_json: str,
    out_img: str,
    start_frame: int = 85,
    label: str = "R15",
    step: int = 16,
):
    with open(anim_json) as f:
        ad = json.load(f)

    cap = cv2.VideoCapture(video_path)
    src_frames = []
    idx = 0
    end_frame = start_frame + ad["frames_count"] - 1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if start_frame <= idx <= end_frame:
            src_frames.append(fr)
        idx += 1
    cap.release()

    n = min(len(src_frames), ad["frames_count"])
    picks = list(range(0, n, step))
    if picks[-1] != n - 1:
        picks.append(n - 1)
    picks = picks[:16]

    pw, ph = 216, 320
    cols = 4
    rows = math.ceil(len(picks) / cols)
    sheet = np.zeros((rows * ph, cols * pw * 2, 3), dtype=np.uint8)

    for k, fidx in enumerate(picks):
        r, c = divmod(k, cols)
        # Left: real video cropped to center-left dancer nicely
        v = cv2.resize(src_frames[fidx], (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(v, (0, 0), (pw, 26), (12, 12, 16), -1)
        cv2.putText(v, f"REF f{fidx:03d} ({fidx/30.0:.2f}s)", (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 180), 1, cv2.LINE_AA)
        # Right: front-aligned 3D R15 render
        r15 = render_r15_panel(ad, fidx, w=pw, h=ph, yaw=0.0, pitch=0.06, dist=3.1, show_skeleton=False, label=label)
        pair = np.hstack([v, r15])
        cv2.rectangle(pair, (0, 0), (pw * 2 - 1, ph - 1), (70, 75, 90), 1)
        sheet[r * ph:(r + 1) * ph, c * pw * 2:(c + 1) * pw * 2] = pair

    Path(out_img).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_img, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved audit sheet: {out_img} ({len(picks)} pairs, {sheet.shape[1]}x{sheet.shape[0]})")


def render_comparison_video(
    ref_video_path: str,
    final_anim_json: str,
    out_mp4: str,
    baseline_anim_json: str | None = None,
    start_frame: int = 85,
):
    with open(final_anim_json) as f:
        final_ad = json.load(f)
    base_ad = None
    if baseline_anim_json and os.path.isfile(baseline_anim_json):
        with open(baseline_anim_json) as f:
            base_ad = json.load(f)

    cap = cv2.VideoCapture(ref_video_path)
    src_frames = []
    idx = 0
    end_frame = start_frame + final_ad["frames_count"] - 1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if start_frame <= idx <= end_frame:
            src_frames.append(fr)
        idx += 1
    cap.release()

    n = min(len(src_frames), final_ad["frames_count"])
    if base_ad:
        n = min(n, base_ad["frames_count"])

    fps = float(final_ad.get("fps", 30.0))
    pw, ph = 420, 720
    panels = 3 if base_ad else 2
    out_w = pw * panels

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(Path(out_mp4).with_suffix(".tmp.mp4"))
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, ph))

    for fidx in range(n):
        ref_panel = cv2.resize(src_frames[fidx], (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(ref_panel, (0, 0), (pw, 38), (16, 18, 24), -1)
        cv2.putText(ref_panel, f"REF VIDEO | f{fidx:03d} ({fidx/fps:05.2f}s)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 255, 180), 2, cv2.LINE_AA)

        final_panel = render_r15_panel(
            final_ad, fidx, w=pw, h=ph, yaw=0.0, pitch=0.06, dist=3.05,
            show_skeleton=False, label="FINAL R15", accent_bgr=(255, 200, 70)
        )

        if base_ad:
            base_panel = render_r15_panel(
                base_ad, fidx, w=pw, h=ph, yaw=0.0, pitch=0.06, dist=3.05,
                show_skeleton=False, label="BASELINE R15", accent_bgr=(170, 175, 190)
            )
            composed = np.hstack([ref_panel, base_panel, final_panel])
        else:
            composed = np.hstack([ref_panel, final_panel])
        writer.write(composed)

    writer.release()
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", tmp, "-an",
            "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_mp4,
        ],
        check=True,
    )
    os.remove(tmp)
    print(f"Rendered comparison video: {out_mp4} ({n} frames, {out_w}x{ph}, {os.path.getsize(out_mp4):,} bytes)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("sheet")
    p1.add_argument("--video", required=True)
    p1.add_argument("--anim-json", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--start-frame", type=int, default=85)
    p1.add_argument("--label", default="R15")
    p1.add_argument("--step", type=int, default=16)

    p2 = sub.add_parser("video")
    p2.add_argument("--video", required=True)
    p2.add_argument("--final-json", required=True)
    p2.add_argument("--baseline-json", default=None)
    p2.add_argument("--out", required=True)
    p2.add_argument("--start-frame", type=int, default=85)

    args = parser.parse_args()
    if args.cmd == "sheet":
        make_audit_sheet(args.video, args.anim_json, args.out, args.start_frame, args.label, args.step)
    else:
        render_comparison_video(args.video, args.final_json, args.out, args.baseline_json, args.start_frame)


if __name__ == "__main__":
    main()
