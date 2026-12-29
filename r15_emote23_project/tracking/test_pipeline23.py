#!/usr/bin/env python3
"""
Unit & End-to-End Smoke Tests for Emote #23 Tracking Pipeline:
  - scripts/analyze_video23.py
  - scripts/analyze_camera_jumps23.py
  - scripts/track_emote23.py

Writes temporary test outputs strictly inside tracking/smoke/ (never touches output/).
"""

from __future__ import annotations

import json
import math
import os
import py_compile
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path("/home/antigravity/r15_emote23_project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SMOKE_DIR = PROJECT_ROOT / "tracking" / "smoke"
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_camera_jumps23 import analyze_camera_and_jumps  # noqa: E402
from track_emote23 import clean_landmarks_with_status, compute_appearance_signature  # noqa: E402


def make_corridor_tile_frame(w: int, h: int, shift_x: float, shift_y: float) -> np.ndarray:
    """Create a rich textured tile/corridor background shifted by (shift_x, shift_y) px."""
    # Oversized canvas with deterministic tile grid + textured dots so Shi-Tomasi corners are crisp
    rng = np.random.default_rng(42)
    pad = 160
    cw, ch = w + 2 * pad, h + 2 * pad
    canvas = np.full((ch, cw, 3), 210, dtype=np.uint8)

    # Tile grid lines
    for gx in range(0, cw, 44):
        cv2.line(canvas, (gx, 0), (gx, ch), (150, 155, 165), 2)
    for gy in range(0, ch, 44):
        cv2.line(canvas, (0, gy), (cw, gy), (150, 155, 165), 2)

    # Deterministic decorative tile markers (high-contrast corners)
    for _ in range(260):
        px = int(rng.integers(10, cw - 10))
        py = int(rng.integers(10, ch - 10))
        col = int(rng.integers(60, 140))
        cv2.rectangle(canvas, (px - 4, py - 4), (px + 4, py + 4), (col, col + 5, col + 10), -1)

    # Crop with subpixel translation via warpAffine
    M = np.array([[1.0, 0.0, -(pad - shift_x)], [0.0, 1.0, -(pad - shift_y)]], dtype=np.float32)
    return cv2.warpAffine(canvas, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_syntax() -> dict:
    files = [
        SCRIPTS_DIR / "analyze_video23.py",
        SCRIPTS_DIR / "analyze_camera_jumps23.py",
        SCRIPTS_DIR / "track_emote23.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)
    return {"passed": True, "compiled": [f.name for f in files]}


def test_appearance_signature() -> dict:
    """Verify horizontal black-white striped shirt + dark cap cleanly beats solid-black shirt."""
    w, h = 540, 960
    lms = np.zeros((33, 2), dtype=np.float64)
    vis = np.ones(33, dtype=np.float64)
    lms[0] = [0.50, 0.25]   # nose
    lms[11] = [0.58, 0.34]  # left shoulder
    lms[12] = [0.42, 0.34]  # right shoulder
    lms[23] = [0.56, 0.56]  # left hip
    lms[24] = [0.44, 0.56]  # right hip

    # Frame A: Person A (black-white horizontal striped shirt + black cap/sunglasses)
    img_a = np.full((h, w, 3), 180, dtype=np.uint8)
    # Dark cap + sunglasses around nose (y = 0.17..0.27)
    cv2.rectangle(img_a, (int(0.44 * w), int(0.17 * h)), (int(0.56 * w), int(0.26 * h)), (22, 22, 25), -1)
    # Horizontal black-white stripes across torso (y = 0.32..0.58)
    y_top, y_bot = int(0.32 * h), int(0.58 * h)
    x_l, x_r = int(0.40 * w), int(0.60 * w)
    stripe_h = 10
    for idx, yy in enumerate(range(y_top, y_bot, stripe_h)):
        col = (25, 25, 25) if idx % 2 == 0 else (240, 240, 240)
        cv2.rectangle(img_a, (x_l, yy), (x_r, min(y_bot, yy + stripe_h)), col, -1)

    # Frame B: Man in black (solid dark shirt, no cap)
    img_b = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(img_b, (x_l, y_top), (x_r, y_bot), (28, 28, 30), -1)

    sig_a = compute_appearance_signature(img_a, lms, vis)
    sig_b = compute_appearance_signature(img_b, lms, vis)
    assert sig_a["stripe_score"] > 0.75, f"Expected striped score > 0.75, got {sig_a}"
    assert sig_a["head_dark_score"] > 0.70, f"Expected dark cap score > 0.70, got {sig_a}"
    assert sig_b["stripe_score"] < 0.25, f"Expected solid black score < 0.25, got {sig_b}"
    return {
        "passed": True,
        "person_a_stripe": sig_a["stripe_score"],
        "person_a_head_dark": sig_a["head_dark_score"],
        "man_in_black_stripe": sig_b["stripe_score"],
    }


def test_cleaning_and_status() -> dict:
    """Verify spike rejection, short-gap interpolation vs long-gap reconstruction, and bone-length clamping."""
    n = 40
    wlm = np.zeros((n, 33, 3), dtype=np.float64)
    ilm = np.zeros((n, 33, 3), dtype=np.float64)
    vis = np.full((n, 33), 0.90, dtype=np.float64)
    valid = np.ones(n, dtype=bool)
    occ = [False] * n
    others: list[list[list[float]]] = [[] for _ in range(n)]

    # Smooth standing arm trajectory
    for t in range(n):
        phase = t / float(n)
        wlm[t, 11] = [0.18, -0.30, 0.0]
        wlm[t, 13] = [0.22, -0.02, 0.0]
        wlm[t, 15] = [0.24 + 0.05 * math.sin(phase * 6.0), 0.24, 0.0]
        ilm[t, 11] = [0.55, 0.35, 0.0]
        ilm[t, 13] = [0.58, 0.48, 0.0]
        ilm[t, 15] = [0.60 + 0.02 * math.sin(phase * 6.0), 0.60, 0.0]

    # Inject (a) 2-frame spike on left wrist (15) at f=10,11 (should become "interpolated")
    wlm[10, 15] += [0.45, -0.40, 0.0]
    ilm[10, 15] += [0.22, -0.18, 0.0]
    wlm[11, 15] += [0.45, -0.40, 0.0]
    ilm[11, 15] += [0.22, -0.18, 0.0]

    # Inject (b) 10-frame occlusion gap on left wrist (15) at f=20..29 (should become "reconstructed")
    vis[20:30, 15] = 0.15

    w_c, i_c, v_c, status, stats = clean_landmarks_with_status(
        wlm, ilm, vis, valid, occ, others, min_vis_detected=0.45, max_interp_gap=6
    )

    assert status[5][15] == "detected", f"f5 expected detected, got {status[5][15]}"
    assert status[10][15] == "interpolated" and status[11][15] == "interpolated", f"f10-11 expected interpolated, got {status[10][15]}, {status[11][15]}"
    assert all(status[t][15] == "reconstructed" for t in range(20, 30)), "f20-29 expected reconstructed"
    assert abs(ilm[10, 15, 0] - i_c[10, 15, 0]) > 0.15, "Spike at f10 was not corrected"
    return {
        "passed": True,
        "f5_status": status[5][15],
        "f10_11_status": [status[10][15], status[11][15]],
        "f20_29_all_reconstructed": all(status[t][15] == "reconstructed" for t in range(20, 30)),
        "cleaning_stats": stats,
    }


def test_camera_and_jump_physics() -> dict:
    """
    Ground-truth synthetic physics test:
      - Simultaneous camera horizontal pan + vertical tilt during jump!
      - 1 real jump (takeoff=30, apex=37 peak=+0.48th, landing=45)
      - 1 single-leg high knee lift (f60..74, right foot up +0.38th while left foot planted)
    """
    n = 90
    fps = 30.0
    w, h = 540, 960
    ts = [round(i / fps, 6) for i in range(n)]

    # Ground-truth cumulative background shift (camera pans left -> background moves right +dx;
    # camera tilts up during jump f28..42 -> background moves down +dy!)
    shift_x = np.zeros(n, dtype=np.float64)
    shift_y = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        dx = 2.0 if 15 <= t <= 55 else 0.0
        dy = 3.0 if 28 <= t <= 37 else (-3.0 if 38 <= t <= 47 else 0.0)
        shift_x[t] = shift_x[t - 1] + dx
        shift_y[t] = shift_y[t - 1] + dy

    frames = [make_corridor_tile_frame(w, h, shift_x[t], shift_y[t]) for t in range(n)]

    # Synthetic Person A landmarks in world & image coords
    torso_h_px = 180.0
    floor_y0 = 800.0
    pelvis_above_floor_stand = 2.2 * torso_h_px  # 396 px -> y=404

    ilm = np.zeros((n, 33, 3), dtype=np.float64)
    wlm = np.zeros((n, 33, 3), dtype=np.float64)
    vis = np.full((n, 33), 0.92, dtype=np.float64)
    boxes: list[list[list[float]]] = []

    for t in range(n):
        # True world heights above floor (in torso-height units)
        pel_h = 0.0
        lf_h = 0.0
        rf_h = 0.0
        knee_bend = 0.0

        if 24 <= t <= 29:
            # Crouch prep
            u = (t - 24) / 5.0
            pel_h = -0.22 * math.sin(u * math.pi)
            knee_bend = 0.35 * math.sin(u * math.pi)
        elif 30 <= t <= 44:
            # Parabolic jump: takeoff=30, apex=37, landing=45
            u = (t - 29.5) / 15.0  # 0..1
            parab = 4.0 * u * (1.0 - u)
            pel_h = 0.48 * parab
            lf_h = 0.42 * parab
            rf_h = 0.42 * parab
        elif 45 <= t <= 52:
            # Landing absorption & recovery
            u = (t - 45) / 7.0
            pel_h = -0.18 * math.sin(u * math.pi)
            knee_bend = 0.30 * math.sin(u * math.pi)
        elif 60 <= t <= 74:
            # Single-leg high knee lift (right foot lifts +0.38th, left foot stays planted!)
            u = (t - 60) / 14.0
            rf_h = 0.38 * math.sin(u * math.pi)
            pel_h = 0.03 * math.sin(u * math.pi)

        # Apply camera shift so image coordinates experience real camera pan & tilt
        floor_y_t = floor_y0 + shift_y[t]
        cx_t = 270.0 + shift_x[t]
        pel_y_t = floor_y_t - pelvis_above_floor_stand - pel_h * torso_h_px
        sh_y_t = pel_y_t - torso_h_px
        lf_y_t = floor_y_t - lf_h * torso_h_px
        rf_y_t = floor_y_t - rf_h * torso_h_px

        # Populate landmarks (normalized)
        ilm[t, 0] = [cx_t / w, (sh_y_t - 0.35 * torso_h_px) / h, 0.0]
        ilm[t, 11] = [(cx_t + 45) / w, sh_y_t / h, 0.0]
        ilm[t, 12] = [(cx_t - 45) / w, sh_y_t / h, 0.0]
        ilm[t, 23] = [(cx_t + 28) / w, pel_y_t / h, 0.0]
        ilm[t, 24] = [(cx_t - 28) / w, pel_y_t / h, 0.0]
        ilm[t, 25] = [(cx_t + 30) / w, 0.5 * (pel_y_t + lf_y_t) / h, 0.0]
        ilm[t, 26] = [(cx_t - 30) / w, 0.5 * (pel_y_t + rf_y_t) / h, 0.0]
        for idx in (27, 29, 31):
            ilm[t, idx] = [(cx_t + 30) / w, lf_y_t / h, 0.0]
        for idx in (28, 30, 32):
            ilm[t, idx] = [(cx_t - 30) / w, rf_y_t / h, 0.0]

        # World landmarks for knee angle check
        wlm[t, 23] = [0.10, 0.0, 0.0]
        wlm[t, 25] = [0.10, 0.42, -0.25 * knee_bend]
        wlm[t, 27] = [0.10, 0.84, 0.0]
        wlm[t, 24] = [-0.10, 0.0, 0.0]
        wlm[t, 26] = [-0.10, 0.42, -0.25 * knee_bend]
        wlm[t, 28] = [-0.10, 0.84, 0.0]

        boxes.append([[
            max(0.0, (cx_t - 70) / w), max(0.0, (sh_y_t - 80) / h),
            min(1.0, (cx_t + 70) / w), min(1.0, (floor_y_t + 15) / h),
        ]])

    res = analyze_camera_and_jumps(
        frames_bgr=frames,
        image_landmarks=ilm,
        world_landmarks=wlm,
        visibility=vis,
        frame_timestamps_sec=ts,
        source_timestamps_sec=ts,
        all_person_bboxes=boxes,
    )

    # Assertions
    cam_mid = res["camera_motion"][33]  # Expected dx=+2.0, dy=+3.0
    assert abs(cam_mid["dx_px"] - 2.0) < 0.8, f"Camera dx mismatch: {cam_mid}"
    assert abs(cam_mid["dy_px"] - 3.0) < 0.8, f"Camera dy mismatch: {cam_mid}"
    assert len(res["jump_segments"]) == 1, f"Expected exactly 1 jump (not knee lift!), got {res['jump_segments']}"

    js = res["jump_segments"][0]
    assert abs(js["takeoff_frame"] - 30) <= 1, f"Takeoff off: {js}"
    assert abs(js["apex_frame"] - 37) <= 1, f"Apex off: {js}"
    assert abs(js["landing_frame"] - 45) <= 2, f"Landing off: {js}"
    assert abs(js["peak_height_norm"] - 0.48) < 0.08, f"Peak height off: {js}"

    # Verify apex states
    fc_apex = res["foot_contacts"][37]
    assert fc_apex["left_state"] == "airborne" and fc_apex["right_state"] == "airborne", f"Apex foot state wrong: {fc_apex}"
    assert not fc_apex["left_planted"] and not fc_apex["right_planted"]

    # Verify knee lift (f67): left planted, right stepping, grounded phase
    fc_knee = res["foot_contacts"][67]
    assert fc_knee["phase"] == "grounded", f"Knee lift misclassified as jump phase: {fc_knee}"
    assert fc_knee["left_state"] == "planted" and fc_knee["right_state"] == "stepping", f"Knee lift foot states wrong: {fc_knee}"

    return {
        "passed": True,
        "camera_f33": cam_mid,
        "detected_jump": js,
        "apex_foot_contact": fc_apex,
        "knee_lift_f67_contact": fc_knee,
    }


def test_analyze_video_cli() -> dict:
    """Run scripts/analyze_video23.py end-to-end on a synthetic 2s video."""
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    synth_mp4 = SMOKE_DIR / "synth_test.mp4"
    h264_mp4 = SMOKE_DIR / "synth_test_h264.mp4"
    probe_json = SMOKE_DIR / "ffprobe_smoke.json"
    frames_dir = SMOKE_DIR / "frames"
    analysis_dir = SMOKE_DIR / "analysis"

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(synth_mp4),
    ], check=True)

    subprocess.run([
        sys.executable, str(SCRIPTS_DIR / "analyze_video23.py"),
        "--input", str(synth_mp4),
        "--h264-out", str(h264_mp4),
        "--probe-out", str(probe_json),
        "--frames-dir", str(frames_dir),
        "--analysis-dir", str(analysis_dir),
        "--extract-start", "0.0",
        "--start-sheet-min", "0.0", "--start-sheet-max", "1.0",
        "--end-sheet-min", "1.0", "--end-sheet-max", "2.0",
    ], check=True, stdout=subprocess.PIPE)

    with open(probe_json, "r", encoding="utf-8") as f:
        rep = json.load(f)
    assert rep["source_probe"]["nb_frames_decoded"] == 60
    assert rep["timing_preserved_check"]["frame_count_match"] is True
    assert (analysis_dir / "contact_sheet_start.jpg").is_file()
    assert (analysis_dir / "contact_sheet_end.jpg").is_file()
    assert (analysis_dir / "contact_sheet_overview.jpg").is_file()
    return {
        "passed": True,
        "nb_frames": rep["source_probe"]["nb_frames_decoded"],
        "timing_preserved": rep["timing_preserved_check"],
        "sheets_created": 3,
    }


def test_track_emote23_real_mediapipe_smoke() -> dict:
    """
    End-to-end smoke test of scripts/track_emote23.py with real PoseLandmarker heavy
    on 18 frames of the read-only prior project reference clip, verifying ALL output
    files, complete schema contract, and zero-audio preview MP4.
    Never modifies r15_emote_project or output/.
    """
    ro_video = Path("/home/antigravity/r15_emote_project/input/reference_h264.mp4")
    if not ro_video.is_file():
        return {"passed": True, "skipped": "read-only reference video unavailable"}

    out_json = SMOKE_DIR / "smoke_motion_data.json"
    out_rep = SMOKE_DIR / "smoke_tracking_report.json"
    out_prev = SMOKE_DIR / "smoke_tracking_preview.mp4"
    out_sheet = SMOKE_DIR / "smoke_overlay_sheet.jpg"

    subprocess.run([
        sys.executable, str(SCRIPTS_DIR / "track_emote23.py"),
        "--video", str(ro_video),
        "--out-json", str(out_json),
        "--out-report", str(out_rep),
        "--out-preview", str(out_prev),
        "--overlay-sheet", str(out_sheet),
        "--probe-json", "",
        "--start-frame", "85",
        "--end-frame", "102",
        "--num-poses", "4",
        "--pass1-mode", "image",
    ], check=True, stdout=subprocess.PIPE)

    with open(out_json, "r", encoding="utf-8") as f:
        md = json.load(f)
    with open(out_rep, "r", encoding="utf-8") as f:
        rep = json.load(f)

    # Verify full backwards-compatible + extended Emote #23 schema contract
    required_keys = [
        # Backwards-compatible v2 keys
        "tracker_version", "fps", "source_resolution", "start_frame", "end_frame",
        "frame_count", "duration_sec", "detected_frames", "detection_rate",
        "landmark_names", "roi_boxes", "world_landmarks", "image_landmarks",
        "visibility", "reconstructed_mask",
        # New Emote #23 keys
        "frame_timestamps_sec", "source_timestamps_sec", "landmark_status",
        "person_a_bbox", "identity_score", "occlusion_by_other_person",
        "camera_motion", "pelvis_height_norm", "foot_contacts", "jump_segments",
    ]
    missing = [k for k in required_keys if k not in md]
    assert not missing, f"Missing motion_data.json keys: {missing}"

    n = md["frame_count"]
    assert n == 18, f"Expected 18 frames, got {n}"
    assert len(md["frame_timestamps_sec"]) == n
    assert len(md["landmark_status"]) == n and len(md["landmark_status"][0]) == 33
    valid_statuses = {"detected", "interpolated", "reconstructed"}
    for row in md["landmark_status"]:
        assert all(s in valid_statuses for s in row), f"Invalid status in row: {row}"
    assert len(md["person_a_bbox"]) == n and len(md["person_a_bbox"][0]) == 4
    assert len(md["identity_score"]) == n
    assert len(md["occlusion_by_other_person"]) == n
    assert len(md["camera_motion"]) == n
    assert all(k in md["camera_motion"][0] for k in ("dx_px", "dy_px", "scale_ratio", "bg_inliers"))
    assert len(md["pelvis_height_norm"]) == n
    assert len(md["foot_contacts"]) == n
    assert all(k in md["foot_contacts"][0] for k in ("left_state", "right_state", "left_planted", "right_planted", "phase"))

    assert len(md["jump_segments"]) == 0, f"Walking clip triggered false jump: {md['jump_segments']}"

    # Also test standalone analyze_camera_jumps23.py CLI on the generated motion_data.json
    cam_out = SMOKE_DIR / "smoke_cam_jumps_cli.json"
    subprocess.run([
        sys.executable, str(SCRIPTS_DIR / "analyze_camera_jumps23.py"),
        "--video", str(ro_video),
        "--motion-json", str(out_json),
        "--out-json", str(cam_out),
    ], check=True, stdout=subprocess.PIPE)
    assert cam_out.is_file()

    # Verify tracking_preview.mp4 has NO audio stream and uses h264 yuv420p
    probe_prev = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(out_prev),
    ], text=True))
    stream_types = [s["codec_type"] for s in probe_prev["streams"]]
    assert "audio" not in stream_types, f"Preview must have NO audio: {stream_types}"
    assert probe_prev["streams"][0]["codec_name"] == "h264"
    assert probe_prev["streams"][0]["pix_fmt"] == "yuv420p"
    assert out_sheet.is_file()

    return {
        "passed": True,
        "frames": n,
        "detected_frames": md["detected_frames"],
        "false_jumps_on_walk": len(md["jump_segments"]),
        "mean_id_score": rep["identity_tracking"]["mean_identity_score"],
        "max_simultaneous_poses": rep["identity_tracking"]["max_simultaneous_poses_detected"],
        "major_detected_pct": rep["landmark_quality"]["major_joints_detected_pct"],
        "camera_mean_inliers": rep["camera_and_jumps"]["summary"]["camera_mean_bg_inliers"],
        "preview_codec": f"{probe_prev['streams'][0]['codec_name']}/{probe_prev['streams'][0]['pix_fmt']}/no-audio",
        "standalone_cam_cli_ok": True,
    }


def main() -> None:
    results = {
        "syntax": test_syntax(),
        "appearance_signature": test_appearance_signature(),
        "cleaning_and_status": test_cleaning_and_status(),
        "camera_and_jump_physics": test_camera_and_jump_physics(),
        "analyze_video_cli": test_analyze_video_cli(),
        "track_emote23_real_mediapipe_smoke": test_track_emote23_real_mediapipe_smoke(),
    }
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    with open(SMOKE_DIR / "smoke_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
