#!/usr/bin/env python3
"""
Quantitative Jump-Aware Motion Capture & Roblox R15 Retargeting Evaluator (Emote #23).

Compares a candidate animation (re-imported from emote.fbx via animation_data.json
+ motion_data.json) against directly observed reference landmarks.
Upgrades evaluate_emote.py with:
1. Jump-Aware Physical Metrics:
   - Floating (> 4cm) counted ONLY on frames where a foot is classified "planted".
   - Floor penetration (< -1.5cm) checked on ALL frames.
   - Airborne clearance verified during jump segments & jump apexes.
   - Jump phase timing error (delta ms between ref and R15 takeoff, apex, landing)
     computed using actual `frame_timestamps_sec` (fallback: frame / fps).
   - Foot slide (cm/frame) measured ONLY during consecutive planted spans per foot.
2. Strict Observed-Only vs Interpolated/Reconstructed Separation:
   - Uses `landmark_status` ("detected" | "interpolated" | "reconstructed") AND
     `visibility >= 0.50` so observed fidelity is never mixed with reconstructed segments.
3. Full Kinematic & Physical Suite + Transparent Composite Score with explicit
   mathematical definitions and physical units.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

LM = {
    "nose": 0, "l_eye": 2, "r_eye": 5, "l_ear": 7, "r_ear": 8,
    "l_sh": 11, "r_sh": 12, "l_elb": 13, "r_elb": 14, "l_wri": 15, "r_wri": 16,
    "l_hip": 23, "r_hip": 24, "l_kne": 25, "r_kne": 26, "l_ank": 27, "r_ank": 28,
}

# Limb pairs: (bone_name, ref_proximal_lm, ref_distal_lm, group)
LIMB_SPECS = [
    ("LeftUpperArm",  11, 13, "upper_arm"),
    ("LeftLowerArm",  13, 15, "forearm"),
    ("RightUpperArm", 12, 14, "upper_arm"),
    ("RightLowerArm", 14, 16, "forearm"),
    ("LeftUpperLeg",  23, 25, "upper_leg"),
    ("LeftLowerLeg",  25, 27, "lower_leg"),
    ("RightUpperLeg", 24, 26, "upper_leg"),
    ("RightLowerLeg", 26, 28, "lower_leg"),
]

FOOT_SOLE_OFFSET = 0.04  # Foot box thickness=0.08m centered at bone -> sole bottom = min(h,t) - 0.04m
R15_TORSO_HEIGHT = 0.50  # Rest hip-to-shoulder height in meters (1.0 THU)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, -1.0, 0.0], dtype=np.float64)


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    d = float(np.clip(np.dot(unit(u), unit(v)), -1.0, 1.0))
    return math.degrees(math.acos(d))


def rot_angle_between_mats_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Geodesic rotation angle (degrees) between two 3x3 rotation matrices."""
    rel = r1.T @ r2
    tr = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def mp_world_to_yup(pt: np.ndarray) -> np.ndarray:
    """
    Convert MediaPipe 3D world landmark (+X subject left, +Y down, +Z away)
    to Preview/Three.js Y-up space (+X subject left, +Y up, +Z toward viewer).
    """
    return np.array([pt[0], -pt[1], -pt[2]], dtype=np.float64)


def parse_aspect_ratio(md: dict) -> float:
    res = md.get("source_resolution", [1080, 1920])
    if isinstance(res, dict):
        w = float(res.get("width", 1080))
        h = float(res.get("height", 1920))
    elif isinstance(res, (list, tuple)) and len(res) >= 2:
        w = float(res[0])
        h = float(res[1])
    else:
        w, h = 1080.0, 1920.0
    return w / max(h, 1.0)


def normalize_foot_contacts(md: dict, n: int) -> list[dict]:
    raw = md.get("foot_contacts")
    out: list[dict] = []
    if isinstance(raw, list) and len(raw) >= n:
        for t in range(n):
            e = raw[t]
            if isinstance(e, dict):
                l_st = str(e.get("left_state", "planted" if e.get("left_planted", True) else "stepping"))
                r_st = str(e.get("right_state", "planted" if e.get("right_planted", True) else "stepping"))
                out.append({
                    "left_state": l_st,
                    "right_state": r_st,
                    "left_planted": bool(e.get("left_planted", l_st == "planted")),
                    "right_planted": bool(e.get("right_planted", r_st == "planted")),
                    "phase": str(e.get("phase", "grounded")),
                })
            elif isinstance(e, (list, tuple)) and len(e) >= 2:
                lp, rp = bool(e[0]), bool(e[1])
                out.append({
                    "left_state": "planted" if lp else "stepping",
                    "right_state": "planted" if rp else "stepping",
                    "left_planted": lp,
                    "right_planted": rp,
                    "phase": "grounded" if (lp or rp) else "apex",
                })
            else:
                out.append({
                    "left_state": "planted", "right_state": "planted",
                    "left_planted": True, "right_planted": True, "phase": "grounded",
                })
        return out

    for _ in range(n):
        out.append({
            "left_state": "planted", "right_state": "planted",
            "left_planted": True, "right_planted": True, "phase": "grounded",
        })
    for js in md.get("jump_segments", []) or []:
        tk = int(js.get("takeoff_frame", -1))
        ap = int(js.get("apex_frame", -1))
        ld = int(js.get("landing_frame", -1))
        if 0 <= tk < ld < n:
            for t in range(tk, ld):
                ph = "takeoff" if t == tk else ("apex" if t == ap else ("ascent" if t < ap else "descent"))
                out[t] = {
                    "left_state": "airborne", "right_state": "airborne",
                    "left_planted": False, "right_planted": False, "phase": ph,
                }
            out[ld]["phase"] = "landing"
    return out


def evaluate(
    motion_json: str,
    anim_json: str,
    qc_json: str | None = None,
    ref_motion_json: str | None = None,
    label: str = "candidate",
) -> dict:
    with open(motion_json, "r", encoding="utf-8") as f:
        md = json.load(f)
    with open(anim_json, "r", encoding="utf-8") as f:
        ad = json.load(f)
    if ref_motion_json:
        with open(ref_motion_json, "r", encoding="utf-8") as f:
            rmd = json.load(f)
    else:
        rmd = md

    qc = None
    if qc_json and Path(qc_json).is_file():
        with open(qc_json, "r", encoding="utf-8") as f:
            qc = json.load(f)

    wlm = np.array(md["world_landmarks"], dtype=np.float64)
    ilm = np.array(md["image_landmarks"], dtype=np.float64)
    vis = np.array(md["visibility"], dtype=np.float64)

    rwlm = np.array(rmd["world_landmarks"], dtype=np.float64)
    rilm = np.array(rmd["image_landmarks"], dtype=np.float64)
    rvis = np.array(rmd["visibility"], dtype=np.float64)
    rstatus = rmd.get("landmark_status")
    rrecon_mask = rmd.get("reconstructed_mask")

    frames = ad["frames"]
    bones = ad["bones"]
    parents = ad.get("parents", [-1] * len(bones))
    b_idx = {name: i for i, name in enumerate(bones)}
    N = min(len(wlm), len(rwlm), len(frames))
    fps = float(ad.get("fps", md.get("fps", 30.0)))
    aspect = parse_aspect_ratio(rmd)

    # Actual PTS timestamps per frame (seconds)
    raw_ts = rmd.get("frame_timestamps_sec") or md.get("frame_timestamps_sec")
    if isinstance(raw_ts, list) and len(raw_ts) >= N:
        frame_ts = [float(raw_ts[t]) for t in range(N)]
    else:
        frame_ts = [t / max(fps, 1.0) for t in range(N)]

    foot_contacts = normalize_foot_contacts(rmd, N)
    jump_segments = rmd.get("jump_segments") or md.get("jump_segments") or []

    def is_observed(t: int, lm_i: int, min_vis: float = 0.50) -> bool:
        if rvis[t, lm_i] < min_vis:
            return False
        if isinstance(rstatus, list) and t < len(rstatus) and lm_i < len(rstatus[t]):
            if rstatus[t][lm_i] != "detected":
                return False
        elif isinstance(rrecon_mask, list) and t < len(rrecon_mask) and lm_i < len(rrecon_mask[t]):
            if bool(rrecon_mask[t][lm_i]):
                return False
        return True

    # --- 1. Tracking & Landmark Status Summary ---
    diffs_2d = np.linalg.norm(np.diff(ilm[:N, :, :2], axis=0), axis=2) if N > 1 else np.zeros((0, 33))
    major_lms = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    jump_spikes_2d = int((diffs_2d[:, major_lms] > 0.06).sum()) if len(diffs_2d) > 0 else 0

    bone_pairs = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
    cvs = []
    for a, b in bone_pairs:
        lens = np.linalg.norm(wlm[:N, b] - wlm[:N, a], axis=1)
        cvs.append(float(lens.std() / max(lens.mean(), 1e-6) * 100.0))
    world_bone_cv = float(np.mean(cvs))

    status_counts = {"detected": 0, "interpolated": 0, "reconstructed": 0}
    if isinstance(rstatus, list) and len(rstatus) >= N:
        for t in range(N):
            for s in rstatus[t][:33]:
                if s in status_counts:
                    status_counts[s] += 1
                else:
                    status_counts["reconstructed"] += 1
    else:
        for t in range(N):
            for i in range(33):
                if is_observed(t, i, 0.50):
                    status_counts["detected"] += 1
                else:
                    status_counts["reconstructed"] += 1
    total_lm_entries = max(1, N * 33)

    # --- 2. Frame-by-Frame Evaluation ---
    dir_errs_obs = {"upper_arm": [], "forearm": [], "upper_leg": [], "lower_leg": [], "leg": [], "all": []}
    dir_errs_recon = []
    elbow_errs = []
    knee_errs = []
    torso_yaw_errs = []
    torso_roll_errs = []
    pelvis_roll_errs = []
    head_pitch_errs = []
    head_roll_errs = []
    proj_2d_errs = []

    ref_wrist_speeds = []
    fbx_wrist_speeds = []
    ref_ankle_speeds = []
    fbx_ankle_speeds = []

    # Physical & jump-aware metrics
    lowest_foot_ys = []
    lf_sole_ys = []
    rf_sole_ys = []
    planted_sole_ys = []
    airborne_sole_ys = []
    foot_pen_frames = 0
    planted_float_frames = 0
    any_planted_foot_float_frames = 0
    planted_foot_slide_vals = []
    arm_head_clip_frames = 0
    arm_torso_clip_frames = 0
    root_positions = []
    planted_frame_flags = []
    double_stepping_sole_ys = []

    # Direct per-bone local rotation jump check from animation_data.json
    prev_local_mats: dict[str, np.ndarray] = {}
    anim_max_jump_deg: dict[str, float] = {b: 0.0 for b in bones}

    prev_l_foot = None
    prev_r_foot = None
    prev_ref_wrists = None
    prev_fbx_wrists = None
    prev_ref_ankles = None
    prev_fbx_ankles = None

    airborne_phases = {"takeoff", "ascent", "apex", "descent"}

    for t in range(N):
        fr = frames[t]
        r_pts = [mp_world_to_yup(rwlm[t, i]) for i in range(33)]
        fc = foot_contacts[t]
        lp = bool(fc["left_planted"])
        rp = bool(fc["right_planted"])
        any_planted = lp or rp
        is_airborne = (
            (fc["left_state"] == "airborne" and fc["right_state"] == "airborne")
            or (fc["phase"] in airborne_phases and not any_planted)
        )
        planted_frame_flags.append(any_planted)

        def b_ht(name: str):
            arr = fr[b_idx[name]]
            h = np.array(arr[0:3], dtype=np.float64)
            tl = np.array(arr[3:6], dtype=np.float64)
            ax_x = unit(np.array(arr[6:9], dtype=np.float64))
            ax_y = unit(tl - h)
            ax_z = unit(np.cross(ax_x, ax_y))
            return h, tl, 0.5 * (h + tl), ax_x, ax_y, ax_z

        # Track direct local bone rotation jumps across frames
        world_mats = {}
        for i, bname in enumerate(bones):
            _, _, _, ax_x, ax_y, ax_z = b_ht(bname)
            world_mats[i] = np.column_stack([ax_x, ax_y, ax_z])
        for i, bname in enumerate(bones):
            p_i = parents[i] if i < len(parents) else -1
            local_m = world_mats[i] if p_i < 0 else (world_mats[p_i].T @ world_mats[i])
            if bname in prev_local_mats:
                j_deg = rot_angle_between_mats_deg(prev_local_mats[bname], local_m)
                if j_deg > anim_max_jump_deg[bname]:
                    anim_max_jump_deg[bname] = round(j_deg, 2)
            prev_local_mats[bname] = local_m

        # A. 3D Limb direction error (strictly separating directly observed vs reconstructed/interpolated)
        for bname, p_lm, d_lm, grp in LIMB_SPECS:
            bh, bt, *_ = b_ht(bname)
            fbx_vec = bt - bh
            ref_vec = r_pts[d_lm] - r_pts[p_lm]
            err = angle_deg(fbx_vec, ref_vec)
            if is_observed(t, p_lm, 0.50) and is_observed(t, d_lm, 0.50):
                dir_errs_obs[grp].append(err)
                if grp in ("upper_leg", "lower_leg"):
                    dir_errs_obs["leg"].append(err)
                dir_errs_obs["all"].append(err)
            else:
                dir_errs_recon.append(err)

        # B. Joint flexion angles (elbows & knees, observed-only)
        for ua, la, sh_i, el_i, wr_i in [
            ("LeftUpperArm", "LeftLowerArm", 11, 13, 15),
            ("RightUpperArm", "RightLowerArm", 12, 14, 16),
        ]:
            if is_observed(t, sh_i, 0.50) and is_observed(t, el_i, 0.50) and is_observed(t, wr_i, 0.50):
                uh, ut, *_ = b_ht(ua)
                lh, lt, *_ = b_ht(la)
                fbx_ang = angle_deg(uh - ut, lt - lh)
                ref_ang = angle_deg(r_pts[sh_i] - r_pts[el_i], r_pts[wr_i] - r_pts[el_i])
                elbow_errs.append(abs(fbx_ang - ref_ang))

        for ul, ll, hp_i, kn_i, ak_i in [
            ("LeftUpperLeg", "LeftLowerLeg", 23, 25, 27),
            ("RightUpperLeg", "RightLowerLeg", 24, 26, 28),
        ]:
            if is_observed(t, hp_i, 0.50) and is_observed(t, kn_i, 0.50) and is_observed(t, ak_i, 0.50):
                uh, ut, *_ = b_ht(ul)
                lh, lt, *_ = b_ht(ll)
                fbx_ang = angle_deg(uh - ut, lt - lh)
                ref_ang = angle_deg(r_pts[hp_i] - r_pts[kn_i], r_pts[ak_i] - r_pts[kn_i])
                knee_errs.append(abs(fbx_ang - ref_ang))

        # C. Torso yaw, shoulder roll & pelvis roll (observed-only)
        if all(is_observed(t, idx, 0.60) for idx in (11, 12, 23, 24)):
            _, _, _, ut_x, _, _ = b_ht("UpperTorso")
            _, _, _, lt_x, _, _ = b_ht("LowerTorso")
            ref_sh_l = unit(r_pts[11] - r_pts[12])
            ref_hp_l = unit(r_pts[23] - r_pts[24])

            fbx_yaw = math.degrees(math.atan2(ut_x[2], ut_x[0]))
            ref_yaw = math.degrees(math.atan2(ref_sh_l[2], ref_sh_l[0]))
            dyaw = abs((fbx_yaw - ref_yaw + 180.0) % 360.0 - 180.0)
            torso_yaw_errs.append(dyaw)

            fbx_roll = math.degrees(math.asin(float(np.clip(ut_x[1], -1.0, 1.0))))
            ref_roll = math.degrees(math.asin(float(np.clip(ref_sh_l[1], -1.0, 1.0))))
            torso_roll_errs.append(abs(fbx_roll - ref_roll))

            fbx_proll = math.degrees(math.asin(float(np.clip(lt_x[1], -1.0, 1.0))))
            ref_proll = math.degrees(math.asin(float(np.clip(ref_hp_l[1], -1.0, 1.0))))
            pelvis_roll_errs.append(abs(fbx_proll - ref_proll))

        # D. Head pitch & roll error (observed-only, respecting cap/sunglasses confidence)
        if is_observed(t, 0, 0.60) and is_observed(t, 7, 0.60) and is_observed(t, 8, 0.60):
            _, _, _, hd_x, _, hd_z = b_ht("Head")
            ear_mid = 0.5 * (r_pts[7] + r_pts[8])
            ref_hfwd = unit(r_pts[0] - ear_mid)
            ref_hleft = unit(r_pts[7] - r_pts[8])
            fbx_pitch = math.degrees(math.asin(float(np.clip(hd_z[1], -1.0, 1.0))))
            ref_pitch = math.degrees(math.asin(float(np.clip(ref_hfwd[1], -1.0, 1.0))))
            head_pitch_errs.append(abs(fbx_pitch - ref_pitch))

            fbx_hroll = math.degrees(math.asin(float(np.clip(hd_x[1], -1.0, 1.0))))
            ref_hroll = math.degrees(math.asin(float(np.clip(ref_hleft[1], -1.0, 1.0))))
            head_roll_errs.append(abs(fbx_hroll - ref_hroll))

        # E. Camera-aligned 2D front-projection joint position error (Torso-Height Units, THU)
        obs_pairs = [
            ("LeftUpperArm", 11), ("RightUpperArm", 12),
            ("LeftLowerArm", 13), ("RightLowerArm", 14),
            ("LeftHand", 15), ("RightHand", 16),
            ("LeftUpperLeg", 23), ("RightUpperLeg", 24),
            ("LeftLowerLeg", 25), ("RightLowerLeg", 26),
            ("LeftFoot", 27), ("RightFoot", 28),
        ]
        ref_hip_2d = np.array([0.5 * (rilm[t, 23, 0] + rilm[t, 24, 0]) * aspect, -0.5 * (rilm[t, 23, 1] + rilm[t, 24, 1])])
        ref_sh_2d = np.array([0.5 * (rilm[t, 11, 0] + rilm[t, 12, 0]) * aspect, -0.5 * (rilm[t, 11, 1] + rilm[t, 12, 1])])
        ref_th = max(float(np.linalg.norm(ref_sh_2d - ref_hip_2d)), 0.05)

        lh_h, *_ = b_ht("LeftUpperLeg")
        rh_h, *_ = b_ht("RightUpperLeg")
        ls_h, *_ = b_ht("LeftUpperArm")
        rs_h, *_ = b_ht("RightUpperArm")
        fbx_hip_2d = 0.5 * (lh_h[:2] + rh_h[:2])
        fbx_sh_2d = 0.5 * (ls_h[:2] + rs_h[:2])
        fbx_th = max(float(np.linalg.norm(fbx_sh_2d - fbx_hip_2d)), 0.1)

        frame_jerrs = []
        for bname, lm_i in obs_pairs:
            if is_observed(t, lm_i, 0.55):
                bh, *_ = b_ht(bname)
                p_fbx = (bh[:2] - fbx_hip_2d) / fbx_th
                p_ref = (np.array([rilm[t, lm_i, 0] * aspect, -rilm[t, lm_i, 1]]) - ref_hip_2d) / ref_th
                frame_jerrs.append(float(np.linalg.norm(p_fbx - p_ref)))
        if frame_jerrs:
            proj_2d_errs.append(float(np.mean(frame_jerrs)))

        # F. Wrist & Ankle speed correlations (accent & jump-snap timing fidelity)
        lw_h, *_ = b_ht("LeftHand")
        rw_h, *_ = b_ht("RightHand")
        cur_fbx_w = np.concatenate([lw_h, rw_h])
        cur_ref_w = np.concatenate([r_pts[15], r_pts[16]])
        if prev_fbx_wrists is not None:
            fbx_wrist_speeds.append(float(np.linalg.norm(cur_fbx_w - prev_fbx_wrists)))
            ref_wrist_speeds.append(float(np.linalg.norm(cur_ref_w - prev_ref_wrists)))
        prev_fbx_wrists = cur_fbx_w
        prev_ref_wrists = cur_ref_w

        la_h, *_ = b_ht("LeftFoot")
        ra_h, *_ = b_ht("RightFoot")
        cur_fbx_a = np.concatenate([la_h, ra_h])
        cur_ref_a = np.concatenate([r_pts[27], r_pts[28]])
        if prev_fbx_ankles is not None and is_observed(t, 27, 0.50) and is_observed(t, 28, 0.50):
            fbx_ankle_speeds.append(float(np.linalg.norm(cur_fbx_a - prev_fbx_ankles)))
            ref_ankle_speeds.append(float(np.linalg.norm(cur_ref_a - prev_ref_ankles)))
        prev_fbx_ankles = cur_fbx_a
        prev_ref_ankles = cur_ref_a

        # G. Jump-Aware Floor Contact, Penetration, Planted Floating & Planted-Only Foot Slide
        lf_h, lf_t, lf_m, *_ = b_ht("LeftFoot")
        rf_h, rf_t, rf_m, *_ = b_ht("RightFoot")
        lf_sole = min(float(lf_h[1]), float(lf_t[1])) - FOOT_SOLE_OFFSET
        rf_sole = min(float(rf_h[1]), float(rf_t[1])) - FOOT_SOLE_OFFSET
        low_sole = min(lf_sole, rf_sole)
        lf_sole_ys.append(lf_sole)
        rf_sole_ys.append(rf_sole)
        lowest_foot_ys.append(low_sole)

        # Floor penetration is NEVER allowed on any frame (planted or airborne)
        if low_sole < -0.015:
            foot_pen_frames += 1

        # Floating (>4cm) counted ONLY on frames where a foot is classified planted!
        if any_planted:
            if lp and rp:
                planted_sole = min(lf_sole, rf_sole)
            elif lp:
                planted_sole = lf_sole
            else:
                planted_sole = rf_sole
            planted_sole_ys.append(planted_sole)
            if planted_sole > 0.040:
                planted_float_frames += 1
            if (lp and lf_sole > 0.040) or (rp and rf_sole > 0.040):
                any_planted_foot_float_frames += 1
        elif is_airborne:
            airborne_sole_ys.append(low_sole)
        else:
            double_stepping_sole_ys.append(low_sole)

        # Foot slide measured ONLY during consecutive planted spans of each foot!
        if t > 0 and prev_l_foot is not None and prev_r_foot is not None:
            prev_fc = foot_contacts[t - 1]
            if lp and bool(prev_fc["left_planted"]) and lf_sole < 0.045:
                planted_foot_slide_vals.append(float(math.hypot(lf_m[0] - prev_l_foot[0], lf_m[2] - prev_l_foot[2]) * 100.0))
            if rp and bool(prev_fc["right_planted"]) and rf_sole < 0.045:
                planted_foot_slide_vals.append(float(math.hypot(rf_m[0] - prev_r_foot[0], rf_m[2] - prev_r_foot[2]) * 100.0))
        prev_l_foot = lf_m
        prev_r_foot = rf_m

        # H. Self-collision check (hands inside Head or UpperTorso bounding volumes)
        _, _, hd_m, hd_x, hd_y, hd_z = b_ht("Head")
        _, _, ut_m, ut_x, ut_y, ut_z = b_ht("UpperTorso")
        head_clipped = False
        torso_clipped = False
        for hand_name in ("LeftHand", "RightHand"):
            hh, ht, hm, *_ = b_ht(hand_name)
            for pt in (hh, hm, ht):
                dh = pt - hd_m
                if abs(np.dot(dh, hd_x)) < 0.115 and abs(np.dot(dh, hd_y)) < 0.115 and abs(np.dot(dh, hd_z)) < 0.115:
                    head_clipped = True
                dt = pt - ut_m
                if abs(np.dot(dt, ut_x)) < 0.195 and abs(np.dot(dt, ut_y)) < 0.165 and abs(np.dot(dt, ut_z)) < 0.105:
                    torso_clipped = True
        if head_clipped:
            arm_head_clip_frames += 1
        if torso_clipped:
            arm_torso_clip_frames += 1

        # I. Root trajectory
        rt_h, *_ = b_ht("HumanoidRootPart")
        root_positions.append(rt_h)

    root_arr = np.array(root_positions, dtype=np.float64)
    if len(root_arr) >= 3:
        root_acc = np.diff(root_arr, n=2, axis=0) * (fps ** 2)
        acc_sq = np.sum(root_acc ** 2, axis=1)
        root_acc_rms_overall = float(np.sqrt(np.mean(acc_sq)))
        grounded_acc_mask = [
            planted_frame_flags[t] and planted_frame_flags[t + 1] and planted_frame_flags[t + 2]
            for t in range(len(acc_sq))
        ]
        grounded_acc_sq = acc_sq[np.array(grounded_acc_mask, dtype=bool)]
        root_acc_rms_grounded = float(np.sqrt(np.mean(grounded_acc_sq))) if len(grounded_acc_sq) > 0 else root_acc_rms_overall
    else:
        root_acc_rms_overall = 0.0
        root_acc_rms_grounded = 0.0

    # Standing baseline root Y (median over planted frames)
    planted_root_ys = [float(root_arr[t, 1]) for t in range(N) if planted_frame_flags[t]]
    standing_root_y = float(np.median(planted_root_ys)) if planted_root_ys else float(np.median(root_arr[:, 1]))

    # --- 3. Jump Phase Timing Error & Airborne Clearance Analysis ---
    jump_evals = []
    timing_errs_all_ms = []
    apex_errs_ms = []
    jumps_cleared = 0

    for j_idx, js in enumerate(jump_segments):
        tk = int(js.get("takeoff_frame", 0))
        ap = int(js.get("apex_frame", tk))
        ld = int(js.get("landing_frame", ap))
        pr = int(js.get("prep_frame", max(0, tk - 4)))
        rc = int(js.get("recovery_frame", min(N - 1, ld + 4)))
        if not (0 <= tk < N and 0 <= ld < N and tk <= ld):
            continue
        ap = max(tk, min(ld, ap))

        # Reference times aligned cleanly to frame_ts coordinate system
        def ref_time_for(frame_i: int, key_t: str) -> float:
            ft = frame_ts[max(0, min(N - 1, frame_i))]
            if key_t in js and js[key_t] is not None:
                cand = float(js[key_t])
                # Use provided timestamp if in same epoch as frame_ts; else frame_ts[frame_i]
                if abs(cand - ft) <= 0.5:
                    return cand
            return ft

        ref_tk_t = ref_time_for(tk, "takeoff_t")
        ref_ap_t = ref_time_for(ap, "apex_t")
        ref_ld_t = ref_time_for(ld, "landing_t")

        win_lo = max(0, min(pr, tk - 3))
        win_hi = min(N - 1, max(rc, ld + 3))
        core_lo = max(0, tk - 3)
        core_hi = min(N - 1, ld + 3)

        # Peak R15 lowest-foot sole and pelvis Y inside jump window
        sole_slice = lowest_foot_ys[core_lo:core_hi + 1]
        root_y_slice = root_arr[core_lo:core_hi + 1, 1]
        peak_sole_rel_i = int(np.argmax(sole_slice))
        r15_peak_sole_y = float(sole_slice[peak_sole_rel_i])
        r15_peak_sole_frame = core_lo + peak_sole_rel_i

        # Pelvis apex (prefer root_y argmax when pelvis actually lifts > 1cm; else sole peak)
        pelvis_span_range = float(np.max(root_y_slice) - np.min(root_y_slice))
        if pelvis_span_range >= 0.015:
            r15_apex_frame = core_lo + int(np.argmax(root_y_slice))
        else:
            r15_apex_frame = r15_peak_sole_frame

        r15_apex_sole_y = float(lowest_foot_ys[r15_apex_frame])
        r15_peak_pelvis_lift = float(np.max(root_y_slice) - standing_root_y)
        clearance_pass = r15_peak_sole_y >= 0.040
        if clearance_pass:
            jumps_cleared += 1

        # Detect R15 takeoff & landing frames using 3.0cm sole liftoff threshold around apex
        liftoff_thresh = 0.030
        if r15_peak_sole_y >= liftoff_thresh:
            anchor_f = r15_apex_frame if lowest_foot_ys[r15_apex_frame] >= liftoff_thresh else r15_peak_sole_frame
            r15_tk_frame = anchor_f
            while r15_tk_frame > win_lo and lowest_foot_ys[r15_tk_frame - 1] >= liftoff_thresh:
                r15_tk_frame -= 1
            r15_ld_frame = anchor_f
            while r15_ld_frame < win_hi and lowest_foot_ys[r15_ld_frame] >= liftoff_thresh:
                r15_ld_frame += 1

            tk_delta_ms = (frame_ts[r15_tk_frame] - ref_tk_t) * 1000.0
            ap_delta_ms = (frame_ts[r15_apex_frame] - ref_ap_t) * 1000.0
            ld_delta_ms = (frame_ts[r15_ld_frame] - ref_ld_t) * 1000.0
        else:
            # R15 failed to leave the ground during this jump!
            r15_tk_frame = None
            r15_ld_frame = None
            jump_dur_ms = max(100.0, (ref_ld_t - ref_tk_t) * 1000.0)
            tk_delta_ms = jump_dur_ms * 0.5
            ap_delta_ms = jump_dur_ms * 0.5
            ld_delta_ms = jump_dur_ms * 0.5

        abs_tk = abs(tk_delta_ms)
        abs_ap = abs(ap_delta_ms)
        abs_ld = abs(ld_delta_ms)
        timing_errs_all_ms.extend([abs_tk, abs_ap, abs_ld])
        apex_errs_ms.append(abs_ap)

        ref_pk_norm = float(js.get("peak_height_norm", 0.0))
        jump_evals.append({
            "jump_id": js.get("jump_id", j_idx + 1),
            "ref_frames": {"takeoff": tk, "apex": ap, "landing": ld},
            "r15_frames": {"takeoff": r15_tk_frame, "apex": r15_apex_frame, "landing": r15_ld_frame},
            "timing_delta_ms": {
                "takeoff_signed_ms": round(tk_delta_ms, 1),
                "apex_signed_ms": round(ap_delta_ms, 1),
                "landing_signed_ms": round(ld_delta_ms, 1),
                "mean_abs_ms": round((abs_tk + abs_ap + abs_ld) / 3.0, 1),
            },
            "ref_peak_height_norm_thu": round(ref_pk_norm, 4),
            "ref_expected_pelvis_lift_m": round(ref_pk_norm * R15_TORSO_HEIGHT, 4),
            "r15_peak_pelvis_lift_m": round(r15_peak_pelvis_lift, 4),
            "r15_apex_sole_y_m": round(r15_apex_sole_y, 4),
            "r15_peak_sole_y_m": round(r15_peak_sole_y, 4),
            "airborne_clearance_pass_ge_4cm": clearance_pass,
        })

    # Speed correlations
    if len(fbx_wrist_speeds) > 5 and np.std(fbx_wrist_speeds) > 1e-6 and np.std(ref_wrist_speeds) > 1e-6:
        wrist_speed_corr = float(np.corrcoef(fbx_wrist_speeds, ref_wrist_speeds)[0, 1])
    else:
        wrist_speed_corr = 0.0

    if len(fbx_ankle_speeds) > 5 and np.std(fbx_ankle_speeds) > 1e-6 and np.std(ref_ankle_speeds) > 1e-6:
        ankle_speed_corr = float(np.corrcoef(fbx_ankle_speeds, ref_ankle_speeds)[0, 1])
    else:
        ankle_speed_corr = None

    # Rotation jump stats: prefer Blender-evaluated qc_report.json (validate_fbx23 or validate_fbx), else animation_data
    qc_jumps = None
    if qc:
        if isinstance(qc.get("rotation_continuity"), dict) and "max_frame_to_frame_jump_deg" in qc["rotation_continuity"]:
            qc_jumps = qc["rotation_continuity"]["max_frame_to_frame_jump_deg"]
        elif "max_frame_to_frame_jump_deg" in qc:
            qc_jumps = qc["max_frame_to_frame_jump_deg"]
    if qc_jumps is not None:
        jumps_dict = qc_jumps
        rot_jump_source = "qc_report_fbx_reimport"
    else:
        jumps_dict = anim_max_jump_deg
        rot_jump_source = "animation_data_direct"
    jump_vals = list(jumps_dict.values())
    max_rot_jump = max(jump_vals) if jump_vals else 0.0
    bones_jump_gt_22 = sum(1 for v in jump_vals if v > 22.0)
    bones_jump_gt_30 = sum(1 for v in jump_vals if v > 30.0)

    # --- 4. Transparent Composite Score ---
    mean_dir_all = float(np.mean(dir_errs_obs["all"])) if dir_errs_obs["all"] else 999.0
    mean_head_pitch = float(np.mean(head_pitch_errs)) if head_pitch_errs else 0.0
    mean_torso_yaw = float(np.mean(torso_yaw_errs)) if torso_yaw_errs else 0.0
    mean_torso_roll = float(np.mean(torso_roll_errs)) if torso_roll_errs else 0.0
    mean_proj_2d = float(np.mean(proj_2d_errs)) if proj_2d_errs else 999.0
    floor_bad_pct = (foot_pen_frames + planted_float_frames) / max(N, 1) * 100.0
    clip_pct = (arm_head_clip_frames + arm_torso_clip_frames) / max(N, 1) * 100.0
    mean_slide_cm = float(np.mean(planted_foot_slide_vals)) if planted_foot_slide_vals else 0.0
    mean_jump_timing_ms = float(np.mean(timing_errs_all_ms)) if timing_errs_all_ms else 0.0
    failed_jump_frac = ((len(jump_evals) - jumps_cleared) / len(jump_evals)) if jump_evals else 0.0

    composite_penalty = (
        1.00 * mean_dir_all
        + 0.70 * mean_head_pitch
        + 0.60 * mean_torso_yaw
        + 0.60 * mean_torso_roll
        + 25.0 * mean_proj_2d
        + 0.45 * floor_bad_pct
        + 0.35 * clip_pct
        + 8.00 * (1.0 - max(0.0, wrist_speed_corr))
        + 0.05 * mean_jump_timing_ms
        + 12.0 * failed_jump_frac
        + 1.50 * max(0.0, mean_slide_cm - 0.5)
    )

    result = {
        "label": label,
        "evaluator_version": "emote23_jump_aware_v1",
        "frames": N,
        "fps": fps,
        "duration_sec": round((frame_ts[-1] - frame_ts[0] + 1.0 / max(fps, 1.0)) if N > 1 else (N / max(fps, 1.0)), 3),
        "tracking_and_observation_coverage": {
            "detection_rate_pct": round(float(md.get("detection_rate", 0.0)) * 100.0, 2),
            "detected_frames": int(md.get("detected_frames", 0)),
            "landmark_status_pct": {
                "detected": round(status_counts["detected"] / total_lm_entries * 100.0, 2),
                "interpolated": round(status_counts["interpolated"] / total_lm_entries * 100.0, 2),
                "reconstructed": round(status_counts["reconstructed"] / total_lm_entries * 100.0, 2),
            },
            "mean_upper_body_conf": round(float(vis[:N, [11, 12, 13, 14, 15, 16, 23, 24]].mean()), 4),
            "mean_lower_body_conf": round(float(vis[:N, [25, 26, 27, 28]].mean()), 4),
            "mean_head_conf": round(float(vis[:N, [0, 7, 8]].mean()), 4),
            "landmark_2d_jump_spikes_gt_006": jump_spikes_2d,
            "world_bone_length_cv_pct": round(world_bone_cv, 2),
        },
        "retargeting_fidelity_observed_only": {
            "observed_limb_samples": len(dir_errs_obs["all"]),
            "mean_3d_limb_dir_error_deg": round(mean_dir_all, 2),
            "upper_arm_dir_error_deg": round(float(np.mean(dir_errs_obs["upper_arm"])), 2) if dir_errs_obs["upper_arm"] else None,
            "forearm_dir_error_deg": round(float(np.mean(dir_errs_obs["forearm"])), 2) if dir_errs_obs["forearm"] else None,
            "upper_leg_dir_error_deg": round(float(np.mean(dir_errs_obs["upper_leg"])), 2) if dir_errs_obs["upper_leg"] else None,
            "lower_leg_dir_error_deg": round(float(np.mean(dir_errs_obs["lower_leg"])), 2) if dir_errs_obs["lower_leg"] else None,
            "leg_dir_error_deg": round(float(np.mean(dir_errs_obs["leg"])), 2) if dir_errs_obs["leg"] else None,
            "elbow_angle_error_deg": round(float(np.mean(elbow_errs)), 2) if elbow_errs else None,
            "knee_angle_error_deg": round(float(np.mean(knee_errs)), 2) if knee_errs else None,
            "torso_yaw_error_deg": round(mean_torso_yaw, 2) if torso_yaw_errs else None,
            "torso_roll_error_deg": round(mean_torso_roll, 2) if torso_roll_errs else None,
            "pelvis_roll_error_deg": round(float(np.mean(pelvis_roll_errs)), 2) if pelvis_roll_errs else None,
            "head_pitch_error_deg": round(mean_head_pitch, 2) if head_pitch_errs else None,
            "head_roll_error_deg": round(float(np.mean(head_roll_errs)), 2) if head_roll_errs else None,
            "aligned_2d_joint_pos_err_thu": round(mean_proj_2d, 4),
            "wrist_speed_correlation_r": round(wrist_speed_corr, 4),
            "ankle_speed_correlation_r": round(ankle_speed_corr, 4) if ankle_speed_corr is not None else None,
        },
        "reconstructed_or_interpolated_segments": {
            "limb_samples": len(dir_errs_recon),
            "mean_3d_limb_dir_error_deg": round(float(np.mean(dir_errs_recon)), 2) if dir_errs_recon else None,
        },
        "jump_and_airborne_metrics": {
            "planted_frames_count": len(planted_sole_ys),
            "double_stepping_frames_count": len(double_stepping_sole_ys),
            "airborne_frames_count": len(airborne_sole_ys),
            "airborne_mean_lowest_sole_y_m": round(float(np.mean(airborne_sole_ys)), 4) if airborne_sole_ys else 0.0,
            "airborne_max_lowest_sole_y_m": round(max(airborne_sole_ys), 4) if airborne_sole_ys else 0.0,
            "standing_root_y_m": round(standing_root_y, 4),
            "total_jumps": len(jump_evals),
            "jumps_with_valid_clearance_ge_4cm": jumps_cleared,
            "mean_jump_timing_error_ms": round(mean_jump_timing_ms, 1) if timing_errs_all_ms else 0.0,
            "mean_apex_timing_error_ms": round(float(np.mean(apex_errs_ms)), 1) if apex_errs_ms else 0.0,
            "per_jump": jump_evals,
        },
        "physical_and_qc": {
            "planted_min_sole_y_m": round(min(planted_sole_ys), 4) if planted_sole_ys else None,
            "planted_max_sole_y_m": round(max(planted_sole_ys), 4) if planted_sole_ys else None,
            "planted_mean_sole_y_m": round(float(np.mean(planted_sole_ys)), 4) if planted_sole_ys else None,
            "overall_min_sole_y_m": round(min(lowest_foot_ys), 4) if lowest_foot_ys else None,
            "overall_max_sole_y_m": round(max(lowest_foot_ys), 4) if lowest_foot_ys else None,
            "floor_penetration_frames_lt_neg15mm": foot_pen_frames,
            "planted_floating_frames_gt_4cm": planted_float_frames,
            "any_planted_foot_floating_frames_gt_4cm": any_planted_foot_float_frames,
            "planted_foot_slide_samples": len(planted_foot_slide_vals),
            "planted_foot_slide_mean_cm_per_frame": round(mean_slide_cm, 3),
            "arm_head_clip_frames": arm_head_clip_frames,
            "arm_torso_clip_frames": arm_torso_clip_frames,
            "root_acc_rms_overall_m_s2": round(root_acc_rms_overall, 3),
            "root_acc_rms_grounded_m_s2": round(root_acc_rms_grounded, 3),
            "rot_jump_source": rot_jump_source,
            "max_bone_rot_jump_deg": round(max_rot_jump, 2),
            "bones_with_jump_gt_22deg": bones_jump_gt_22,
            "bones_with_jump_gt_30deg": bones_jump_gt_30,
            "nan_inf_values": (qc["nan_values"] + qc["inf_values"]) if qc else None,
        },
        "composite_error_index_lower_is_better": round(composite_penalty, 2),
        "composite_formula": (
            "1.00*mean_3d_limb_dir_deg + 0.70*head_pitch_deg + 0.60*torso_yaw_deg "
            "+ 0.60*torso_roll_deg + 25.0*aligned_2d_pos_thu + 0.45*floor_bad_pct "
            "+ 0.35*clip_pct + 8.00*(1 - max(0, wrist_speed_r)) + 0.05*mean_jump_timing_ms "
            "+ 12.0*failed_jump_clearance_frac + 1.50*max(0, planted_foot_slide_cm - 0.5)"
        ),
        "metric_units": {
            "3d_limb_dir_error": "degrees (geodesic vector angle on detected vis>=0.50 limbs)",
            "elbow_knee_angle_error": "degrees (abs flexion angle diff on detected vis>=0.50 triplets)",
            "torso_yaw_roll_pelvis_roll": "degrees (XZ yaw / Y-elevation roll diff on detected vis>=0.60)",
            "head_pitch_roll": "degrees (nose-ear_mid pitch / ear-ear roll diff on detected vis>=0.60)",
            "aligned_2d_joint_pos_err": "THU (Torso-Height Units after hip-center & torso-height alignment)",
            "wrist_ankle_speed_corr": "Pearson r (dimensionless, [-1, 1])",
            "sole_y_and_pelvis_lift": "meters (Y-up world space, floor at Y=0.000m, sole offset=0.04m)",
            "planted_foot_slide": "cm/frame (horizontal XZ foot displacement on consecutive planted frames only)",
            "jump_timing_error": "milliseconds (delta vs reference takeoff/apex/landing PTS timestamps)",
            "root_acc_rms": "m/s^2 (second finite difference of HumanoidRootPart world position * fps^2)",
            "bone_rot_jump": "degrees/frame (max frame-to-frame local quaternion angle step)",
        },
    }
    return result


def main():
    p = argparse.ArgumentParser(description="Jump-Aware Roblox R15 Emote #23 Quantitative Evaluator")
    p.add_argument("--motion-json", required=True)
    p.add_argument("--anim-json", required=True)
    p.add_argument("--qc-json", default=None)
    p.add_argument("--ref-motion-json", default=None)
    p.add_argument("--label", default="candidate")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    res = evaluate(args.motion_json, args.anim_json, args.qc_json, args.ref_motion_json, args.label)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
