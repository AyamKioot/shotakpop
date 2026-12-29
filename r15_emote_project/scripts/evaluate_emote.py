#!/usr/bin/env python3
"""
Quantitative Motion Capture & Roblox R15 Retargeting Evaluator.
Compares a candidate animation (re-imported from emote.fbx via animation_data.json
+ motion_data.json) against directly observed reference landmarks.
Strictly separates directly observed segments (vis >= 0.50) from occluded/reconstructed segments.
Every metric has an explicit mathematical definition and physical unit.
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
    ("LeftUpperLeg",  23, 25, "leg"),
    ("LeftLowerLeg",  25, 27, "leg"),
    ("RightUpperLeg", 24, 26, "leg"),
    ("RightLowerLeg", 26, 28, "leg"),
]

# Foot sole bottom offset below foot bone midpoint/lowest endpoint in Y-up space
# (Foot box height = 0.08m centered on horizontal foot bone -> sole bottom = min(h,t) - 0.04m)
FOOT_SOLE_OFFSET = 0.04


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else np.array([0.0, -1.0, 0.0])


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    d = float(np.clip(np.dot(unit(u), unit(v)), -1.0, 1.0))
    return math.degrees(math.acos(d))


def mp_world_to_yup(pt: np.ndarray) -> np.ndarray:
    """
    Convert MediaPipe 3D world landmark (+X subject left, +Y down, +Z away)
    to Preview/Three.js Y-up space (+X subject left, +Y up, +Z toward viewer).
    Matches export_preview_data.py mapping (bx, bz, -by) applied to mp_to_blender (x, z, -y)
    -> (x, -y, -z).
    """
    return np.array([pt[0], -pt[1], -pt[2]], dtype=np.float64)


def evaluate(
    motion_json: str,
    anim_json: str,
    qc_json: str | None = None,
    ref_motion_json: str | None = None,
    label: str = "candidate",
) -> dict:
    with open(motion_json) as f:
        md = json.load(f)
    with open(anim_json) as f:
        ad = json.load(f)
    # Optional common reference motion data for fair apples-to-apples comparison
    if ref_motion_json:
        with open(ref_motion_json) as f:
            rmd = json.load(f)
    else:
        rmd = md

    qc = None
    if qc_json and Path(qc_json).is_file():
        with open(qc_json) as f:
            qc = json.load(f)

    wlm = np.array(md["world_landmarks"], dtype=np.float64)
    ilm = np.array(md["image_landmarks"], dtype=np.float64)
    vis = np.array(md["visibility"], dtype=np.float64)

    rwlm = np.array(rmd["world_landmarks"], dtype=np.float64)
    rilm = np.array(rmd["image_landmarks"], dtype=np.float64)
    rvis = np.array(rmd["visibility"], dtype=np.float64)

    frames = ad["frames"]
    bones = ad["bones"]
    b_idx = {name: i for i, name in enumerate(bones)}
    N = min(len(wlm), len(rwlm), len(frames))
    fps = float(ad.get("fps", 30.0))

    # --- 1. Tracking Quality Metrics ---
    diffs_2d = np.linalg.norm(np.diff(ilm[:N, :, :2], axis=0), axis=2)
    major_lms = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    jump_spikes_2d = int((diffs_2d[:, major_lms] > 0.06).sum())

    bone_pairs = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
    cvs = []
    for a, b in bone_pairs:
        lens = np.linalg.norm(wlm[:N, b] - wlm[:N, a], axis=1)
        cvs.append(float(lens.std() / max(lens.mean(), 1e-6) * 100.0))
    world_bone_cv = float(np.mean(cvs))

    # --- 2. Retargeting Fidelity Metrics (strictly on directly observed joints vis >= 0.50) ---
    dir_errs = {"upper_arm": [], "forearm": [], "leg": [], "all": []}
    elbow_errs = []
    knee_errs = []
    torso_yaw_errs = []
    torso_roll_errs = []
    head_pitch_errs = []
    head_roll_errs = []
    proj_2d_errs = []

    ref_wrist_speeds = []
    fbx_wrist_speeds = []

    # Physical / QC metrics
    lowest_foot_ys = []
    foot_pen_frames = 0
    foot_float_frames = 0
    foot_slide_vals = []
    arm_head_clip_frames = 0
    arm_torso_clip_frames = 0
    root_positions = []
    prev_l_foot = None
    prev_r_foot = None
    prev_ref_wrists = None
    prev_fbx_wrists = None

    for t in range(N):
        fr = frames[t]
        r_pts = [mp_world_to_yup(rwlm[t, i]) for i in range(33)]
        rv = rvis[t]

        # Extract FBX bone heads/tails/mids/axes
        def b_ht(name):
            arr = fr[b_idx[name]]
            h = np.array(arr[0:3], dtype=np.float64)
            tl = np.array(arr[3:6], dtype=np.float64)
            ax_x = unit(np.array(arr[6:9], dtype=np.float64))
            ax_y = unit(tl - h)
            ax_z = unit(np.cross(ax_x, ax_y))
            return h, tl, 0.5 * (h + tl), ax_x, ax_y, ax_z

        # A. 3D Limb direction error (degrees) on observed limbs
        for bname, p_lm, d_lm, grp in LIMB_SPECS:
            if rv[p_lm] >= 0.50 and rv[d_lm] >= 0.50:
                bh, bt, *_ = b_ht(bname)
                fbx_vec = bt - bh
                ref_vec = r_pts[d_lm] - r_pts[p_lm]
                err = angle_deg(fbx_vec, ref_vec)
                dir_errs[grp].append(err)
                dir_errs["all"].append(err)

        # B. Joint flexion angles (elbows & knees)
        for ua, la, sh_i, el_i, wr_i in [
            ("LeftUpperArm", "LeftLowerArm", 11, 13, 15),
            ("RightUpperArm", "RightLowerArm", 12, 14, 16),
        ]:
            if rv[sh_i] >= 0.50 and rv[el_i] >= 0.50 and rv[wr_i] >= 0.50:
                uh, ut, *_ = b_ht(ua)
                lh, lt, *_ = b_ht(la)
                fbx_ang = angle_deg(uh - ut, lt - lh)
                ref_ang = angle_deg(r_pts[sh_i] - r_pts[el_i], r_pts[wr_i] - r_pts[el_i])
                elbow_errs.append(abs(fbx_ang - ref_ang))

        for ul, ll, hp_i, kn_i, ak_i in [
            ("LeftUpperLeg", "LeftLowerLeg", 23, 25, 27),
            ("RightUpperLeg", "RightLowerLeg", 24, 26, 28),
        ]:
            if rv[hp_i] >= 0.50 and rv[kn_i] >= 0.50 and rv[ak_i] >= 0.50:
                uh, ut, *_ = b_ht(ul)
                lh, lt, *_ = b_ht(ll)
                fbx_ang = angle_deg(uh - ut, lt - lh)
                ref_ang = angle_deg(r_pts[hp_i] - r_pts[kn_i], r_pts[ak_i] - r_pts[kn_i])
                knee_errs.append(abs(fbx_ang - ref_ang))

        # C. Torso yaw & shoulder roll error
        if rv[11] >= 0.60 and rv[12] >= 0.60 and rv[23] >= 0.60 and rv[24] >= 0.60:
            _, _, _, ut_x, ut_y, ut_z = b_ht("UpperTorso")
            ref_sh_l = unit(r_pts[11] - r_pts[12])
            ref_up = unit(0.5 * (r_pts[11] + r_pts[12]) - 0.5 * (r_pts[23] + r_pts[24]))
            # Yaw in XZ plane: atan2(z, x) of left shoulder vector
            fbx_yaw = math.degrees(math.atan2(ut_x[2], ut_x[0]))
            ref_yaw = math.degrees(math.atan2(ref_sh_l[2], ref_sh_l[0]))
            dyaw = abs((fbx_yaw - ref_yaw + 180) % 360 - 180)
            torso_yaw_errs.append(dyaw)

            # Lateral shoulder roll (elevation of left vs right shoulder)
            fbx_roll = math.degrees(math.asin(float(np.clip(ut_x[1], -1.0, 1.0))))
            ref_roll = math.degrees(math.asin(float(np.clip(ref_sh_l[1], -1.0, 1.0))))
            torso_roll_errs.append(abs(fbx_roll - ref_roll))

        # D. Head pitch & roll error (nose - ear_mid gives true level gaze; l_ear - r_ear gives exact roll)
        if rv[0] >= 0.60 and rv[7] >= 0.60 and rv[8] >= 0.60:
            _, _, _, hd_x, hd_y, hd_z = b_ht("Head")
            ear_mid = 0.5 * (r_pts[7] + r_pts[8])
            ref_hfwd = unit(r_pts[0] - ear_mid)
            ref_hleft = unit(r_pts[7] - r_pts[8])
            fbx_pitch = math.degrees(math.asin(float(np.clip(hd_z[1], -1.0, 1.0))))
            ref_pitch = math.degrees(math.asin(float(np.clip(ref_hfwd[1], -1.0, 1.0))))
            head_pitch_errs.append(abs(fbx_pitch - ref_pitch))

            fbx_hroll = math.degrees(math.asin(float(np.clip(hd_x[1], -1.0, 1.0))))
            ref_hroll = math.degrees(math.asin(float(np.clip(ref_hleft[1], -1.0, 1.0))))
            head_roll_errs.append(abs(fbx_hroll - ref_hroll))

        # E. Camera-aligned 2D front-projection silhouette/joint position error (in Torso-Height Units)
        # Align FBX front-view (X, Y) to reference 2D image (x*aspect, -y) using hip center & torso height
        aspect = 1080.0 / 1920.0
        obs_pairs = [
            ("LeftUpperArm", 11, True), ("RightUpperArm", 12, True),
            ("LeftLowerArm", 13, True), ("RightLowerArm", 14, True),
            ("LeftHand", 15, True), ("RightHand", 16, True),
            ("LeftUpperLeg", 23, True), ("RightUpperLeg", 24, True),
            ("LeftLowerLeg", 25, True), ("RightLowerLeg", 26, True),
            ("LeftFoot", 27, True), ("RightFoot", 28, True),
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
        for bname, lm_i, use_head in obs_pairs:
            if rv[lm_i] >= 0.55:
                bh, bt, *_ = b_ht(bname)
                p_fbx = ((bh[:2] if use_head else bt[:2]) - fbx_hip_2d) / fbx_th
                p_ref = (np.array([rilm[t, lm_i, 0] * aspect, -rilm[t, lm_i, 1]]) - ref_hip_2d) / ref_th
                frame_jerrs.append(float(np.linalg.norm(p_fbx - p_ref)))
        if frame_jerrs:
            proj_2d_errs.append(float(np.mean(frame_jerrs)))

        # F. Wrist speed correlation (measures timing & accent fidelity)
        lw_h, *_ = b_ht("LeftHand")
        rw_h, *_ = b_ht("RightHand")
        cur_fbx_w = np.concatenate([lw_h, rw_h])
        cur_ref_w = np.concatenate([r_pts[15], r_pts[16]])
        if prev_fbx_wrists is not None:
            fbx_wrist_speeds.append(float(np.linalg.norm(cur_fbx_w - prev_fbx_wrists)))
            ref_wrist_speeds.append(float(np.linalg.norm(cur_ref_w - prev_ref_wrists)))
        prev_fbx_wrists = cur_fbx_w
        prev_ref_wrists = cur_ref_w

        # G. Foot floor contact, penetration, floating & sliding
        lf_h, lf_t, lf_m, *_ = b_ht("LeftFoot")
        rf_h, rf_t, rf_m, *_ = b_ht("RightFoot")
        lf_sole = min(lf_h[1], lf_t[1]) - FOOT_SOLE_OFFSET
        rf_sole = min(rf_h[1], rf_t[1]) - FOOT_SOLE_OFFSET
        low_sole = min(lf_sole, rf_sole)
        lowest_foot_ys.append(low_sole)

        if low_sole < -0.015:
            foot_pen_frames += 1
        if low_sole > 0.040:
            foot_float_frames += 1

        if prev_l_foot is not None:
            if lf_sole < 0.030:
                foot_slide_vals.append(float(math.hypot(lf_m[0] - prev_l_foot[0], lf_m[2] - prev_l_foot[2]) * 100.0))
            if rf_sole < 0.030:
                foot_slide_vals.append(float(math.hypot(rf_m[0] - prev_r_foot[0], rf_m[2] - prev_r_foot[2]) * 100.0))
        prev_l_foot = lf_m
        prev_r_foot = rf_m

        # H. Self-collision check (hands/wrists inside Head or UpperTorso bounding ellipsoid)
        _, _, hd_m, hd_x, hd_y, hd_z = b_ht("Head")
        _, _, ut_m, ut_x, ut_y, ut_z = b_ht("UpperTorso")
        head_clipped = False
        torso_clipped = False
        for hand_name in ("LeftHand", "RightHand"):
            hh, ht, hm, *_ = b_ht(hand_name)
            for pt in (hh, hm, ht):
                # Local coords inside head box (half-extents 0.12, 0.12, 0.12)
                dh = pt - hd_m
                if abs(np.dot(dh, hd_x)) < 0.115 and abs(np.dot(dh, hd_y)) < 0.115 and abs(np.dot(dh, hd_z)) < 0.115:
                    head_clipped = True
                # Local coords inside upper torso box (half-extents 0.20, 0.17, 0.11)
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

    root_arr = np.array(root_positions)
    root_acc = np.diff(root_arr, n=2, axis=0) * (fps ** 2)
    root_acc_rms = float(np.sqrt(np.mean(np.sum(root_acc ** 2, axis=1))))

    # Speed correlation
    if len(fbx_wrist_speeds) > 5 and np.std(fbx_wrist_speeds) > 1e-6 and np.std(ref_wrist_speeds) > 1e-6:
        speed_corr = float(np.corrcoef(fbx_wrist_speeds, ref_wrist_speeds)[0, 1])
    else:
        speed_corr = 0.0

    # Rotation jump stats from qc_report if present
    max_rot_jump = 0.0
    abnormal_jumps = 0
    if qc and "max_frame_to_frame_jump_deg" in qc:
        jumps = list(qc["max_frame_to_frame_jump_deg"].values())
        max_rot_jump = max(jumps) if jumps else 0.0
        abnormal_jumps = sum(1 for v in jumps if v > 22.0)

    # Composite objective score (lower is better for errors; transparent weighted formula)
    # Weights reflect animator priorities: limb accuracy, head/torso fidelity, zero floor bugs, zero clipping
    mean_dir_all = float(np.mean(dir_errs["all"])) if dir_errs["all"] else 999.0
    mean_head_pitch = float(np.mean(head_pitch_errs)) if head_pitch_errs else 999.0
    mean_torso_yaw = float(np.mean(torso_yaw_errs)) if torso_yaw_errs else 999.0
    mean_torso_roll = float(np.mean(torso_roll_errs)) if torso_roll_errs else 999.0
    mean_proj_2d = float(np.mean(proj_2d_errs)) if proj_2d_errs else 999.0
    floor_bad_pct = (foot_pen_frames + foot_float_frames) / max(N, 1) * 100.0
    clip_pct = (arm_head_clip_frames + arm_torso_clip_frames) / max(N, 1) * 100.0

    composite_penalty = (
        1.0 * mean_dir_all
        + 0.7 * mean_head_pitch
        + 0.6 * mean_torso_yaw
        + 0.6 * mean_torso_roll
        + 25.0 * mean_proj_2d
        + 0.45 * floor_bad_pct
        + 0.35 * clip_pct
        + 8.0 * (1.0 - max(0.0, speed_corr))
    )

    result = {
        "label": label,
        "frames": N,
        "fps": fps,
        "duration_sec": round(N / fps, 3),
        "tracking": {
            "detection_rate_pct": round(md.get("detection_rate", 0.0) * 100.0, 2),
            "detected_frames": md.get("detected_frames", 0),
            "reconstructed_or_low_conf_foot_frames": md.get("low_foot_confidence_frames_count", 0),
            "mean_upper_body_conf": round(float(vis[:N, [11, 12, 13, 14, 15, 16, 23, 24]].mean()), 4),
            "mean_lower_body_conf_visible_f0_155": round(float(vis[:min(156, N), [25, 26, 27, 28]].mean()), 4),
            "mean_lower_body_conf_occluded_f156_end": round(float(vis[min(156, N):N, [25, 26, 27, 28]].mean()), 4) if N > 156 else 0.0,
            "landmark_2d_jump_spikes_gt_006": jump_spikes_2d,
            "world_bone_length_cv_pct": round(world_bone_cv, 2),
        },
        "retargeting_fidelity_observed_only": {
            "mean_3d_limb_dir_error_deg": round(mean_dir_all, 2),
            "upper_arm_dir_error_deg": round(float(np.mean(dir_errs["upper_arm"])), 2) if dir_errs["upper_arm"] else None,
            "forearm_dir_error_deg": round(float(np.mean(dir_errs["forearm"])), 2) if dir_errs["forearm"] else None,
            "leg_dir_error_deg": round(float(np.mean(dir_errs["leg"])), 2) if dir_errs["leg"] else None,
            "elbow_angle_error_deg": round(float(np.mean(elbow_errs)), 2) if elbow_errs else None,
            "knee_angle_error_deg": round(float(np.mean(knee_errs)), 2) if knee_errs else None,
            "torso_yaw_error_deg": round(mean_torso_yaw, 2),
            "torso_roll_error_deg": round(mean_torso_roll, 2),
            "head_pitch_error_deg": round(mean_head_pitch, 2),
            "head_roll_error_deg": round(float(np.mean(head_roll_errs)), 2) if head_roll_errs else None,
            "aligned_2d_joint_pos_err_thu": round(mean_proj_2d, 4),
            "wrist_speed_correlation": round(speed_corr, 4),
        },
        "physical_and_qc": {
            "min_foot_sole_y_m": round(min(lowest_foot_ys), 4),
            "max_foot_sole_y_m": round(max(lowest_foot_ys), 4),
            "mean_foot_sole_y_m": round(float(np.mean(lowest_foot_ys)), 4),
            "floor_penetration_frames": foot_pen_frames,
            "floating_frames_gt_4cm": foot_float_frames,
            "planted_foot_slide_mean_cm_per_frame": round(float(np.mean(foot_slide_vals)), 3) if foot_slide_vals else 0.0,
            "arm_head_clip_frames": arm_head_clip_frames,
            "arm_torso_clip_frames": arm_torso_clip_frames,
            "root_acc_rms_m_s2": round(root_acc_rms, 3),
            "max_bone_rot_jump_deg": round(max_rot_jump, 2),
            "bones_with_jump_gt_22deg": abnormal_jumps,
            "nan_inf_values": (qc["nan_values"] + qc["inf_values"]) if qc else None,
        },
        "composite_error_index_lower_is_better": round(composite_penalty, 2),
    }
    return result


def main():
    p = argparse.ArgumentParser()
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
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
