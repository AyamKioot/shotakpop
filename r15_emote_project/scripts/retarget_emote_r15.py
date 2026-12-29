#!/usr/bin/env python3
"""
Production Roblox R15 Retargeting & Export Script (Headless Blender 4.0.2).
- Builds standard 16-bone Roblox R15 armature (HumanoidRootPart + 15 R15 parts)
  with Roblox-proportioned stylized R15 proxy meshes (with front face indicator).
- Retargets MediaPipe PoseLandmarker 3D world landmarks into local quaternion
  rotations with parent-hierarchy compensation and quaternion sign continuity.
- Confidence-aware lower-leg/foot stabilization & floor grounding (prevents jitter
  when ankles/feet are occluded or cropped near the bottom frame edge).
- Exports:
    1) emote.fbx   (Roblox Studio Animation Editor ready, baked 30fps, add_leaf_bones=False)
    2) emote.glb   (Exact same animated rig + mesh for Android Three.js live preview)
    3) emote.blend (Editable Blender project)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

import bpy
from mathutils import Matrix, Quaternion, Vector

LM = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# Standard Roblox R15 bone hierarchy (16 bones)
# (name, parent, head_xyz, tail_xyz, rest_z_hint, box_scale_xyz, color_rgba)
R15_BONES = [
    ("HumanoidRootPart", None,               ( 0.00,  0.00, 0.96), ( 0.00,  0.00, 1.10), (0, -1, 0), None, None),
    ("LowerTorso",       "HumanoidRootPart", ( 0.00,  0.00, 0.96), ( 0.00,  0.00, 1.14), (0, -1, 0), (0.38, 0.21, 0.18), (0.14, 0.16, 0.22, 1.0)),
    ("UpperTorso",       "LowerTorso",       ( 0.00,  0.00, 1.14), ( 0.00,  0.00, 1.50), (0, -1, 0), (0.42, 0.23, 0.35), (0.18, 0.48, 0.88, 1.0)),
    ("Head",             "UpperTorso",       ( 0.00,  0.00, 1.50), ( 0.00,  0.00, 1.76), (0, -1, 0), (0.24, 0.24, 0.24), (0.95, 0.80, 0.52, 1.0)),

    ("LeftUpperArm",     "UpperTorso",       ( 0.26,  0.00, 1.46), ( 0.26,  0.00, 1.18), (0, -1, 0), (0.15, 0.15, 0.27), (0.18, 0.48, 0.88, 1.0)),
    ("LeftLowerArm",     "LeftUpperArm",     ( 0.26,  0.00, 1.18), ( 0.26,  0.00, 0.92), (0, -1, 0), (0.13, 0.13, 0.25), (0.95, 0.80, 0.52, 1.0)),
    ("LeftHand",         "LeftLowerArm",     ( 0.26,  0.00, 0.92), ( 0.26,  0.00, 0.80), (0, -1, 0), (0.12, 0.12, 0.11), (0.95, 0.80, 0.52, 1.0)),

    ("RightUpperArm",    "UpperTorso",       (-0.26,  0.00, 1.46), (-0.26,  0.00, 1.18), (0, -1, 0), (0.15, 0.15, 0.27), (0.18, 0.48, 0.88, 1.0)),
    ("RightLowerArm",    "RightUpperArm",    (-0.26,  0.00, 1.18), (-0.26,  0.00, 0.92), (0, -1, 0), (0.13, 0.13, 0.25), (0.95, 0.80, 0.52, 1.0)),
    ("RightHand",        "RightLowerArm",    (-0.26,  0.00, 0.92), (-0.26,  0.00, 0.80), (0, -1, 0), (0.12, 0.12, 0.11), (0.95, 0.80, 0.52, 1.0)),

    ("LeftUpperLeg",     "LowerTorso",       ( 0.11,  0.00, 0.96), ( 0.11,  0.00, 0.52), (0, -1, 0), (0.17, 0.17, 0.43), (0.14, 0.16, 0.22, 1.0)),
    ("LeftLowerLeg",     "LeftUpperLeg",     ( 0.11,  0.00, 0.52), ( 0.11,  0.00, 0.08), (0, -1, 0), (0.15, 0.15, 0.43), (0.14, 0.16, 0.22, 1.0)),
    ("LeftFoot",         "LeftLowerLeg",     ( 0.11,  0.00, 0.08), ( 0.11, -0.16, 0.02), (0,  0, 1), (0.15, 0.23, 0.08), (0.28, 0.30, 0.36, 1.0)),

    ("RightUpperLeg",    "LowerTorso",       (-0.11,  0.00, 0.96), (-0.11,  0.00, 0.52), (0, -1, 0), (0.17, 0.17, 0.43), (0.14, 0.16, 0.22, 1.0)),
    ("RightLowerLeg",    "RightUpperLeg",    (-0.11,  0.00, 0.52), (-0.11,  0.00, 0.08), (0, -1, 0), (0.15, 0.15, 0.43), (0.14, 0.16, 0.22, 1.0)),
    ("RightFoot",        "RightLowerLeg",    (-0.11,  0.00, 0.08), (-0.11, -0.16, 0.02), (0,  0, 1), (0.15, 0.23, 0.08), (0.28, 0.30, 0.36, 1.0)),
]

# Max local rotation angle (degrees) per bone to prevent anatomically impossible twists
MAX_LOCAL_ANGLE_DEG = {
    "LowerTorso": 45.0,
    "UpperTorso": 50.0,
    "Head": 65.0,
    "LeftUpperArm": 150.0,
    "RightUpperArm": 150.0,
    "LeftLowerArm": 145.0,
    "RightLowerArm": 145.0,
    "LeftHand": 70.0,
    "RightHand": 70.0,
    "LeftUpperLeg": 115.0,
    "RightUpperLeg": 115.0,
    "LeftLowerLeg": 125.0,
    "RightLowerLeg": 125.0,
    "LeftFoot": 55.0,
    "RightFoot": 55.0,
}


def safe_norm(v: Vector, fallback: Vector) -> Vector:
    return fallback.normalized() if v.length < 1e-6 else v.normalized()


def basis_from_y_and_z_hint(y_vec: Vector, z_hint: Vector, fallback_z: Vector = Vector((0, -1, 0))) -> Matrix:
    y = safe_norm(y_vec, Vector((0, 0, 1)))
    z_proj = z_hint - y * z_hint.dot(y)
    if z_proj.length < 1e-5:
        z_proj = fallback_z - y * fallback_z.dot(y)
    if z_proj.length < 1e-5:
        alt = Vector((1, 0, 0)) if abs(y.x) < 0.9 else Vector((0, 1, 0))
        z_proj = alt - y * alt.dot(y)
    z = z_proj.normalized()
    x = y.cross(z).normalized()
    z = x.cross(y).normalized()
    return Matrix((
        (x.x, y.x, z.x),
        (x.y, y.y, z.y),
        (x.z, y.z, z.z),
    ))


def clamp_quaternion(q: Quaternion, max_deg: float) -> Quaternion:
    q = q.normalized()
    if q.w < 0:
        q = -q
    angle_deg = math.degrees(q.angle)
    if angle_deg > max_deg and angle_deg > 1e-4:
        axis = q.axis
        return Quaternion(axis, math.radians(max_deg)).normalized()
    return q


def mp_to_blender(pt) -> Vector:
    # Right-handed +90 deg X rotation: (+X left, +Y back, +Z up; facing -Y)
    return Vector((float(pt[0]), float(pt[2]), -float(pt[1])))


def make_material(name: str, rgba: tuple[float, float, float, float]):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.45
    return mat


def build_r15_rig():
    bpy.ops.wm.read_factory_settings(use_empty=True)

    arm_data = bpy.data.armatures.new("RobloxR15_Armature")
    arm_obj = bpy.data.objects.new("RobloxR15", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = {}
    for name, parent_name, head, tail, z_hint, _, _ in R15_BONES:
        eb = arm_data.edit_bones.new(name)
        eb.head = Vector(head)
        eb.tail = Vector(tail)
        eb.align_roll(Vector(z_hint))
        if parent_name:
            eb.parent = edit_bones[parent_name]
            eb.use_connect = False
        edit_bones[name] = eb

    bpy.ops.object.mode_set(mode="OBJECT")

    rest_rot: dict[str, Matrix] = {}
    for b in arm_data.bones:
        rest_rot[b.name] = b.matrix_local.to_3x3().normalized()

    # Create stylized R15 body part meshes skinned cleanly via single-bone vertex groups
    # (works identically in both FBX and GLB!)
    mat_cache = {}
    visor_mat = make_material("Visor_Mat", (0.08, 0.10, 0.14, 1.0))

    for name, _, head, tail, _, box_scale, color in R15_BONES:
        if box_scale is None:
            continue
        mid = (Vector(head) + Vector(tail)) * 0.5
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid)
        mesh_obj = bpy.context.active_object
        mesh_obj.name = name + "_Geo"
        mesh_obj.scale = box_scale
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        # Subtle bevel for clean Roblox R15 aesthetic
        bev = mesh_obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = 0.014
        bev.segments = 2
        bpy.ops.object.modifier_apply(modifier="Bevel")

        if color not in mat_cache:
            mat_cache[color] = make_material(f"Mat_{len(mat_cache)}", color)
        mesh_obj.data.materials.append(mat_cache[color])

        # Skin to armature with 100% weight on its R15 bone
        vg = mesh_obj.vertex_groups.new(name=name)
        vg.add([v.index for v in mesh_obj.data.vertices], 1.0, "REPLACE")
        mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        mesh_obj.parent = arm_obj

        # Add front face visor on Head so facing direction is unmistakably clear in 3D preview
        if name == "Head":
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.125, 1.64))
            visor = bpy.context.active_object
            visor.name = "Head_FaceVisor"
            visor.scale = (0.16, 0.025, 0.065)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            visor.data.materials.append(visor_mat)
            vg_v = visor.vertex_groups.new(name="Head")
            vg_v.add([v.index for v in visor.data.vertices], 1.0, "REPLACE")
            mod_v = visor.modifiers.new(name="Armature", type="ARMATURE")
            mod_v.object = arm_obj
            visor.parent = arm_obj

    return arm_obj, rest_rot


def compute_frame_targets(
    pts: list[Vector],
    vis: list[float],
    img_pts: list[list[float]],
    ref_img_hip_x: float,
    ref_hip_height: float,
) -> tuple[dict[str, Matrix], Vector]:
    l_hip, r_hip = pts[LM["left_hip"]], pts[LM["right_hip"]]
    l_sh, r_sh = pts[LM["left_shoulder"]], pts[LM["right_shoulder"]]
    l_elb, r_elb = pts[LM["left_elbow"]], pts[LM["right_elbow"]]
    l_wri, r_wri = pts[LM["left_wrist"]], pts[LM["right_wrist"]]
    l_idx, r_idx = pts[LM["left_index"]], pts[LM["right_index"]]
    l_pnk, r_pnk = pts[LM["left_pinky"]], pts[LM["right_pinky"]]
    l_kne, r_kne = pts[LM["left_knee"]], pts[LM["right_knee"]]
    l_ank, r_ank = pts[LM["left_ankle"]], pts[LM["right_ankle"]]
    l_hee, r_hee = pts[LM["left_heel"]], pts[LM["right_heel"]]
    l_toe, r_toe = pts[LM["left_foot_index"]], pts[LM["right_foot_index"]]
    nose = pts[LM["nose"]]
    l_ear, r_ear = pts[LM["left_ear"]], pts[LM["right_ear"]]

    hip_mid = (l_hip + r_hip) * 0.5
    sh_mid = (l_sh + r_sh) * 0.5
    spine_mid = hip_mid.lerp(sh_mid, 0.35)
    ear_mid = (l_ear + r_ear) * 0.5
    neck = sh_mid

    hip_left = safe_norm(l_hip - r_hip, Vector((1, 0, 0)))
    sh_left = safe_norm(l_sh - r_sh, hip_left)
    torso_up = safe_norm(sh_mid - hip_mid, Vector((0, 0, 1)))

    hip_front = safe_norm(hip_left.cross(torso_up), Vector((0, -1, 0)))
    sh_front = safe_norm(sh_left.cross(torso_up), hip_front)

    root_front = safe_norm(Vector((hip_front.x, hip_front.y, 0.0)), Vector((0, -1, 0)))
    head_up = safe_norm(ear_mid - neck, torso_up)
    head_front = safe_norm(nose - ear_mid, sh_front)

    def limb_arm(sh: Vector, elb: Vector, wri: Vector, idx: Vector, pnk: Vector, torso_f: Vector):
        ua_dir = safe_norm(elb - sh, Vector((0, 0, -1)))
        la_dir = safe_norm(wri - elb, ua_dir)
        # Smooth continuous weight [0..0.45] based on bend sin-angle (no hard jump!)
        bend_hint = la_dir - ua_dir * la_dir.dot(ua_dir)
        bend_w = max(0.0, min(0.45, (bend_hint.length - 0.15) * 0.9))
        if bend_w > 1e-4 and bend_hint.length > 1e-5:
            bh_n = bend_hint.normalized()
            # Keep bend hint in same hemisphere as torso front to avoid 180-deg twist flips
            if bh_n.dot(torso_f) < 0.0:
                bh_n = -bh_n
            ua_z = safe_norm(bh_n * bend_w + torso_f * (1.0 - bend_w), torso_f)
        else:
            ua_z = torso_f
        r_ua = basis_from_y_and_z_hint(ua_dir, ua_z, torso_f)
        ua_z_actual = Vector((r_ua[0][2], r_ua[1][2], r_ua[2][2]))

        r_la = basis_from_y_and_z_hint(la_dir, ua_z_actual, torso_f)
        la_z_actual = Vector((r_la[0][2], r_la[1][2], r_la[2][2]))

        hand_tip = (idx + pnk) * 0.5
        hand_dir = safe_norm(hand_tip - wri, la_dir)
        r_ha = basis_from_y_and_z_hint(hand_dir, la_z_actual, torso_f)
        return r_ua, r_la, r_ha

    r_lua, r_lla, r_lh = limb_arm(l_sh, l_elb, l_wri, l_idx, l_pnk, sh_front)
    r_rua, r_rla, r_rh = limb_arm(r_sh, r_elb, r_wri, r_idx, r_pnk, sh_front)

    # Confidence-aware leg retargeting with continuous pole blending
    def limb_leg(hip, kne, ank, hee, toe, hip_f, v_kne, v_ank):
        w_upper = max(0.0, min(1.0, (v_kne - 0.20) / 0.45))
        w_lower = max(0.0, min(1.0, (v_ank - 0.25) / 0.45))

        raw_ul = safe_norm(kne - hip, Vector((0, 0, -1)))
        neutral_down = Vector((0, 0, -1))
        ul_dir = safe_norm(raw_ul * (0.35 + 0.65 * w_upper) + neutral_down * (0.65 * (1.0 - w_upper)), neutral_down)

        raw_ll = safe_norm(ank - kne, ul_dir)
        ll_dir = safe_norm(raw_ll * (0.20 + 0.80 * w_lower) + neutral_down * (0.80 * (1.0 - w_lower)), neutral_down)

        bend_back = ll_dir - ul_dir * ll_dir.dot(ul_dir)
        bend_w = max(0.0, min(0.45, (bend_back.length - 0.15) * 0.9)) * w_lower
        if bend_w > 1e-4 and bend_back.length > 1e-5:
            knee_f = (-bend_back).normalized()
            if knee_f.dot(hip_f) < 0.0:
                knee_f = -knee_f
            ul_z = safe_norm(knee_f * bend_w + hip_f * (1.0 - bend_w), hip_f)
        else:
            ul_z = hip_f
        r_ul = basis_from_y_and_z_hint(ul_dir, ul_z, hip_f)
        ul_z_actual = Vector((r_ul[0][2], r_ul[1][2], r_ul[2][2]))

        foot_fwd = safe_norm(toe - hee, ul_z_actual)
        if foot_fwd.dot(ul_z_actual) < 0.0:
            foot_fwd = ul_z_actual
        ll_z = safe_norm(foot_fwd * (0.4 * w_lower) + ul_z_actual * (1.0 - 0.4 * w_lower), ul_z_actual)
        r_ll = basis_from_y_and_z_hint(ll_dir, ll_z, ul_z_actual)

        flat_fwd = safe_norm(Vector((hip_f.x, hip_f.y, 0.0)), Vector((0, -1, 0)))
        raw_ft = safe_norm(toe - ank, flat_fwd)
        if raw_ft.dot(flat_fwd) < 0.15:
            raw_ft = flat_fwd
        ft_dir = safe_norm(raw_ft * (0.6 * w_lower) + flat_fwd * (1.0 - 0.6 * w_lower), flat_fwd)
        r_ft = basis_from_y_and_z_hint(ft_dir, Vector((0, 0, 1)), Vector((0, 0, 1)))
        return r_ul, r_ll, r_ft

    r_lul, r_lll, r_lf = limb_leg(l_hip, l_kne, l_ank, l_hee, l_toe, hip_front, vis[LM["left_knee"]], vis[LM["left_ankle"]])
    r_rul, r_rll, r_rf = limb_leg(r_hip, r_kne, r_ank, r_hee, r_toe, hip_front, vis[LM["right_knee"]], vis[LM["right_ankle"]])

    targets = {
        "HumanoidRootPart": basis_from_y_and_z_hint(Vector((0, 0, 1)), root_front),
        "LowerTorso": basis_from_y_and_z_hint(safe_norm(spine_mid - hip_mid, torso_up), hip_front),
        "UpperTorso": basis_from_y_and_z_hint(safe_norm(sh_mid - spine_mid, torso_up), sh_front),
        "Head": basis_from_y_and_z_hint(head_up, head_front, sh_front),
        "LeftUpperArm": r_lua,
        "LeftLowerArm": r_lla,
        "LeftHand": r_lh,
        "RightUpperArm": r_rua,
        "RightLowerArm": r_rla,
        "RightHand": r_rh,
        "LeftUpperLeg": r_lul,
        "LeftLowerLeg": r_lll,
        "LeftFoot": r_lf,
        "RightUpperLeg": r_rul,
        "RightLowerLeg": r_rll,
        "RightFoot": r_rf,
    }

    # Controlled Roblox-safe root translation:
    # - Lateral hip sway derived from 2D normalized hip center delta (clamped to +-0.18m)
    # - Vertical bounce derived from hip height when feet are visible, damped to 0 when occluded
    foot_vis = max(vis[LM["left_ankle"]], vis[LM["right_ankle"]])
    lowest_foot_z = min(l_ank.z, r_ank.z, l_hee.z, r_hee.z)
    hip_h = hip_mid.z - lowest_foot_z
    z_weight = max(0.0, min(1.0, (foot_vis - 0.30) / 0.45))
    raw_dz = (hip_h - ref_hip_height) * z_weight
    root_dz = max(-0.16, min(0.10, raw_dz))

    img_hip_x = 0.5 * (img_pts[LM["left_hip"]][0] + img_pts[LM["right_hip"]][0])
    # Scaled lateral sway (positive image X = +X in Blender space)
    root_dx = max(-0.18, min(0.18, (img_hip_x - ref_img_hip_x) * 1.1))

    return targets, Vector((root_dx, 0.0, root_dz))


def retarget_and_export(in_json: str, out_fbx: str, out_glb: str, out_blend: str) -> dict:
    with open(in_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    world_lms = data["world_landmarks"]
    img_lms = data["image_landmarks"]
    vis_all = data["visibility"]
    fps = float(data.get("fps", 30.0))
    frame_count = len(world_lms)

    # Reference standing hip position from first 15 frames
    ref_img_hip_x = sum(0.5 * (img_lms[i][LM["left_hip"]][0] + img_lms[i][LM["right_hip"]][0]) for i in range(min(15, frame_count))) / min(15, frame_count)
    ref_heights = []
    for i in range(min(25, frame_count)):
        pts0 = [mp_to_blender(p) for p in world_lms[i]]
        hm = (pts0[LM["left_hip"]] + pts0[LM["right_hip"]]) * 0.5
        lf = min(pts0[LM["left_ankle"]].z, pts0[LM["right_ankle"]].z)
        ref_heights.append(hm.z - lf)
    ref_hip_height = sorted(ref_heights)[len(ref_heights) // 2]

    arm_obj, rest_rot = build_r15_rig()
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = frame_count

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    parent_map = {name: parent for name, parent, *_ in R15_BONES}
    bone_order = [name for name, *_ in R15_BONES]
    prev_quats: dict[str, Quaternion] = {}
    max_angle_deg: dict[str, float] = {name: 0.0 for name in bone_order}

    for name in bone_order:
        arm_obj.pose.bones[name].rotation_mode = "QUATERNION"

    root_min = Vector((1e9, 1e9, 1e9))
    root_max = Vector((-1e9, -1e9, -1e9))

    # Pass 1: Compute raw local quaternions & root offsets per frame
    quats_by_bone: dict[str, list[Quaternion]] = {name: [] for name in bone_order}
    root_offsets: list[Vector] = []

    for t in range(frame_count):
        pts = [mp_to_blender(p) for p in world_lms[t]]
        vis = vis_all[t]
        targets, root_offset = compute_frame_targets(pts, vis, img_lms[t], ref_img_hip_x, ref_hip_height)
        root_offsets.append(root_offset)

        root_min = Vector((min(root_min.x, root_offset.x), min(root_min.y, root_offset.y), min(root_min.z, root_offset.z)))
        root_max = Vector((max(root_max.x, root_offset.x), max(root_max.y, root_offset.y), max(root_max.z, root_offset.z)))

        world_rot: dict[str, Matrix] = {}
        for name in bone_order:
            r_target = targets[name]
            p_name = parent_map[name]

            if p_name is None:
                r_local = rest_rot[name].transposed() @ r_target
            else:
                r_parent_to_bone = world_rot[p_name] @ rest_rot[p_name].transposed() @ rest_rot[name]
                r_local = r_parent_to_bone.transposed() @ r_target

            q = r_local.to_quaternion().normalized()
            if name in MAX_LOCAL_ANGLE_DEG:
                q = clamp_quaternion(q, MAX_LOCAL_ANGLE_DEG[name])

            # Ensure sign continuity and cap single-frame twist spikes (> 24 deg/frame at 30fps)
            if name in prev_quats:
                pq = prev_quats[name]
                if pq.dot(q) < 0.0:
                    q = -q
                dot_val = max(-1.0, min(1.0, pq.dot(q)))
                step_deg = math.degrees(2.0 * math.acos(dot_val))
                max_step = 24.0
                if step_deg > max_step:
                    q = pq.slerp(q, max_step / step_deg).normalized()
            prev_quats[name] = q.copy()

            if p_name is None:
                world_rot[name] = rest_rot[name] @ q.to_matrix()
            else:
                world_rot[name] = world_rot[p_name] @ rest_rot[p_name].transposed() @ rest_rot[name] @ q.to_matrix()

            quats_by_bone[name].append(q)

    # Pass 2: Gentle 2-pass zero-phase SLERP smoothing ([0.25, 0.5, 0.25]) to remove micro-jitter
    for name in bone_order:
        qs = quats_by_bone[name]
        for _ in range(2):
            sm = [qs[0]]
            for t in range(1, frame_count - 1):
                q_mid = qs[t - 1].slerp(qs[t + 1], 0.5).normalized()
                if q_mid.dot(qs[t]) < 0.0:
                    q_mid = -q_mid
                sm.append(qs[t].slerp(q_mid, 0.45).normalized())
            sm.append(qs[-1])
            # Re-enforce sign continuity
            for t in range(1, frame_count):
                if sm[t - 1].dot(sm[t]) < 0.0:
                    sm[t] = -sm[t]
            qs = sm
        quats_by_bone[name] = qs

    # Pass 3: Keyframe all 16 bones
    for t in range(frame_count):
        frame_num = t + 1
        for name in bone_order:
            pb = arm_obj.pose.bones[name]
            q = quats_by_bone[name][t]
            if parent_map[name] is None:
                pb.location = root_offsets[t]
                pb.keyframe_insert(data_path="location", frame=frame_num)
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_num)

            ang = math.degrees(q.angle)
            if ang > max_angle_deg[name]:
                max_angle_deg[name] = round(ang, 2)

    bpy.ops.object.mode_set(mode="OBJECT")

    # Name action cleanly and remove any stray actions
    if arm_obj.animation_data and arm_obj.animation_data.action:
        act = arm_obj.animation_data.action
        act.name = "RobloxR15_Emote"
        for a in list(bpy.data.actions):
            if a != act:
                bpy.data.actions.remove(a)

    # 1. Export Roblox-ready FBX (armature + mesh, baked, no leaf bones, single action)
    Path(out_fbx).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(
        filepath=os.path.abspath(out_fbx),
        use_selection=False,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        axis_forward="-Z",
        axis_up="Y",
        global_scale=1.0,
    )

    # 2. Export GLB (exact same animated rig + R15 mesh for Android Three.js preview)
    Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=os.path.abspath(out_glb),
        export_format="GLB",
        export_animations=True,
        export_frame_range=True,
        export_frame_step=1,
        export_force_sampling=True,
        export_yup=True,
    )

    # 3. Save editable .blend
    Path(out_blend).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_blend))

    return {
        "rig": "Roblox R15 (16 bones)",
        "bones": bone_order,
        "frames": frame_count,
        "fps": scene.render.fps,
        "duration_sec": round(frame_count / scene.render.fps, 3),
        "root_translation_min": [round(root_min.x, 4), round(root_min.y, 4), round(root_min.z, 4)],
        "root_translation_max": [round(root_max.x, 4), round(root_max.y, 4), round(root_max.z, 4)],
        "max_bone_angle_deg": max_angle_deg,
        "fbx_bytes": os.path.getsize(out_fbx),
        "glb_bytes": os.path.getsize(out_glb),
        "blend_bytes": os.path.getsize(out_blend),
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-json", required=True)
    parser.add_argument("--out-fbx", required=True)
    parser.add_argument("--out-glb", required=True)
    parser.add_argument("--out-blend", required=True)
    args = parser.parse_args(argv)

    summary = retarget_and_export(args.in_json, args.out_fbx, args.out_glb, args.out_blend)
    print("R15_EXPORT_SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2))
    print("R15_EXPORT_SUMMARY_END")


if __name__ == "__main__":
    main()
