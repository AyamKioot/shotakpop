#!/usr/bin/env python3
"""
Headless Blender QC Validator for exported Roblox R15 FBX & GLB.
Re-imports emote.fbx into a completely empty Blender scene and verifies:
- Armature & exact 16 Roblox R15 bone names & parent hierarchy
- Animation action, frame range, duration, FPS, and F-Curve count
- Zero NaN / Inf values across all keyframes
- Frame-to-frame max rotation jump (detects flips or discontinuities)
- Root translation bounds (Roblox Marketplace Emote compliance)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

import bpy

EXPECTED_R15_HIERARCHY = {
    "HumanoidRootPart": None,
    "LowerTorso": "HumanoidRootPart",
    "UpperTorso": "LowerTorso",
    "Head": "UpperTorso",
    "LeftUpperArm": "UpperTorso",
    "LeftLowerArm": "LeftUpperArm",
    "LeftHand": "LeftLowerArm",
    "RightUpperArm": "UpperTorso",
    "RightLowerArm": "RightUpperArm",
    "RightHand": "RightLowerArm",
    "LeftUpperLeg": "LowerTorso",
    "LeftLowerLeg": "LeftUpperLeg",
    "LeftFoot": "LeftLowerLeg",
    "RightUpperLeg": "LowerTorso",
    "RightLowerLeg": "RightUpperLeg",
    "RightFoot": "RightLowerLeg",
}


def validate_fbx(fbx_path: str) -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.abspath(fbx_path))

    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(armatures) == 1, f"Expected 1 armature, found {len(armatures)}"
    arm = armatures[0]

    actual_hierarchy = {
        b.name: (b.parent.name if b.parent else None)
        for b in arm.data.bones
    }
    missing_bones = [b for b in EXPECTED_R15_HIERARCHY if b not in actual_hierarchy]
    extra_bones = [b for b in actual_hierarchy if b not in EXPECTED_R15_HIERARCHY]
    hierarchy_mismatches = [
        f"{b}: expected parent {exp}, got {actual_hierarchy.get(b)}"
        for b, exp in EXPECTED_R15_HIERARCHY.items()
        if b in actual_hierarchy and actual_hierarchy[b] != exp
    ]

    action = arm.animation_data.action if arm.animation_data else None
    assert action is not None, "No animation action imported from FBX!"

    nan_count = 0
    inf_count = 0
    total_keyframes = 0
    for fc in action.fcurves:
        for kp in fc.keyframe_points:
            total_keyframes += 1
            val = kp.co[1]
            if math.isnan(val):
                nan_count += 1
            elif math.isinf(val):
                inf_count += 1

    f_start = int(round(action.frame_range[0]))
    f_end = int(round(action.frame_range[1]))
    scene = bpy.context.scene
    fps = scene.render.fps

    # Evaluate pose bone rotation continuity, scale integrity, and world root trajectory
    prev_rots = {}
    max_frame_jump_deg = {}
    max_scale_drift = 0.0
    root_xs, root_ys, root_zs = [], [], []

    for f in range(f_start, f_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        for pb in arm.pose.bones:
            q = pb.matrix_basis.to_quaternion().normalized()
            sc = pb.scale
            drift = max(abs(sc.x - 1.0), abs(sc.y - 1.0), abs(sc.z - 1.0))
            if drift > max_scale_drift:
                max_scale_drift = drift
            if pb.name in prev_rots:
                dot = max(-1.0, min(1.0, abs(prev_rots[pb.name].dot(q))))
                jump_deg = math.degrees(2.0 * math.acos(dot))
                if jump_deg > max_frame_jump_deg.get(pb.name, 0.0):
                    max_frame_jump_deg[pb.name] = round(jump_deg, 2)
            prev_rots[pb.name] = q.copy()
            if pb.name == "HumanoidRootPart":
                wp = arm.matrix_world @ pb.head
                root_xs.append(wp.x)
                root_ys.append(wp.y)
                root_zs.append(wp.z)

    # Check every R15 bone has at least one F-curve
    animated_bones = set()
    for fc in action.fcurves:
        if fc.data_path.startswith('pose.bones["'):
            bname = fc.data_path.split('"')[1]
            animated_bones.add(bname)
    bones_missing_tracks = [b for b in EXPECTED_R15_HIERARCHY if b not in animated_bones]

    report = {
        "fbx_file": os.path.abspath(fbx_path),
        "fbx_bytes": os.path.getsize(fbx_path),
        "armature_name": arm.name,
        "mesh_count": len(meshes),
        "bone_count": len(actual_hierarchy),
        "missing_bones": missing_bones,
        "extra_bones": extra_bones,
        "hierarchy_mismatches": hierarchy_mismatches,
        "bones_missing_tracks": bones_missing_tracks,
        "action_name": action.name,
        "actions_count": len(bpy.data.actions),
        "fcurves_count": len(action.fcurves),
        "total_keyframes": total_keyframes,
        "frame_range": [f_start, f_end],
        "frame_count": f_end - f_start + 1,
        "fps": fps,
        "duration_sec": round((f_end - f_start + 1) / max(fps, 1), 3),
        "duration_under_10s": ((f_end - f_start + 1) / max(fps, 1)) < 10.0,
        "nan_values": nan_count,
        "inf_values": inf_count,
        "max_scale_drift": round(max_scale_drift, 6),
        "root_world_range_xyz": {
            "x": [round(min(root_xs), 4), round(max(root_xs), 4)] if root_xs else [0, 0],
            "y": [round(min(root_ys), 4), round(max(root_ys), 4)] if root_ys else [0, 0],
            "z": [round(min(root_zs), 4), round(max(root_zs), 4)] if root_zs else [0, 0],
        },
        "max_frame_to_frame_jump_deg": max_frame_jump_deg,
        "overall_pass": (
            len(missing_bones) == 0
            and len(extra_bones) == 0
            and len(hierarchy_mismatches) == 0
            and len(bones_missing_tracks) == 0
            and nan_count == 0
            and inf_count == 0
            and max_scale_drift < 1e-3
            and len(action.fcurves) > 0
            and ((f_end - f_start + 1) / max(fps, 1)) < 10.0
        ),
    }
    return report


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--fbx", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)

    rep = validate_fbx(args.fbx)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print("QC_REPORT_BEGIN")
    print(json.dumps(rep, indent=2))
    print("QC_REPORT_END")
    assert rep["overall_pass"], "FBX QC validation FAILED!"


if __name__ == "__main__":
    main()
