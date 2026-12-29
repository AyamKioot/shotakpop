# Validation & Quality Control Report — Roblox R15 Emote #23

This report strictly separates **(1) checks actually executed and measured in this Linux remote environment (Blender 4.0.2 headless, Python/FFmpeg/OpenCV, and Playwright Chromium browser)**, **(2) compliance conclusions inferred from official Roblox documentation**, and **(3) tests that have NOT been run and still MUST be performed in desktop Roblox Studio**.

> **Important Scope Notice**: No desktop Roblox Studio import, Roblox `CurveAnimation` conversion, Roblox asset publishing, or Roblox Marketplace validator execution was performed in this environment. Do **not** treat remote Blender/Python/browser checks as a substitute for live Roblox Studio testing.

---

## 1. Actually Tested & Verified in This Environment

### A. Environment & Pipeline Smoke Tests (`logs/env_smoke_test.json`) — **PASS**
- **Verified Runnable Toolchain**:
  - Python `3.12.16` (`/opt/pyenv/versions/3.12.16/bin/python3`)
  - OpenCV `5.1.0`, NumPy `2.5.5`, SciPy `1.18.1`
  - FFmpeg / FFprobe `6.1.1-3ubuntu5` (`/usr/bin/ffmpeg`)
  - MediaPipe `1.5.0` Tasks API (`PoseLandmarker` with `/home/antigravity/r15_mocap/models/pose_landmarker_heavy.task`, `30,664,242 B`; legacy `mp.solutions` absent as expected in 1.5.0)
  - `yt-dlp` `2026.12.12` (`curl_cffi` not installed)
  - Blender `4.0.2` headless (`/usr/bin/blender`, embedded Python `3.12.3` + system `numpy 1.26.4` via `/usr/lib/python3/dist-packages`, `PYENV_*` stripped)
- **Executed Smoke Tests**:
  1. Synthetic `ffmpeg` `testsrc` H.264 clip (`320×240 @ 30 FPS`, `1.0s`) probed via `ffprobe` and decoded `30/30` frames via OpenCV (`193.25 ms`).
  2. `PoseLandmarker` heavy inference on synthetic standing figure (`1,234.11 ms`, detected `1` pose with `33` image + `33` world landmarks, zero runtime errors).
  3. Headless Blender armature + keyframe FBX export (`40,044 B`) and empty-scene re-import confirmed armature, hierarchy, single action, `39` F-curves, `30 FPS`, and root Z jump preservation.
- **`/home/antigravity/env-setup.sh` Audit**: Lists `ffmpeg`, `blender`, `python3-numpy`, `opencv-python-headless`, and `mediapipe`; does **not** list `scipy` or `yt-dlp` (both are already installed and verified runnable in pyenv Python 3.12; left untouched).

### B. Source Video, Identity Tracking & Overlay Video QA (`validation/tracker_qa.json`) — **PASS**
- **Source Video (`logs/ffprobe_report.json`)**: `input/tiktok_ref.mp4` (`374404.mp4`, `1080×1920`, `h264 yuv420p`, exact CFR `30.000 FPS`, `is_vfr=false`, `417` frames / `13.900s`), transcoded timing-preserving (`max_pts_diff_sec = 0.0`) to `input/tiktok_ref_h264.mp4`.
- **Verified Dance Segment**: `start_frame=181` (`6.033s`) through `end_frame=380` (`12.667s`) = **`200 frames` @ `30.000 FPS` = `6.6667s`** (`< 10.0s`), starting 1 frame before first prep motion and ending cleanly upright with zero invented frames.
- **Data Integrity (`output/motion_data.json`, `650,087 B`; `output/tracking_report.json`, `7,581 B`)**:
  - `0` NaN/Inf values across both JSON files; strictly monotonic `frame_timestamps_sec`; exact schema & count parity between `motion_data.json` and `tracking_report.json`.
  - Target locked to **Person A only** (`200/200` frames tracked, `mean_identity_score = 0.7984`, `mean_stripe_score = 0.8870`, `0` identity swaps despite up to `7` simultaneous people).
  - Transparent joint status across major 12 joints: **`85.12%` `detected`**, `5.83%` `interpolated`, `9.04%` `reconstructed` (`86.55% / 7.52% / 5.94%` across all 33 landmarks).
  - `3` jump segments detected & verified (`Jump #1 f10–18`, `Jump #2 f96–103`, `Jump #3 f120–125`) with RANSAC background camera compensation (`121.3` mean static inliers; cumulative pan `dx=-81.44 px`, zoom scale `1.000 → 0.773`).
- **Overlay Video (`output/tracking_preview.mp4`, `3,203,861 B`)**:
  - `ffprobe` & OpenCV verified: `540×960`, `h264 yuv420p`, `30/1 FPS`, `200/200` frames decoded, `6.666667s`, **`1` stream (`0` audio)**.
  - Visually audited via `tracking/tracking_overlay_sheet.jpg` and extracted frames (`validation/tracker_audit_strip.jpg`: `f0, f14, f99, f123, f147, f199`). Person A stays locked across all jumps and finish; minor `1–2f` right-ankle interpolation lag at Jump #3 apex (`f123`) near a bystander's shoe and brief arm occlusions (`f145–f149`) are honestly tagged `interpolated`/`reconstructed`.

### C. Headless Blender 4.0.2 FBX Re-Import & Sidecar QA (`scripts/validate_fbx23.py` → `validation/fbx_validation.json`) — **PASS (16 / 16 Checks)**
Re-imported `output/emote.fbx` (`665,596 B`) into a completely empty headless Blender 4.0.2 scene:
- **Rig & Hierarchy**: `1` Armature (`RobloxR15`), **`16` exact Roblox R15 bones** (`HumanoidRootPart` → `LowerTorso` → `UpperTorso` → `Head`, left/right arms & legs), `0` missing bones, `0` extra/Mixamo/leaf bones, `0` parent-child mismatches, `16` R15 mesh parts (`*_Geo`).
- **Animation Action & Tracks**: **`1` clean Action** (`RobloxR15|Scene`, `0` extraneous actions), `169` F-curves (`rotation_quaternion` on all 16 bones + `location` on `HumanoidRootPart`), `33,800` keyframes, `0` bones missing tracks, `0` tracks targeting non-R15 bones.
- **Timing & `motion_data.json` Parity**: `200` frames (re-imported FBX frame range `[2, 201]` due to Blender's `+1` FBX import offset) @ **`30.0 FPS`** (`fps=30, fps_base=1.0`) = **`6.6667s`** (`0.0s` duration delta, `0` frame delta, `0.0` FPS delta vs `output/motion_data.json`; `< 10.0s` PASS).
- **Numerical & Structural Integrity**:
  - `NaN` values (keyframes + evaluated pose matrices): **`0`**
  - `Inf` values (keyframes + evaluated pose matrices): **`0`**
  - Unintended bone scale drift (`max_scale_drift`): **`0.000000`** across all 16 bones
  - Inter-joint limb-length stretching (`max_limb_length_drift_m`): **`0.000001 m`** (zero limb stretching)
- **Rotation Continuity**:
  - Overall maximum frame-to-frame shortest-arc quaternion jump: **`39.91°/frame`** (`LeftLowerArm` fast swing at `f93`; torso `1.83°–9.06°`, head `21.50°`, legs `7.91°–23.56°`, feet `21.72°–30.72°`).
  - Abnormal rotation flips (`> 90°/frame`): **`0`**; high-velocity advisories (`> 45°/frame`): **`0`**.
- **World-Space Root Trajectory, Jumps & Floor Bounds (Blender Z-up)**:
  - `HumanoidRootPart` world range: `X ∈ [-0.2001, +0.1718] m` (`dx = 0.372 m`), `Y ∈ [-0.1567, +0.1088] m` (`dy = 0.266 m`), `Z ∈ [0.8001, 1.0649] m` (`dz = 0.265 m`; grounded median `0.8751 m`, peak jump lift **`+0.1897 m`**).
  - Horizontal radial drift: max **`0.2129 m`**; start-to-end horizontal offset: **`0.1419 m`** (tightly centered near origin).
  - Floor penetration (`< -2.5 cm`): **`0` frames** (bone-sole min `+0.0092 m`, evaluated foot-mesh `*_Geo` min **`-0.0065 m`**).
  - Planted floating (`> 4.0 cm` on frames marked planted): **`0` frames** on evaluated foot-mesh soles (`13` frames measured at ankle-head `head.z - 0.04` solely due to natural forward toe/heel pitch while actual shoe sole rests `<= 2.4 cm` above floor).
  - Jump clearance verified on all **`3 / 3` jumps**:
    - Jump #1 (`f10–18`, peak root `f14`, `1.0649 m`): mesh-sole clearance **`17.5 cm`** (ankle-head `27.7 cm`) — `both_feet_left_floor = true`.
    - Jump #2 (`f96–103`, peak root `f100`, `1.0227 m`): mesh-sole clearance **`12.6 cm`** (ankle-head `23.4 cm`) — `both_feet_left_floor = true`.
    - Jump #3 (`f120–125`, peak root `f122`, `1.0501 m`): mesh-sole clearance **`10.1 cm`** (ankle-head `19.1 cm`) — `both_feet_left_floor = true`.
- **Sidecar Exports & Evaluation Report Audit**:
  - `output/emote.glb` (`256,368 B`): verified valid glTF 2.0 binary (`magic="glTF"`, `version=2`, exact byte length match).
  - `output/emote.blend` (`1,703,476 B`): verified valid raw Blender file (`BLENDER` header).
  - `baseline/emote.fbx` also independently validated (`16/16` structural checks PASS) and compared against `output/emote.fbx`.
  - `output/evaluation_report.md` (`18,668 B`): every metric in Section 3 (all 8 baseline/cycle/ablation columns) and Section 4 (per-jump table) was cross-checked directly against the actual `eval_report.json` files (Composite Error `22.06 → 12.29`, **`-44.3%`** vs baseline and `-65.6%` vs no-jump v2 ablation). Minor transcription discrepancies initially detected in the two secondary ablation columns were reported to `@retargeter` and verified fixed.

### D. Comparison Video & Preview Data QA — **PASS**
- `output/comparison_preview.mp4` (`2,850,623 B`): `ffprobe` & OpenCV verified **`1260×720`**, `h264 yuv420p`, `30/1 FPS`, `200/200` frames, `6.666667s`, **`1` stream (`0` audio)**. Visually audited via `validation/comparison_video_audit.jpg` (`f0, f14, f63, f99, f123, f199`) confirming fixed reference-aligned camera, clear baseline-vs-final jump elevation improvement, head gaze fix (`f63`), and grounded finish (`f199`).
- `preview/ref_segment.mp4` (`1,356,153 B`): `ffprobe` verified **`432×768`**, `h264 yuv420p`, `30/1 FPS`, `200/200` frames, `6.666667s`, **`1` stream (`0` audio)**.
- `preview/final_animation_data.json` (`283,185 B`) & `preview/baseline_animation_data.json` (`283,320 B`): directly evaluated from `output/emote.fbx` and `baseline/emote.fbx` via headless Blender (`scripts/export_preview_data23.py`).

### E. Real Browser QA via Playwright Chromium (`validation/browser_qa_report.json`) — **PASS (25 / 25 Checks on Both Targets)**
Tested independently using headless Playwright Chromium against:
1. **Local HTTP Web Preview**: `http://127.0.0.1:8767/preview/index.html` (temporary `python3 -m http.server`, stopped cleanly after QA).
2. **Standalone Offline Android HTML Artifact**: `roblox_r15_emote23_preview.html` (`4,528,888 B` / `4.32 MB`, embeds final/baseline FBX-evaluated JSON, `emote.fbx`, `emote.glb`, `motion_data.json`, and `ref_segment.mp4`).

Verified across **Android Portrait (`390×844`, 2x DPR, touch)** and **Desktop (`1280×800`)**:
- **Zero Errors**: HTTP `200`, **`0` console errors**, **`0` uncaught page errors**, **`0` failed HTTP requests (`>= 400`)**, `#errorBanner` hidden.
- **Responsive Layout & Canvas**: Android portrait `scrollWidth = 390 <= innerWidth = 390` (zero horizontal overflow); Desktop `1280 <= 1280`; `#stage` canvas rendered cleanly with real 3D bone motion (visually verified via `validation/browser_qa_android_portrait.png`, `validation/browser_qa_desktop_compare.png`, and `validation/browser_qa_standalone_android.png`).
- **All Required Controls Verified**:
  - **Playback / Pause / Restart / Loop**: Frame advanced live (`40 → 54`), Pause held exact frame (`55 == 55`), Restart reset cleanly from mid-timeline (`51 → start`), Loop toggled `ON → OFF → ON`.
  - **Exact Frame Stepping (`-1f` / `+1f`)**: Verified exact integer stepping (`11 → 12 → 13 → 12`).
  - **Timeline Scrubber, Jump HUD & Synced Reference Video (`432×768`, `readyState = 4`)**:
    - `f14` (`Frame 15/200`, `00.47s`, `refVideo = 0.467s`): `APEX`, `L: AIRBORNE (+27cm)`, `R: AIRBORNE (+18cm)`, `Root: 1.06m`.
    - `f99` (`Frame 100/200`, `03.30s`, `refVideo = 3.300s`): `APEX`, `L: AIRBORNE (+13cm)`, `R: AIRBORNE (+16cm)`, `Root: 1.02m`.
    - `f123` (`Frame 124/200`, `04.10s`, `refVideo = 4.100s`): `APEX`, `L: AIRBORNE (+11cm)`, `R: AIRBORNE (+12cm)`, `Root: 1.04m`.
    - `f199` (`Frame 200/200`, `06.63s`, `refVideo = 6.633s`): `GROUNDED`, `L: PLANTED (+0cm)`, `R: STEPPING (+2cm)`, `Root: 0.93m`.
  - **Speeds**: `0.25x`, `0.5x`, `1x`, `1.5x`, `2x` all verified active.
  - **Camera Presets**: `Ref View`, `Perspective`, `Front`, `Side`, `Back` all verified active.
  - **Overlays & Compare Modes**: `Skeleton` (`OFF/ON/OFF`), `Foot` (`ON/OFF/ON`), `Ref Panel` (`ON/OFF/ON`), `Video Ref ↔ Skeleton 2D` toggle, and `Final` / `Baseline` / `Base vs Final` split compare mode all verified.
  - **Real Browser Downloads**:
    - Local HTTP (`preview/index.html`): downloaded `emote.fbx` (`665,596 B`), `emote.glb` (`256,368 B`), `motion_data.json` (`650,087 B`), `comparison_preview.mp4` (`2,850,623 B`), `tracking_preview.mp4` (`3,203,861 B`) — exact byte matches (and final ZIP `#dlZip` verified post-packaging).
    - Standalone Android HTML: offline Blob downloads verified for `emote.fbx` (`665,596 B`), `emote.glb` (`256,368 B`), and `motion_data.json` (`650,087 B`) — exact byte matches.

---

## 2. Inferred from Official Roblox Documentation (Not Executed in Roblox Studio)

Based on Roblox's published Emote and FBX animation documentation:
- **Duration (`6.6667s`)** satisfies the Roblox Emote Marketplace requirement of under `10.0 seconds`.
- **Skeleton & FBX Export Settings** (`16` exact R15 bone names and parent links, `add_leaf_bones=False`, `bake_anim=True`, `axis_forward="-Z"`, `axis_up="Y"`, `global_scale=1.0`, single clean animation action, zero NaN/Inf, zero bone scale drift) align with Roblox's documented Blender FBX export workflow.
- **Root Movement Bounds**: `HumanoidRootPart` stays within `0.213 m` horizontal radius and `+0.190 m` vertical jump lift above standing, consistent with Roblox Emote displacement limits.

Official reference links:
- https://create.roblox.com/docs/avatar/emotes/specifications
- https://create.roblox.com/docs/avatar/emotes/export
- https://create.roblox.com/docs/avatar/emotes/import

---

## 3. Untested — Still Requires Real Verification in Desktop Roblox Studio

The following steps **could not be executed in this Linux VM** and **MUST be performed by the user in desktop Roblox Studio** before any production use or Marketplace submission:

1. **Actual FBX Import into Roblox Studio Animation Editor**: Import `emote.fbx` onto a freshly spawned Roblox R15 rig (`Rig Builder → R15 → Block Avatar`) and verify all 16 joints map cleanly with no inverted axes, unexpected offsets, or missing keyframes.
2. **Conversion to `CurveAnimation`**: Convert the imported `KeyframeSequence` via **Edit → Convert to Curve Animation** in Roblox Animation Editor and inspect interpolation smoothness on fast arm swings (`f91–f95`, `f191–f195`) and all 3 jumps (`f10–18`, `f96–103`, `f120–125`).
3. **Multi-Avatar & Layered Clothing Testing**: Preview the animation on **R15 Block**, **Rthro**, and avatars wearing **Layered Clothing / Accessories** to confirm zero torso/head clipping and clean floor contact inside Roblox's real engine.
4. **Roblox Marketplace Emote Validator & Publishing**: Publish the animation to obtain an Animation Asset ID and run Roblox's official Marketplace Emote validation and moderation flow. **This deliverable has not been uploaded to or approved by Roblox.**
5. **Optional Creative Touch-Up**: Review brief arm-occlusion segments (`f145–f149`) and Jump #3 apex right-leg tuck (`f122–f124`) in Roblox Animation Editor if fine manual keyframe stylization is desired.
