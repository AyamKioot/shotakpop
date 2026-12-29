# Evaluation & Iterative Refinement Report — Roblox R15 Emote #23

This report documents the baseline audit, quantitative methodology, 5 disciplined autonomous refinement cycles plus targeted ablations (`ablation_no_jump`, `cycle4b_smooth1 [rejected]`, `cycle4c_no_clearance`), visual side-by-side verification, per-jump timing/clearance results, final candidate selection, and remaining uncertainties for **Roblox R15 Emote #23**.

- **Target Subject**: Person A only (black-and-white horizontal-striped shirt, black cap/beanie + black sunglasses/eye mask, `#23` shorts, striped socks). Security guard, man in black, and background crowd fully excluded (`0` identity swaps across `200/200` frames).
- **Verified Choreography Segment**: Source `f181–f380` (`6.033s–12.667s` of `input/tiktok_ref_h264.mp4`, `1080×1920`, exact CFR `30.000 FPS`), yielding **`200 frames` (`6.667s`)**, strictly under the Roblox Marketplace `< 10.0s` emote duration limit.
- **Final Selected Deliverables**: `output/emote.fbx` (`665,596 B`), `output/emote.glb` (`256,368 B`), `output/emote.blend` (`1,703,476 B`), promoted from `candidates/cycle5_final/` (`16/16` Blender headless FBX re-import QC checks PASS, `0` warnings, `0` failures).

---

## 1. Evidence-Based Baseline Audit (`baseline_v0`)

Side-by-side visual audit (`baseline/comparison_sheet_baseline.jpg`, 18 tiles aligned to reference `start_frame=181`) combined with quantitative evaluation (`baseline/eval_report.json`, `Composite Error Index = 22.06`) against `output/motion_data.json` identified six concrete, root-caused defects:

| # | Frames / Timestamps | Severity | Observed Defect | Root Cause | Fix Applied |
| :- | :--- | :--- | :--- | :--- | :--- |
| 1 | `f10–f17` (`0.33–0.57s`), `f96–f102` (`3.20–3.40s`), `f120–f124` (`4.00–4.13s`) | **Critical** | All 3 jumps severely under-elevated (`r15_peak_sole_y = 6.7 / 7.9 / 6.4 cm` vs real video `19.2 / 13.8 / 12.0 cm` min-shoe clearance and `28–30 cm` tucked/kicked foot) with `33.3 ms` timing error | Boundary offset subtraction `off_start = z_a - z_obs[a-1]` erased up to `15.5 cm` of lift on Jump #3 (where prep `f119` had already risen to `pelvis_height_norm=+0.215`), and squat-tuck Jump #1 (`pelvis_height_norm=+0.050`) lifted shoes mainly via leg tuck rather than pelvis rise alone | **Cycle 1**: Drove airborne elevation directly from camera-warped observed shoe clearance above `floor_y_norm` fused with `pelvis_height_norm` (`r15_peak_sole_y = 18.2 / 13.4 / 10.9 cm`, `mean_jump_timing_error = 7.4–11.1 ms`, Jump #1 `0.0 / 0.0 / 0.0 ms`) |
| 2 | `f25–f28`, `f45–f48`, `f66–f70`, `f103–f104` (`34` planted frames) | **Critical** | Supporting foot classified `"planted"` floated `4.0–8.3 cm` above the floor (`planted_floating_frames_gt_4cm = 34`, individual foot `43`) while stepping foot touched `0.0 cm` | MediaPipe monocular 3D world landmarks estimated `Left` leg `4.0–5.7 cm` longer than `Right` leg (`f47`: `L=0.740m vs R=0.689m`; `f94`: `L=0.771m vs R=0.714m`); on equal-length R15 legs (`0.90m`), the stepping foot dipped lower than the planted foot, forcing the floor-penetration guard to lift the entire avatar | **Cycle 2**: Added analytical 2-bone knee-flexion floor guard (`solve_leg_floor_lift`) on the non-planted leg (or lower leg on dual-planted frames >2.5 cm apart), preserving horizontal foot XY and flat sole orientation (`planted_floating = 34 → 0`, `any_planted_foot_floating = 43 → 0`, `floor_penetration = 0`) |
| 3 | `f50–f55`, `f125–f127`, `f134–f135`, `f140–f149` (`21` frames) | **High** | Abrupt `20–35 m/s²` vertical root pops on grounded rapid footwork shuffles (`f134: 35.3 m/s²`) | Grounded double-stepping frames (`left_state="stepping", right_state="stepping"`, `phase="grounded"|"landing"`) were grouped with airborne jump frames | **Cycle 1**: Strictly separated true airborne jump frames (`20f`, `left=right="airborne"` / `phase ∈ {takeoff,ascent,apex,descent}`) from grounded double-stepping frames (`21f`, kept cleanly grounded on floor) |
| 4 | `f91–f95` (`3.03–3.17s`), `f191–f195` (`6.37–6.50s`) | **High** | `LeftLowerArm` lagged up to `53.0°` behind fast downward arm swings (`forearm_dir_error = 4.97°`, `elbow_angle_error = 3.51°`) | Three compounding factors: (a) discontinuous `bh_n.dot(torso_f) < -0.15` sign flip triggered `22` sudden 180° pole reversals; (b) `26°/f` step cap clipped genuine `48–60°/f` swings; (c) Pass 3 unconditionally ran extra `0.30` arm smoothing even on unclipped frames | **Cycles 3 & 5**: Replaced pole flip with smooth C1 `dot_f` attenuation, raised high-confidence limb cap to `40°/f` (safely below `45°/f` QC advisory), and made post-clearance arm smoothing conditional on frames where clearance actually fired (`forearm_dir_error = 4.97° → 2.70°`, `elbow_angle_error = 3.51° → 1.88°`) |
| 5 | `f61–f65` (`2.03–2.17s`) | **Medium–High** | Head drooped `-4.5°` downward while reference looked `+22.3°–26.5°` upward over shoulder (`f63: 28.3°`, `f64: 29.0°`, overall `head_pitch_error = 1.85°`) | (a) `Head` local limit `55°` clamped real `74°` over-shoulder turn; (b) `basis_from_x_and_z` projected `head_fwd` orthogonal to monocular-skewed `l_ear - r_ear` (`dot = +0.59` at `f63`), pulling pitch `-5.7°` down | **Cycles 3 & 4**: Raised anatomical cervical limit to `76°`, calibrated sunglasses eye blend (`0.12`, offset `0.23`), and introduced gaze-preserving `basis_from_z_and_x_hint(head_fwd, head_left)` (`head_pitch_error = 1.85° → 0.44°`) |
| 6 | `f000–f199` (especially `f57–f72` weight shifts, `f72 R: 7.00 cm`) | **Medium** | Planted foot slide `0.892 cm/frame` and mild lateral drift from cameraman walk-back zoom (`scale_ratio: 1.000 → 0.773`, `dx = -81.4 px`) | Differential `dx_px` integration ignored radial zoom shift, and foot-lock reset its anchor whenever stance switched `BOTH ↔ single-foot` (`f71 → f72`) | **Cycles 1 & 4**: Used `@tracker`'s RANSAC homography-compensated `root_x_comp_norm` directly, and upgraded `solve_planted_foot_lock` (`gain=0.88`) with per-foot anchor carryover across `BOTH ↔ L/R` transitions (`planted_foot_slide = 0.892 → 0.572 cm/frame`, `max_horizontal_radial_drift = 0.213m`) |

---

## 2. Quantitative Evaluation Methodology & Units (`scripts/evaluate_emote23.py`)

All candidates were re-imported directly from their exported `emote.fbx` via headless Blender (`scripts/export_preview_data23.py` with `TRUE_R15_LENGTHS` and `FOOT_SOLE_OFFSET = 0.04m`, plus `scripts/validate_fbx23.py`) and evaluated against the exact same reference `output/motion_data.json`:

- **Observed-Only vs Reconstructed Separation**:
  - Kinematic fidelity metrics (`3D Limb Dir Err`, `Elbow/Knee Angle Err`, `Torso Yaw/Roll`, `Head Pitch/Roll`, `Aligned 2D Pos Err`) are computed **strictly on directly observed joints** where `landmark_status == "detected"` **AND** `visibility >= 0.50` (`>= 0.55` for 2D position, `>= 0.60` for torso/head).
  - Across all `200 × 33` landmark entries: **`86.55%` `detected`**, **`7.52%` `interpolated`**, **`5.94%` `reconstructed`** (`1,213` directly observed limb samples vs `387` interpolated/reconstructed limb samples reported separately — never blended).
- **Explicit Metric Definitions & Physical Units**:
  - `3D Limb Dir Err (°)`: mean 3D geodesic vector angle (`arccos(dot)`) across 8 major limbs (upper arms, forearms, thighs, shins).
  - `Elbow / Knee Angle Err (°)`: mean absolute flexion-angle difference on observed joint triplets.
  - `Torso Yaw / Roll & Pelvis Roll Err (°)`: XZ azimuth and Y-elevation roll difference on `UpperTorso` / `LowerTorso`.
  - `Head Pitch / Roll Err (°)`: gaze pitch (`nose - ear_mid`) and ear-line roll (`l_ear - r_ear`) difference on `Head`.
  - `Aligned 2D Pos Err (THU)`: front-projection joint position error in **Torso-Height Units** after hip-center and torso-height normalization (using actual `1080/1920` aspect ratio).
  - `Wrist Speed Corr (r)`: Pearson correlation (`[-1, 1]`) of per-frame 3D wrist speed magnitudes.
  - `Floor Pen Frames`: frames across entire clip where lowest foot sole `< -0.015 m`.
  - `Planted Floating Frames (>4cm)`: frames where at least one foot is classified `"planted"` AND the planted sole `> +0.040 m` (zero penalty during intentional airborne jumps!). Also tracked per individual planted foot (`any_planted_foot_floating_frames_gt_4cm`).
  - `Jump Timing Err (ms)`: mean absolute delta in milliseconds between reference and R15 takeoff, apex, and landing timestamps using actual `frame_timestamps_sec`.
  - `Planted Foot Slide (cm/frame)`: horizontal XZ foot displacement measured **only** across consecutive planted frames of each foot.
  - `Root Acc RMS (m/s²)`: RMS of second finite difference of `HumanoidRootPart` world position (`× fps²`), reported both overall and on grounded-only triplets.
  - **Composite Error Index (lower is better)**:
    ```text
    Composite = 1.00 * mean_3d_limb_dir_deg
              + 0.70 * head_pitch_deg
              + 0.60 * torso_yaw_deg
              + 0.60 * torso_roll_deg
              + 25.0 * aligned_2d_pos_thu
              + 0.45 * floor_bad_pct              # (floor_pen + planted_float) / N * 100
              + 0.35 * clip_pct                   # (arm_head_clip + arm_torso_clip) / N * 100
              + 8.00 * (1 - max(0, wrist_speed_r))
              + 0.05 * mean_jump_timing_ms
              + 12.0 * failed_jump_clearance_frac # fraction of jumps with peak sole < 4cm
              + 1.50 * max(0, planted_foot_slide_cm - 0.5)
    ```

---

## 3. Multi-Cycle Refinement & Ablation Comparison

| Metric (Unit) | `ablation_no_jump` *(v2 grounding)* | `baseline_v0` | `cycle1_jump_root` | `cycle2_planted_ik` | `cycle3_arms_head` | `cycle4_polish` | `cycle4b_smooth1` *(REJECTED)* | **`cycle5_final` (SELECTED)** | Change vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3D Limb Dir Err (obs, °)** | 0.86° | 1.32° | 1.32° | 2.43° | 2.16° | 2.16° | 1.93° | **1.97°** | +0.65° *(IK floor guard trade-off)* |
| **Upper Arm Dir Err (°)** | 0.65° | 1.21° | 1.21° | 1.20° | 1.06° | 1.06° | 0.81° | **0.65°** | **-46.3%** |
| **Forearm Dir Err (°)** | 2.70° | 4.97° | 4.97° | 4.97° | 3.38° | 3.38° | 2.96° | **2.70°** | **-45.7%** |
| **Leg Dir Err (obs, °)** | 0.49° | 0.49° | 0.49° | 2.24° | 2.24° | 2.24° | 2.07° | **2.24°** | +1.75° *(eliminates 34 float frames)* |
| **Recon/Interp Limb Err (°)** | 2.65° | 4.68° | 4.68° | 4.90° | 3.18° | 3.18° | 2.86° | **2.87°** | **-38.7%** |
| **Elbow Angle Err (°)** | 1.88° | 3.51° | 3.51° | 3.51° | 2.32° | 2.32° | 2.04° | **1.88°** | **-46.4%** |
| **Knee Angle Err (°)** | 0.54° | 0.54° | 0.54° | 3.28° | 3.30° | 3.30° | 3.19° | **3.30°** | +2.76° *(planted floor lock)* |
| **Torso Yaw / Roll Err (°)** | 0.25° / 0.18° | 0.25° / 0.18° | 0.25° / 0.18° | 0.25° / 0.18° | 0.25° / 0.18° | 0.25° / 0.18° | 0.14° / 0.10° | **0.25° / 0.18°** | Maintained `<0.25°` |
| **Pelvis Roll Err (°)** | 0.07° | 0.07° | 0.07° | 0.07° | 0.07° | 0.07° | 0.05° | **0.07°** | Exact `<0.1°` |
| **Head Pitch / Roll Err (°)** | 0.44° / 0.73° | 1.85° / 0.47° | 1.85° / 0.47° | 1.85° / 0.47° | 1.79° / 0.32° | 0.44° / 0.73° | 0.36° / 0.67° | **0.44° / 0.73°** | **-76.2% pitch err** |
| **Aligned 2D Pos Err (THU)** | 0.3098 | 0.3098 | 0.3098 | 0.3066 | 0.3068 | 0.3068 | 0.3064 | **0.3066** | **-0.0032 THU** |
| **Wrist Speed Corr (r)** | 0.8227 | 0.8080 | 0.8068 | 0.7896 | 0.8141 | 0.8306 | 0.8231 | **0.8220** | **+0.0140** |
| **Jumps Cleared (≥4cm)** | 0 / 3 *(failed)* | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | **3 / 3** | **All 3 jumps valid** |
| **Airborne Max Sole Y (m)** | 0.006 m | 0.079 m | 0.188 m | 0.188 m | 0.188 m | 0.182 m | 0.182 m | **0.182 m** | **+130% true jump height** |
| **Jump Timing Err (ms)** | 111.1 ms | 33.3 ms | 7.4 ms | 7.4 ms | 7.4 ms | 11.1 ms | 11.1 ms | **11.1 ms** | **-66.7%** (`~1/3` frame) |
| **Floor Pen Frames (<-1.5cm)** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | **0 penetration** |
| **Planted Float Frames (>4cm)** | 33 | 34 | 33 | 0 | 0 | 0 | 0 | **0** | **-100%** (indiv foot `43→0`) |
| **Planted Foot Slide (cm/f)** | 0.582 | 0.892 | 0.887 | 0.876 | 0.876 | 0.572 | 0.615 *(regr.)* | **0.572** | **-35.9%** |
| **Arm-Head / Arm-Torso Clips** | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** | **0 clipping** |
| **Root Acc RMS Overall (m/s²)** | 13.29 | 10.79 | 14.90 | 15.77 | 16.08 | 14.81 | 15.91 *(regr.)* | **14.81** | Reflects real ballistic jump impulses |
| **Max Bone Rot Jump (°/f)** | 39.91° | 26.00° | 26.00° | 26.00° | 39.61° | 39.61° | 39.80° | **39.91°** | All `< 45°` QC advisory |
| **FBX QC (`validate_fbx23`)** | PASS (16/16) | PASS (16/16) | PASS (16/16) | PASS (16/16) | PASS (16/16) | PASS (16/16) | PASS (16/16) | **PASS (16/16)** | **0 warnings / 0 failures** |
| **COMPOSITE ERROR INDEX** | **35.70** | **22.06** | **20.54** | **14.27** | **13.76** | **12.42** | **12.13** *(rej.)* | **12.29** | **-44.3% vs Baseline (-65.6% vs v2)** |

### Regression Detection & Candidate Selection Decision
- **No-Jump Ablation (`ablation_no_jump`)**: Disabling jump-aware grounding crushed all 3 jumps to `0.006 m` airborne max sole height (`0.010 m` overall max; `0/3` jumps cleared, `111.1 ms` timing error, `Composite = 35.70`), proving quantitatively that v2's always-grounded approach is unusable for athletic jump choreography.
- **Rejected Regression (`cycle4b_smooth1`)**: Dropping adaptive SLERP from 2 passes to 1 pass lowered raw angular score slightly (`12.42 → 12.13`), but regressed physical motion smoothness (`RootAcc: 14.81 → 15.91 m/s²`, `+7.4%`) and planted foot stability (`Planted Foot Slide: 0.572 → 0.615 cm/f`, `+7.5%`). It was therefore **rejected** rather than promoted.
- **Selected Winner (`cycle5_final`)**: Making post-clearance arm smoothing strictly conditional on actual collision frames delivered **better arm fidelity than even `cycle4b_smooth1`** (`Forearm: 2.70° vs 2.96°`, `Elbow: 1.88° vs 2.04°`, `UpperArm: 0.65° vs 0.81°`) while keeping the smooth 2-pass root acceleration (`14.81 m/s²`), tightest planted foot lock (`0.572 cm/frame`), `0` floor penetration, `0` planted floating, `0/0` self-clipping, `3/3` full-height jumps, and `Composite = 12.29` (`-44.3%` vs baseline). Visual inspection of the 16-tile 3-way audit sheet (`candidates/cycle5_final/comparison_sheet_3way_final.jpg`) confirmed exact silhouette, jump height, over-shoulder head gaze (`f064`), and clean landing absorption across the full 6.67s clip.

---

## 4. Per-Jump Quantitative Breakdown (`cycle5_final`)

| Jump | Ref Frames (tk / ap / ld) | R15 Frames (tk / ap / ld) | Timing Delta (tk / ap / ld ms) | Ref Min-Shoe Clearance | R15 Peak Lowest Sole Y | R15 Peak Both-Feet Clearance (`validate_fbx23`) | R15 Pelvis Lift Above Standing | Pass (`≥4cm`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Jump #1** *(squat-tuck open-leg)* | `10 / 14 / 18` (`0.33 / 0.47 / 0.60s`) | `10 / 14 / 18` | **`0.0 / 0.0 / 0.0 ms`** | `19.2 cm` | **`18.2 cm`** | `27.7 cm` | `+19.3 cm` | **PASS** |
| **Jump #2** *(wide open-leg)* | `96 / 99 / 103` (`3.20 / 3.30 / 3.43s`) | `97 / 100 / 103` | `+33.3 / +33.3 / 0.0 ms` | `13.8 cm` | **`13.4 cm`** | `23.4 cm` | `+15.1 cm` | **PASS** |
| **Jump #3** *(high right-knee kick hop)* | `120 / 123 / 125` (`4.00 / 4.10 / 4.17s`) | `120 / 122 / 125` | `0.0 / -33.3 / 0.0 ms` | `12.0 cm` *(R: `28.9 cm`)* | **`10.9 cm`** | `19.1 cm` | `+17.8 cm` | **PASS** |
| **Overall** | 3 jumps (`20` airborne frames) | 3/3 matched | **Mean `11.1 ms`** | — | **Max `18.2 cm`** | **Max `27.7 cm`** | **Max `+19.3 cm`** | **3 / 3 PASS** |

---

## 5. Final FBX Re-Import & Roblox Rig Compliance (`output/emote.fbx`)

Verified by re-importing `output/emote.fbx` into an empty headless Blender 4.0.2 scene via `scripts/validate_fbx23.py`:
- **Hierarchy**: Exact 16-bone Roblox R15 skeleton (`HumanoidRootPart` → `LowerTorso` → `UpperTorso` → `Head`, arms, legs), `0` missing bones, `0` extra/Mixamo/leaf bones, `0` hierarchy mismatches.
- **Animation & Timing**: Single clean action (`169` F-curves, `33,800` keyframes, `rotation_quaternion` + `HumanoidRootPart` location), `200 frames` @ `30.0 FPS` = `6.6667s` (`< 10.0s` spec, `0.0s` delta vs `output/motion_data.json`).
- **Numerical & Structural Integrity**: `0` NaN/Inf keyframes or poses, `max_scale_drift = 0.0`, `max_limb_length_drift_m = 0.000001 m` (zero limb stretching), `0` abnormal rotation flips (`>90°/f`), `0` high-velocity warnings (`>45°/f`; max `39.91°/f` on fast `LeftLowerArm` swing at `f93`).
- **Spatial Bounds**: `HumanoidRootPart` world range `X ∈ [-0.200m, +0.172m]`, `Y ∈ [-0.157m, +0.109m]`, `Z ∈ [0.800m, 1.065m]`; max horizontal radial drift `0.213m`; start-to-end horizontal offset `0.142m`; `0` bone-sole and `0` mesh-foot floor penetration frames (`min_mesh_foot_z = -0.0065m`).
- **Sidecar Exports**: `output/emote.glb` (`256,368 B`, valid glTF v2 binary) and `output/emote.blend` (`1,703,476 B`, valid Blender file) verified alongside rest template `rig/roblox_r15_rig.blend`.

---

## 6. Uncertainties & Limitations

1. **Brief Foreground/Bystander Arm Occlusions (`5.94%` reconstructed, `7.52%` interpolated)**: Seven short 2–5 frame wrist/elbow segments (`f31–32`, `f42–43`, `f46–47`, `f54–56`, `f121–122`, `f136–137`, `f145–149`) had partial occlusion by nearby people or fast motion blur. These were tracked with explicit `"interpolated"` / `"reconstructed"` status flags and smoothed with confidence-scaled adaptive SLERP rather than counted as direct observations.
2. **Monocular Depth & R15 Blocky Proportions**: Because the source video is a single monocular smartphone camera and Roblox R15 uses rigid boxy limb proportions (`0.26m` shoulder half-width, fixed `0.90m` symmetric leg lengths), `Aligned 2D Pos Err` has an irreducible structural floor around `0.307 THU`, and monocular L/R leg-length asymmetry required `102` subtle analytical knee-lift frames (`+2.76°` mean knee-angle delta) to guarantee `0` planted floating and `0` floor penetration.
3. **Roblox Studio Desktop Testing Still Required**: All export and re-import checks were executed in headless Blender 4.0.2 and Python on Linux. Final import into desktop **Roblox Studio** (`Rig Builder R15 → Animation Editor → Import From FBX Animation → Convert to Curve Animation`) and Roblox Marketplace moderation/publishing validation must still be performed in Roblox Studio by the user.
