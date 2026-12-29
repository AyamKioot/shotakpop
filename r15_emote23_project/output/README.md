# Roblox R15 Emote #23 — Production Animation Bundle

3D **Roblox R15 (16-bone)** dance emote animation created via identity-locked monocular pose tracking, camera/ground-plane compensation, jump-aware R15 retargeting, and 5 autonomous quantitative + visual refinement cycles from the uploaded reference video (`374404.mp4`, Person A only).

---

## Asset Summary

- **Target Subject**: Person A only (black-and-white horizontal-striped shirt, black beanie + dark eyewear, `#23` black shorts, striped socks). Nearby bystanders (security guard, man in black, crowd) excluded (`0` identity swaps across `200/200` frames).
- **Target Rig**: Standard Roblox R15 (`HumanoidRootPart` + 15 R15 bones, exact hierarchy, zero Mixamo/leaf bones).
- **Segment & Timing**: **`200 frames` @ `30.0 FPS` = `6.667 seconds`** (`source f181–f380`, `6.033s–12.667s` of `374404.mp4`), strictly under Roblox Marketplace's `< 10.0s` limit.
- **Choreography Highlights**: Includes all **3 verified athletic jumps** (`Jump #1` squat-tuck open-leg at `0.33–0.60s`, `Jump #2` wide open-leg at `3.20–3.43s`, `Jump #3` high right-knee kick hop at `4.00–4.17s`), over-shoulder look (`2.03–2.17s`), rapid footwork, fast arm accents, and clean upright landing/finish.
- **Verified Quality (`output/evaluation_report.md` & `output/validation_report.md`)**:
  - **FBX QC (`validate_fbx23.py` in headless Blender 4.0.2)**: **16 / 16 PASS** (`0` warnings, `0` failures, `0` NaN/Inf, `0.0` scale drift, `1e-6 m` limb-length drift, `0` abnormal rotation flips, `0` floor penetration, `0` mesh-sole planted floating, `3/3` jumps airborne).
  - **Refinement Gain**: Composite Error Index reduced **`22.06 → 12.29` (`-44.3%` vs baseline, `-65.6%` vs always-grounded v2 ablation)**; planted foot slide `0.892 → 0.572 cm/frame`; jump timing error `33.3 → 11.1 ms`; `0/0` arm-head & arm-torso self-clipping.

---

## Bundle Contents (`roblox_r15_emote23_final.zip`)

| Path | Description |
| :--- | :--- |
| `emote.fbx` | Final Roblox R15 FBX animation ready to import into **Roblox Studio Animation Editor** (`665 KB`). |
| `emote.blend` | Editable Blender 4.0.2 scene containing the animated 16-bone R15 rig and preview geometry (`1.7 MB`). |
| `emote.glb` | Binary glTF 2.0 export of the final R15 animation (`256 KB`). |
| `motion_data.json` | 3D/2D MediaPipe Heavy landmarks, per-frame `landmark_status` (`detected`/`interpolated`/`reconstructed`), camera homography motion, `pelvis_height_norm`, `foot_contacts`, and `jump_segments` (`650 KB`). |
| `tracking_report.json` | Structured tracking, identity-lock, occlusion, camera-motion, and jump-segmentation summary (`7.6 KB`). |
| `tracking_preview.mp4` | Silent H.264 diagnostic overlay video (`540×960`, 30 FPS, `200f`) showing Person A skeleton, bbox, ID score, jump phase, and foot states (`3.2 MB`). |
| `comparison_preview.mp4` | Silent H.264 3-panel synchronized comparison video (`1260×720`, 30 FPS, `200f`): `REF | BASELINE R15 | FINAL R15` with fixed camera, height scale, jump phase pill, and 3-state foot markers (`2.85 MB`). |
| `preview/` | Interactive Android & desktop 3D preview (`index.html`, FBX-evaluated `final_animation_data.json` & `baseline_animation_data.json`, and 1:1 trimmed silent `ref_segment.mp4`). |
| `scripts/` | Complete Emote #23 pipeline source code (video probe, camera/jump analyzer, identity tracker, R15 retargeter, quantitative evaluator, FBX preview exporter, comparison renderer, standalone preview builder, FBX validator, ZIP packager). |
| `evaluation_report.md` | Baseline defect audit, quantitative metric definitions/formulas/units, 5-cycle + ablation benchmark table, per-jump metrics, and honest uncertainties. |
| `validation_report.md` | Honest QC report clearly separating remote Blender/Python/browser verifications, Roblox-doc inferences, and remaining Roblox Studio tests. |
| `README.md` | This guide. |

*(A self-contained offline Android HTML preview artifact, `roblox_r15_emote23_preview.html`, is also provided alongside the workspace for one-tap mobile viewing with embedded `emote.fbx`, `emote.glb`, `motion_data.json`, and `ref_segment.mp4`.)*

---

## Opening the Interactive 3D Preview

1. **Unpacked ZIP (local web server)**:
   ```bash
   cd <unpacked_bundle_dir>
   python3 -m http.server 8767
   ```
   Open `http://localhost:8767/preview/index.html` in a desktop or mobile browser. Controls include **Play/Pause**, **-1f / +1f frame stepping**, **Restart**, **Loop**, **Timeline scrubber with color-coded jump phases**, **0.25x–2x speed**, **touch/mouse orbit & pinch-zoom**, **5 camera presets (`Ref View`, `Perspective`, `Front`, `Side`, `Back`)**, **Skeleton & 3-state Foot Contact toggles**, **Final / Baseline / Base vs Final compare mode**, and **synchronized Reference Video / 2D Skeleton panel**.
2. **Offline Android Single-File Preview**: Open `roblox_r15_emote23_preview.html` directly in Chrome on Android (no server or internet required; includes offline `emote.fbx`, `emote.glb`, and `motion_data.json` downloads).

---

## Importing `emote.fbx` into Roblox Studio & Marketplace Preparation

> **Note**: Remote QC verified FBX structure and playback in headless Blender 4.0.2 and browser preview only. Always complete the steps below in desktop **Roblox Studio** before publishing.

1. **Spawn a Standard Roblox R15 Rig**:
   - Open **Roblox Studio** → **Avatar** tab → click **Rig Builder**.
   - Select **R15** → **Block Avatar** (later also test with **Rthro** and an avatar wearing **Layered Clothing**).
2. **Open the Animation Editor**:
   - In the **Avatar** tab, click **Animation Editor**.
   - Click the newly spawned R15 rig in the viewport, enter an animation name (e.g., `Emote23`), and click **Create**.
3. **Import `emote.fbx`**:
   - Click the **`...`** menu (top-left of the Animation Editor) → **Import** → **From FBX Animation...**.
   - Select **`emote.fbx`** from this bundle.
   - Confirm that the timeline loads `6.67s` (`200 frames` @ `30 FPS`) and scrub through Jump #1 (`0.33–0.60s`), Jump #2 (`3.20–3.43s`), Jump #3 (`4.00–4.17s`), and the ending (`6.63s`).
4. **Convert to `CurveAnimation`**:
   - If imported as a `KeyframeSequence`, click **Edit** (or **`...`**) → **Convert to Curve Animation** in the Animation Editor.
   - Verify smooth interpolation on fast arm swings (`3.03–3.17s`, `6.37–6.50s`) and clean floor contact on landing frames.
5. **Verify in Roblox Studio Viewport**:
   - Test playback on **R15 Block**, **Rthro**, and **Layered Clothing / Accessories**.
   - Check that root displacement stays comfortably centered, feet do not sink through the baseplate, and all 3 jumps lift cleanly off the ground.
6. **Publish Animation ID**:
   - In the Animation Editor, click **`...`** → **Publish to Roblox...**.
   - Fill in title/description, click **Submit**, and copy the generated **Animation Asset ID** (`rbxassetid://<ID>`).
7. **Emote Marketplace Preparation**:
   - Follow Roblox's official Emote technical specifications, validation rules, and upload workflow before submitting to Marketplace:
     - Emote Specifications: https://create.roblox.com/docs/avatar/emotes/specifications
     - Exporting Emotes (Blender / Maya): https://create.roblox.com/docs/avatar/emotes/export
     - Importing & Testing in Roblox Studio: https://create.roblox.com/docs/avatar/emotes/import

---

## Reproducing the Pipeline (Linux / Headless Blender 4.0.2)

```bash
# 1. Validate FBX + sidecars via headless Blender re-import (auto-strips PYENV_*)
python3 scripts/validate_fbx23.py \
  --fbx output/emote.fbx \
  --motion-json output/motion_data.json \
  --glb output/emote.glb \
  --blend output/emote.blend \
  --out-json validation/fbx_validation.json

# 2. Evaluate quantitative jump-aware fidelity metrics
python3 scripts/evaluate_emote23.py \
  --motion-json output/motion_data.json \
  --anim-json preview/final_animation_data.json \
  --qc-json validation/fbx_validation.json \
  --out-json validation/eval_check.json \
  --label cycle5_final

# 3. Package & verify the clean final deliverable ZIP
python3 scripts/package_zip23.py \
  --out-zip output/roblox_r15_emote23_final.zip \
  --manifest-out validation/zip_manifest.json
```
