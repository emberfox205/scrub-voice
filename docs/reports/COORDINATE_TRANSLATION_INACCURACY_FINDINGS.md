# Coordinate Translation & Plunge Drift Findings (Problem 2 Handoff)

**Date:** 2026-12-03 (Updated: 2026-12-04, independently reviewed 2026-12-04)  
**Scope:** Investigation and solution design for intermittent XY plunge drift between vision grasp estimation and robot TCP arrival (Problem 2). This document separates **directly observed code/math facts**, **ruled-out leads**, **open hardware checks**, and **concrete solutions**.

---

## 0. Independent Review Summary (2026-12-04)

Every numeric claim below was re-derived from the repository state (`camera_extrinsics.json`, `waypoints.json`, `scene.xml`, git history) with an independent script: nominal UR10e DH forward kinematics, an analytic re-composition of `scene.xml` frames, and pinhole/ray geometry. Overall the original analysis holds up. The diagnosis (bad inputs into a correct `SE(3)` chain) and the phased plan are sound. The review **corrects four details**, **downgrades one piece of evidence**, and **adds six findings**, including one cheap and likely contributor to the *intermittent* part of the symptom (§2.2.1).

| Claim | Verdict | Note |
|---|---|---|
| §2.1 Transform chain is algebraically correct | ✅ Confirmed | New §2.1.1 spells out which TCP quantities actually affect XY. |
| §2.2 Unmasked `5×5` depth + `scan_height_m` fallback | ✅ Confirmed, ✏️ numbers refined | True optical depth is **~0.40 m**, not 0.43–0.44 m (§2.2). Mask contamination matters much less than the dropout fallback. |
| §2.2.1 Only 2 warm-up frames after a cold pipeline start | 🆕 New | Depth auto-exposure has not converged, so dropouts are more likely. Plausible driver of *intermittency*. |
| §2.3 `T_tcp_cam` is CAD-derived (from `rg2_tcp x=0.200`) | ✅ Confirmed exactly | Re-composing `scene.xml` gives `t = [48.05, 71.08, -190.06] mm` and an identical `R`. With `x=0.2131` it gives `t_z = -203.16 mm`. |
| §2.3 Touch-the-Dot disagrees with `T_tcp_cam` by ~15 mm | ⚠️ Weakened | `gripper_tcp[2]` was **hand-edited** (`0.02561 → 0.0151`) in `46590f4`. With the original value the discrepancy is still ~15.9 mm, but the marker was centered by eye (2 cm marker ≈ 35 px wide), so the evidence is weak. |
| §2.4 `calibrate_offset.py` math bugs | ✅ Confirmed | It also **overwrites** `camera_extrinsics.json`, so running it today would replace the CAD matrix with a worse one. |
| §2.5 TCP preset changes (182 / ~256 / ~264 mm) | ✅ Z confirmed, ⚠️ lateral weakened | Lateral offsets of a few mm are within nominal-DH FK error (they vary ±4 mm across poses that share one preset). |
| §2.6 Pixel-level biases | ✅ Confirmed (minor) | Adds a conditional letterbox mask-shift bug and an out-of-range color `exposure` option. |
| §3 False leads | ✅ Confirmed | §3.1 is generalized by §2.1.1. |
| §5 Solutions | ✅ Sound, ✏️ re-ordered | Adds Phase 0 (warm-up + multi-frame + logging), a depth-only tray-plane fallback that does not depend on TCP consistency, a fixed-pose homography calibration option, and a quantitative acceptance test. |

---

## 1. Observed Symptom

During tool retrieval, the UR10e + RG-2 assembly **sometimes** arrives slightly shifted in XY at the plunge target (`pick_pose`) rather than centered cleanly on the intended grasp point. The shift is intermittent/variable across picks rather than one constant offset every time.

> **Constraint Note:** Custom 3D-printed fingertips (`hardware/rg2_finger_w_nail.scad`) have **not** been fitted on the physical robot yet; hardware tests so far use the stock RG-2 / rubber pads.

### 1.1 How to Read the Symptom (Error Classes & Tolerance)
- **Constant at fixed `tray_pose`** (same offset every pick): hand-eye rotation/translation error, and a camera-vs-pinch-point offset. Because the scan always happens from the same `tray_pose` joints, these produce a *repeatable* bias plus a slowly varying component across the image.
- **Varies pick-to-pick** (matches "sometimes"): depth dropouts or contamination at the grasp pixel (§2.2), yaw-dependent TCP eccentricity (§2.5), image-position-dependent calibration error (§2.3), and grasp-point centering bias (§2.6).
- **Mechanical tolerance:** RG-2 jaws are symmetrically coupled. Errors **along the closing direction** (transverse to the shank) are self-centered up to roughly `±(open_width − shank)/2 ≈ ±9 mm` (`PRE_GRASP_CLEARANCE_MM = 18`), as long as no finger lands *on* the tool during the guarded plunge (that gives an early `Fz` trigger and a failed/shallow grasp). Errors **along the shank axis** are not self-corrected but are usually harmless. So a visible "slight shift" mostly matters when it is transverse and larger than ~5–9 mm.

---

## 2. Verified Facts From Code, Git History & Kinematics

### 2.1 Rigid-Body Transform Math in `GraspEstimator` Is Algebraically Sound
- In `src/vision/grasp_estimator.py` (`estimate()`, lines 295–318):
  - Pixel `(gu, gv)` is deprojected via `intrinsics.deproject_pixel_to_point(gu, gv, depth_m)`.
  - If `self.hand_eye_R`, `self.hand_eye_t`, and `depth_map_m` are present:
    $$p_{\text{tcp}} = R_{\text{tcp\_cam}} \, p_{\text{cam}} + t_{\text{tcp\_cam}}, \quad p_{\text{base}} = R_{\text{base\_tcp}} \, p_{\text{tcp}} + t_{\text{base\_tcp}}$$
  - `x_base_target = p_base[0]`, `y_base_target = p_base[1]` (`robot_pick_pose[2]` is overwritten by `src/actuators/pipeline.py:461` with calibrated `surface_calib_z`).
- The matrix composition itself is valid `SE(3)` kinematics. Drift comes from **bad inputs** (`depth_m`, `T_tcp_cam`, pixel center `(gu, gv)`, and active PolyScope TCP vs calibrated TCP), not from reversed matrix multiplication.
- Gripper yaw is also consistent: `R_tcp_cam ≈ Rz(180°)` keeps camera +Z and TCP +Z aligned (within 5.8°), so an image-plane angle maps to the same-handed rotation about tool Z, and `compose_tray_rotation()` applies it intrinsically. Yaw errors do not create XY shift by themselves.

#### 2.1.1 Which TCP Quantities Actually Affect XY (New)
Write every frame in the flange frame (tool vertical, scan orientation `R_s`, pick yaw `ψ`). The camera position used by the code is `F + R_s(tcp_live + t_tcp_cam)`. The fingertip pinch point after commanding the target is `target + R_s·Rz(ψ)(pinch − tcp_live)`. The resulting XY error is:
$$e_{xy} = R_s\big[(t_{\text{tcp\_cam}} - (c_{\text{true}} - \text{pinch}))\big] + R_s\big(R_z(\psi) - I\big)(\text{pinch} - tcp_{\text{live}}) + \text{(rotation / depth terms)}$$
Consequences:
1. **`tcp_live` cancels at `ψ = 0`.** The live PolyScope TCP (Z *and* lateral) does not bias XY directly. What matters is whether `t_tcp_cam` equals the **camera position relative to the physical pinch point**. The hand-eye has to be calibrated against the pinch point, not against "whatever TCP was active".
2. **Lateral `tcp_live ≠ pinch` gives a yaw-dependent error** of up to `2·|r|` across `ψ ∈ [−90°, +90°]` (this is the §2.5 mechanism).
3. **TCP Z only affects Z** (approach, plunge datum, and the camera-height term used by any ray–plane fallback; see §3.1).

### 2.2 Depth Query Lacks Masking & Uses the Wrong Fallback (`src/vision/grasp_estimator.py`)
- `_query_depth()` (lines 451–473) takes the median of valid depths (`0.05 < d < 1.5`) inside a **raw `5×5` pixel window** around `(int(gu), int(gv))`:
  1. **No mask intersection:** It does not restrict depth pixels to `detection.mask`. On narrow metallic shanks (`~6–12 px` wide), background tray pixels or stereo edge artifacts enter the `5×5` window.
     - *Review note:* a tool lying flat is only ~5–14 mm thick, so tray-vs-tool depth contamination alone moves XY by roughly `≤ 0.5 mm` at the center and `≤ 3–4 mm` at the image edges. The harmful cases are **flying pixels** (values between foreground and background, or far off) and **total dropout**.
  2. **Wrong dropout fallback:** If every pixel in the `5×5` patch is invalid (`0` or `NaN` from specular reflection on stainless steel), `_query_depth()` returns **`self.scan_height_m`**: the TCP Z of the scan pose (`0.2523 m` from `waypoints.json`, or live `actual_tcp[2]` passed through `pipeline.py:417-440` → `set_camera_base_tcp()`). That is **not** the camera-to-tray optical depth.
- **Corrected optical depth:** composing the CAD hand-eye with a TCP consistent with it (207 mm from the adapter, i.e. `flange_z − 0.017 m` for the camera) puts the camera at `z ≈ 0.417 m`. That gives **`Z_cam ≈ 0.39–0.41 m`** to the padded tray datum (`0.0151 m`). The earlier `0.43–0.44 m` came from combining the CAD hand-eye (207 mm TCP) with the `tray_pose` recorded under the **182 mm** preset, which puts the camera 25 mm too high. Confirm on hardware by reading the median tray depth (§4).
- **Quantified XY sensitivity at `tray_pose`** (`fx = fy = 610`, `(cx, cy) = (320, 240)`, CAD hand-eye, 5.8° tilt; re-computed):

| Pixel | `Z_cam` (m) | +10 mm depth err | +25 mm depth err | Dropout → `0.2523` | Dropout → `0.171` (263.7 mm preset live TCP) |
|---|---|---|---|---|---|
| (320, 240) | 0.404 | 1.0 mm | 2.5 mm | 15.4 mm | 23.6 mm |
| (420, 300) | 0.408 | 2.6 mm | 6.5 mm | 40.3 mm | 61.4 mm |
| (160, 120) | 0.396 | 2.8 mm | 6.9 mm | 39.9 mm | 62.4 mm |
| (600, 60) | 0.392 | 5.0 mm | 12.5 mm | 69.9 mm | 110.5 mm |

  *(Using the earlier 0.43 m assumption gives 18 / 47 mm for the first two dropout cells. The conclusion is the same: a dropout is a gross error, while normal stereo noise at 0.4 m on a matte tray is only about 1 mm RMS.)*

#### 2.2.1 Depth Captured Right After a Cold Pipeline Start (New, Likely Intermittency Driver)
- `RealSenseStream.capture_snapshot()` starts a **fresh pipeline for every pick** ("snap-and-stop"), discards only **`DEFAULT_WARMUP_FRAMES = 2`** framesets (`realsense_stream.py:30, 384-389`), then uses the very next frame.
- The **depth (stereo IR) sensor stays on auto-exposure** (`_configure_color_sensor()` only touches the color sensor), and the projector/AE need tens of frames to converge after `pipeline.start()`. Intel's own examples drop ~30 frames. Frames 3–4 after start have more holes and flying pixels, especially on specular steel. That raises the chance of a `5×5` dropout (and therefore a gross fallback error) by a random amount on each pick.
- **Cheap fix:** warm up ≥ 15–30 frames (1–2 s at 15 fps) or keep the depth stream running while at `tray_pose`, then take a **per-pixel temporal median over 5–10 depth frames** (the robot is stationary).

### 2.3 Origin & Gaps of `src/actuators/camera_extrinsics.json` vs `scene.xml`
From `git log -p` (`7a05914`, `bbbe959`, `46590f4`, `80dfa65`), `src/actuators/mujoco/models/scene.xml`, and real captures in `data/vision/realsense_capture/`:
- **Real measurements used to build `scene.xml`:**
  - `rg2_tcp` in `scene.xml` (`y = -0.00195, z = +0.00451`, `quat = [0.499596, -0.499753, 0.498662, -0.501983]`) came from real UR10e RTDE telemetry (`camera_tcp` / `sim_tray_pose` recorded on `2026-10-13`).
  - `wrist_realsense` (`pos="0.0171 0.050 0.067"`, `xyaxes="0 -1 0 0.1045 0 0.9945"`, `6.0°` PickNik tilt) reflects physical bracket/camera placement. It matches the real RealSense image perspective (`data/vision/realsense_capture/empty_bg/empty_bg_20261126_155632_0001.jpg`, where the RG-2 gripper sits in the bottom-right around `x ≈ 0.60–0.75`, matching `Y = 0.050` rather than the decorative `realsense_rgb_lens` geom at `Y = 0.015`). *(Not re-verified in this review.)*
- **How `hand_eye_transform_tcp_to_cam` was generated (commit `46590f4`):** ✅ re-verified.
  - Re-composing `camera_holder (quat 0 1 0 0) → wrist_realsense` (MuJoCo −Z-forward camera converted to OpenCV with `diag(1,−1,−1)`) against `rg2_tcp` at `hand_link x = 0.200` (`+0.007 m` adapter offset) reproduces `t = [48.05, 71.08, −190.06] mm` and the stored `R` to 5 decimals. With today's `x = 0.2131` it gives `[48.07, 71.03, −203.16] mm`.
  - So `hand_eye_transform_tcp_to_cam` was computed analytically from the nominal `scene.xml` kinematic tree (with the older `x = 0.200` `rg2_tcp`, before `80dfa65` moved it `+13.1 mm`), **not** solved from optical calibration.
- **Resulting accuracy gaps:**
  1. **Unmodeled mechanical/optical tolerances:** Nominal bracket geometry cannot capture `1–2°` of true D435 internal sensor alignment or PickNik bracket bolt play. At `~0.40 m`, `1°` of tilt error gives **`~7 mm`** of (mostly constant) XY shift, and `1°` of yaw error gives `~1.7 mm` per 100 mm off-center (position-dependent).
  2. **Touch-the-Dot vs `T_tcp_cam` (evidence weakened):**
     - The stored `calibration_poses.gripper_tcp[2] = 0.0151` was **hand-edited** in `46590f4` (originally `0.02561`). Nominal FK on `gripper_joints` with the camera-session TCP gives `z = 0.02538`, which agrees with the original value. The edited value makes the stored pair internally inconsistent (implied TCP length 274 mm vs 264 mm for `camera_tcp`).
     - With the original/FK-consistent dot position (`[+39.26, +23.42, +145.07] mm` in the `camera_tcp` frame), the CAD hand-eye predicts the dot at **`(+15.4, +24.2) px`** from the principal point (`~15.9 mm` in TCP XY; earlier reported as `15.15 mm` using the edited Z).
     - **But:** step 1 of `calibrate_offset.py` asks the operator to center a **2×2 cm paper marker** "by eye" in a crosshair drawn at `(w//2, h//2)` (not `(cx, cy)`). At 0.35 m that marker is ~35 px wide, so a 15–25 px centering error is entirely plausible. This data point **cannot** separate a real hand-eye error from operator error. It justifies proper calibration (§5 Phase 2) but does not on its own establish a 15 mm bias.
     - Projecting the `263.7 mm` TCP (`padded_contact_pose`) into `empty_bg_20261126_155632_0001.jpg` lands on the real fingertips (`norm ≈ (0.70, 0.72)`), whereas `x = 0.200` projects lower (`(0.73, 0.83)`). So the physical pinch point is better described by the 263.7 mm TCP, and `t_tcp_cam[2] = −190.06 mm` belongs to the old model TCP rather than the physical fingertips (`t_z ≈ −247 mm`). Per §2.1.1 this affects Z and ray–plane camera height, not stereo-based XY.

### 2.4 Bugs in `src/actuators/sim_ws/calibrate_offset.py` (and the `GraspEstimator` Fallback)
Lines 104–127 of `calibrate_offset.py` (mirrored by the fallback block in `src/vision/grasp_estimator.py:155-165`) contain three mathematical errors:
1. Line 114 hardcodes `R_base_cam1 = diag(1, -1, -1)`, which assumes **0° mount tilt** (ignores the ~6° bracket tilt) and a camera yaw aligned with base X. At the `sim_tray_pose` wrist yaw the camera X axis is actually ~11° off base X.
2. Line 108 sets `d_z = pose_cam[2] - pose_grip[2]` (vertical TCP travel, `~0.145–0.237 m`) instead of the optical depth `Z_cam` along the camera Z axis (`~0.35–0.41 m`).
3. Line 122 overwrites `t_tcp_cam[2] = 0.0`, forcing the camera origin onto the TCP plane instead of `~19–25 cm` toward the flange.
- A single centered dot is also **fundamentally rank-deficient**: one point at the principal point constrains 2 of 6 DOF, so no rotation information is recovered.
- **Verified synthetic test (original analysis):** at the calibration pose and dead center the errors cancel. For off-center tools or changed wrist yaws, noiseless synthetic poses give **`~10–17 mm` XY error** (and `~190–200 mm` Z error) whose direction rotates with wrist yaw.
- **Operational hazard (new):** the script **rewrites** `camera_extrinsics.json` (keeping only `gripper_exclusion_polygon`). Running it today would replace the CAD hand-eye with this degenerate one and drop `notes.pitch_bent_angle_deg`. **Do not run it until it is replaced (§5 Phase 2).**
- `src/vision/calib_viewer/viewer.py:157` draws its crosshair at `(w // 2, h // 2)` rather than `(intrinsics.cx, intrinsics.cy)`.

### 2.5 TCP Presets Recorded Inside `src/actuators/waypoints.json`
Evaluating nominal UR10e DH flange FK (`tool0`) on each saved `joints_rad` against the `tcp_pose` saved with it (re-computed):

| Waypoint (date) | TCP length along tool Z | Lateral (tool0 XY, mm) |
|---|---|---|
| `tray_pose` (2026-10-27) | **181.7 mm** | (+1.8, −4.2) |
| `sim_tray_pose` / `calibration_poses.camera_tcp` (2026-10-13) | 264.0 mm | (+1.5, −4.6) |
| `padded_contact_pose` / `table_contact_pose` (2026-11-10) | 263.0 mm | (−3.6, −3.3) |
| `home_pose` / `camera_start_pose` (2026-10-06/13) | 256.6–256.7 mm | (−4.4, +1.3) / (−3.8, +1.7) |
| `handover_pose` (2026-10-13) | 254.5 mm | (−0.7, +4.3) |

- **Confirmed:** at least three different TCP lengths were active when waypoints were recorded (~182, ~255–257, ~263–264 mm). In particular `tray_pose` was saved under a **different preset (182 mm)** from the contact datums (263 mm). The pipeline moves to `tray_pose` by **joints** and reads the live TCP, so `scan_height_m` (the dropout fallback) is `0.2523` or `~0.171` depending on which preset is active today.
- **Weakened:** the lateral components vary by ~4–5 mm across poses that clearly share one preset (e.g. home vs handover), and all poses show a ~0.3° orientation residual. That is the signature of **nominal-DH FK error** (the controller uses per-robot calibrated kinematics), so FK-derived lateral TCP differences of a few mm (the earlier "`(+5.1, +2.0) mm` vs MuJoCo") are **not conclusive**. Read the real TCP offsets from PolyScope (§4.1).
- **Why the mechanism still matters:** `moveL` with `compose_tray_rotation()` pivots about **the configured TCP**. Any real lateral offset `r` between that TCP and the physical pinch midpoint swings the fingertips through a `2r` arc across `gripper_yaw_deg ∈ [−90°, +90°]`, which is **yaw-dependent drift** (§2.1.1, term 2). Measure it directly with the pivot test (§4.2), not by FK.

### 2.6 Segmentation Mask & Pixel Centering Biases (`src/vision/`)
- **Contour-vertex PCA bias (`grasp_estimator.py:201-285`):** `cv2.PCACompute` runs on `cv2.findContours(..., cv2.CHAIN_APPROX_SIMPLE)` boundary vertices rather than mask interior pixels. Straight shank edges collapse to their endpoints while curved handle rings keep dense vertices, which pulls `center_pca` and the axis toward asymmetric handles. Even on clean synthetic MuJoCo scissors (`source="sim"`), `pixel_grasp` sits **`~1.05–1.17 px` (`~0.7–1.0 mm`)** off the local shank centerline.
- **Mask quantization (`detector.py:340`):** `cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST)` produces blocky steps. Minor, because Ultralytics already upsamples and thresholds `masks.data` to the inference size.
- **Letterbox mask shift (new, conditional):** `masks.data` is at the **letterboxed inference size**, but it is resized straight to `(w, h)` without removing the padding. At the default 640×480 (`imgsz=640`, no padding) this is harmless. If the stream negotiates **848×480 or 1280×720** (the second USB3 candidate in `_try_init_realsense()`), the ~11 px of padding is stretched into the mask, which shifts it by up to ~7 px vertically (~5 mm). Fix: use `results[0].masks.xy` polygons (original image coordinates) or `retina_masks=True`.
- **Integer truncation (`grasp_estimator.py:295`):** `_query_depth(..., int(gu), int(gv))` truncates toward zero instead of using `round()` (≤ 1 px window offset).
- **Dropped lens distortion (`realsense_stream.py:262-269`):** `CameraIntrinsics` ignores `coeffs`. D435 color distortion is usually small (`< 1.5 mm` here).
- **Color exposure option out of range (new, image-quality only):** pipeline default `exposure=66000`, but the D435 RGB `rs.option.exposure` range is `1–10000` (100 µs units). In `_configure_color_sensor()` auto-exposure is disabled *first*, then setting the exposure raises, the exception is swallowed at `DEBUG`, and **gain/AWB are never applied**. The sensor ends up in manual mode at its previous/default exposure. This does not affect the coordinate math directly, but it degrades mask quality unpredictably. Verify with `INFO` logging of `get_option()` read-backs.

### 2.7 Configuration Hygiene (New)
- `camera_extrinsics.json` `translation_offset_m` (now equal to the hand-eye translation) and `tilt_offset_deg` (`ry = 9.12°` is a rotvec component of a ~180° rotation, not the 5.8° tilt) are **stale or misleading**. They feed only the no-depth fallback path. Remove them or regenerate them consistently when the file is replaced.
- `acquire_and_estimate_grasp()` is **duplicated** in `src/actuators/pipeline.py:217` and `src/actuators/mission_runner.py:89`. Any Phase 0/1 change must land in one shared implementation (per AGENTS.md rule 9), otherwise the two paths will diverge.

---

## 3. False Leads & Rejected Workarounds Ruled Out

1. **`t_tcp_cam[2]` offset (`-190.06 mm` vs `-203.16 mm` / `~-247 mm`) is NOT a direct cause of XY drift while using valid stereo depth:**
   - `tray_pose` (`rotvec = [0.26751, -3.13018, 0.0]`) has TCP `+Z = [0.0, 0.0, -1.0]` (`0.00°` wrist tilt).
   - With valid `depth_m`, changing `t_tcp_cam[2]` by `13.1 mm` shifts the predicted base point by **`[0.00, 0.00, ±13.10] mm`** (zero XY impact; `pipeline.py` overwrites Z with `surface_calib_z`). This is a special case of §2.1.1.
   - *Caveat:* `t_tcp_cam[2]` (and the live TCP Z) **does** matter for any **ray–plane intersection** at a known table `Z`, because camera-height error scales by ray slope (`~10%` near the center, so `~1.3 mm` per 13 mm of error; with today's ~57 mm mismatch between the 263.7 mm live TCP and the CAD TCP, that becomes `~6 mm` at the center and `~12–28 mm` near the corners).
2. **`data/vision/desk.jpg` test with `ToolDetector` without `ultralytics`:**
   - The local `.venv` lacks `ultralytics` (re-confirmed), so `ToolDetector` on `desk.jpg` falls back to HSV thresholds (`detect_simulated_tools`) and produces a bogus `(0, 0, 1153, 1648)` scissors box. Do **not** cite `desk.jpg` HSV outputs as evidence of YOLO mask quality on hardware.
3. **Tilting the wrist `-6°` during `tray_pose` so the camera points straight down, then re-leveling to plunge (Ruled Out):**
   - **Does not prevent depth-induced XY drift:** only the principal-point ray is vertical; off-center pixels still have `10–25°` ray angles. At `(420, 300)` a `0.44 → 0.252 m` dropout with a flat camera still causes **`~35.9 mm`** XY error (`~4.8 mm` for `+25 mm` stereo error).
   - **Still requires 6-DOF calibration:** `GraspEstimator` already handles arbitrary camera tilt in `SE(3)`. Manually tilting `-6°` still fails if the actual optical tilt differs by `~1°` (`~7 mm`).
   - **Breaks pipeline & dataset assumptions:** `compose_tray_rotation(ref_tcp, yaw)` inherits `tray_pose`'s orientation and assumes the gripper is already vertical. Tilting would need extra un-tilt logic and a re-leveling move per pick, and it shifts the gripper blind spot away from the trained YOLO dataset and `gripper_exclusion_polygon`.

---

## 4. Open Empirical Checks for the Real Hardware Session

Before changing extrinsics or switching ray–plane to primary, verify these items directly on the physical UR10e + Pi 4 / RealSense setup:

1. **Read PolyScope's active TCP & unify `waypoints.json`:** inspect PolyScope's active TCP `[X, Y, Z, Rx, Ry, Rz]` (Installation → TCP; this is the authoritative lateral offset, unlike the nominal-DH FK in §2.5). Read live `getActualTCPPose()` / `getActualQ()` at `tray_pose` and compare with `waypoints.json` (`0.2523` vs `~0.171`). Re-record `tray_pose` under the same preset as the contact datums.
2. **TCP yaw eccentricity (60-second pivot test):** jog closed fingertips onto a marked dot on the tray, rotate tool `Rz` (`-90° → 0° → +90°`) via `poseTrans`, and check whether the pinch center stays pinned (`< 0.5 mm`) or traces a circle. If it walks in an arc, re-center the TCP XY with the 4-point method **before** camera calibration.
3. **Depth health at the grasp pixel:** for ~20 test picks, log the valid-pixel fraction in the `5×5` window (and inside the mask), the chosen `depth_m`, and the median tray depth around the tool. Repeat with warm-up = 2 vs 30 frames. This directly tests §2.2/§2.2.1 and gives the true `Z_cam` (expected ~0.40 m).
4. **Log vision intermediates during test picks:** `(gu, gv)`, `depth_m`, `depth_source`, `gripper_yaw_deg`, `camera_coords_m`, live `tray_tcp`, stream resolution, and color-sensor option read-backs. Then correlate residual drift with **depth dropouts**, **wrist yaw**, or **image position**.
5. **Ground-truth error map (repeatable acceptance test):** place 9 small dots (3×3 grid covering the usable image) on the tray, detect them in one snapshot from `tray_pose`, and command the closed fingertips to hover 2 mm above each predicted point at `ψ ∈ {−90°, 0°, +90°}`. Record the fingertip-to-dot offset. A constant offset means extrinsic translation, a pattern that scales with image position means rotation, and a pattern that rotates with ψ means TCP eccentricity. Re-run after each phase.

---

## 5. Proposed Solutions & Rollout Strategy

> **Implementation Status (2026-12-05):** Step 1 (Phase 0 + Phase 1 core: `DEFAULT_WARMUP_FRAMES = 20`, 5-frame temporal depth median, D435 RGB `100 µs` exposure scaling + independent option isolation, mask-constrained depth + live 3D tray-plane ray–plane fallback, mask-interior PCA + transverse shank re-centering, deduplicated `acquire_and_estimate_grasp()`, and pick telemetry logging) is **implemented** and covered by unit tests in `test/test_grasp_mission.py`. Hardware verification (§4) and Phase 2 calibration remain open.

### Phase 0: Capture Hygiene & Instrumentation (Hours, No Calibration Needed)
1. **Warm-up & temporal median (`src/vision/realsense_stream.py`):** raise the snapshot warm-up to ≥ 15–30 frames (or keep streaming while dwelling at `tray_pose`) and return a per-pixel **median of 5–10 depth frames** (ignoring zeros). Optionally enable the D400 "High Accuracy" visual preset to reduce flying pixels at the cost of more holes, which the fallback below handles.
2. **Fix the color option setup:** clamp/convert `exposure` to the device range (read `get_option_range()`), apply gain/AWB independently of exposure failures, and log read-backs at `INFO`.
3. **Telemetry:** add `depth_source` and the valid-pixel fraction to `GraspEstimate`, and log them with `(gu, gv)`, `camera_coords_m`, `yaw_deg`, and live `tray_tcp` in the single shared `acquire_and_estimate_grasp()` (deduplicate `mission_runner.py`).

### Phase 1: Vision Depth & Pixel Hardening (Safe Before Re-Calibration)
1. **Mask-constrained depth with layered fallbacks (`src/vision/grasp_estimator.py`):**
   - Pass `detection.mask` into `_query_depth()` and intersect the window with the (1 px eroded) mask when ≥ 3 valid pixels remain. Widen the window along the shank axis before giving up.
   - **Fallback A, depth-only tray plane (preferred, new):** fit a plane (RANSAC/least squares) in the **camera frame** to valid depth pixels in a dilated ring *around* the tool mask (outside it), then intersect the grasp-pixel ray with that plane offset by the nominal tool half-thickness. This uses only the depth sensor, so it does **not** depend on `t_tcp_cam[2]` or which PolyScope TCP is active, and the padded tray usually has much denser stereo than polished steel.
   - **Fallback B, kinematic ray–plane:** intersect the ray with `Z = surface_calib_z + tool_half_height` in base. Use it only when the tray-ring depth is also unavailable, and only after Phase 2 (until then the camera height can be off by 25–57 mm, see §3.1).
   - **Remove** the `self.scan_height_m` depth fallback entirely; it is never a valid optical depth.
   - Reject masked stereo results that deviate by `> ±0.04 m` from the fitted tray plane.
2. **Pixel-level precision (`src/vision/detector.py`, `src/vision/grasp_estimator.py`, `src/vision/realsense_stream.py`):**
   - Build masks from `masks.xy` polygons (or `retina_masks=True`) instead of resizing `masks.data` (fixes the letterbox shift and the `INTER_NEAREST` steps).
   - Run PCA on **mask interior pixels**, re-center `grasp_pt` onto the local mask midpoint along `minor_axis` within a narrow slice (`|s| <= 4 px`), and use `round()` instead of `int()`.
   - Store RealSense distortion `coeffs` in `CameraIntrinsics` and apply `cv2.undistortPoints` when they are non-zero.

### Phase 2: Real Calibration (Pick One Path; Validate With §4.5)
Do §4.1/§4.2 first (TCP = physical pinch point, verified by the pivot test). Then calibrate the camera **relative to the pinch point/flange** (§2.1.1).

- **Option A: fixed-pose pixel→tray homography (fastest, new).** The pipeline always scans from the same `tray_pose` **joints**, so a direct map from undistorted pixels to base XY on the tray plane captures intrinsics, extrinsics, and the camera-to-pinch offset end-to-end. Touch 9–16 dots spread across the image with the closed fingertips at `ψ = 0`, record base XY, and fit `cv2.findHomography` (with RANSAC). Expect ≤ 1 mm residual. Correct parallax for the tool's height above the tray (`h·tan(ray angle)`, ~1–2 mm for 7 mm tools) or fit the homography at `surface + nominal_half_height`. Limits: only valid for that scan pose and tray height, and it must be redone whenever `tray_pose` or the tray moves.
- **Option B: full 6-DOF hand-eye (`T_flange_cam`) (general).**
  - Support `hand_eye_transform_flange_to_cam` + `active_tcp_in_flange` in `camera_extrinsics.json` and `GraspEstimator` (computing `T_tcp_cam = inv(T_flange_tcp) @ T_flange_cam`, backward-compatible with `hand_eye_transform_tcp_to_cam`). Swapping to the nail fingertips (`hardware/rg2_finger_w_nail.scad`) then only requires updating `T_flange_tcp`.
  - **`--mode charuco` (recommended, `< 0.5–1.0 mm`):** flat ChArUco board on the tray, 12–20 varied poses (heights, `±15–25°` tilts, `Rz ∈ [−90°, +90°]`), `cv2.solvePnP` + `cv2.calibrateHandEye(..., CALIB_HAND_EYE_PARK)` using **flange** poses (zero TCP, or `getActualTCPPose()` with the TCP removed), then nonlinear refinement. Report RMS reprojection error.
  - **`--mode dot` (board-free fallback):** touch the closed fingertips once to a tiny fixed dot (`p_base_dot`), capture 8–12 varied views, **auto-detect** the dot centroid sub-pixel (no eyeballing), and optimize 6-DOF `(R, t)` by minimizing point-to-ray distance.
- **Either option:** retire the current `calibrate_offset.py` math and the `diag(1,-1,-1)` / `t_tcp_cam[2] = 0.0` fallback in `GraspEstimator._load_extrinsics()`. Draw the viewer crosshair at `(intrinsics.cx, intrinsics.cy)`. Clean the stale JSON fields (§2.7).

### Phase 3: Ray–Plane Primary Mode for Planar Tray Picking (After Phase 2)
- Once the camera-to-pinch transform and the PolyScope TCP are calibrated to `~1 mm`, make **ray–plane intersection the primary depth mode** (`Z = surface_calib_z + nominal_tool_half_height`, or the depth-fitted tray plane from Phase 1 Fallback A). This removes stereo jitter and specular dropouts on stainless steel; masked stereo stays as a gross-height sanity check (e.g. tool stacked on another tool).

---

## 6. Contributor Ranking (Reviewer's Estimate)

| # | Contributor | Typical XY magnitude | Varies per pick? | Confidence | Fixed by |
|---|---|---|---|---|---|
| 1 | Depth dropout → `scan_height_m` fallback (made more likely by the 2-frame warm-up) | 15–110 mm (gross) | Yes | High (code-certain; frequency unmeasured) | Phase 0.1, Phase 1.1 |
| 2 | Flying/partial depth in the `5×5` window | 1–10 mm | Yes | Medium | Phase 0.1, Phase 1.1 |
| 3 | CAD-derived hand-eye vs real mount (rotation ~1–2°) | ~5–15 mm, mostly constant + position-dependent | Partly | Medium (dot test weak) | Phase 2 |
| 4 | TCP lateral eccentricity vs pinch point | 0–2·r (r unknown; few mm) | Yes (with yaw) | Medium (needs pivot test) | §4.2 + re-teach TCP |
| 5 | Grasp-point centering (contour PCA, quantization) | ~1–3 mm | Yes (with shape/pose) | High | Phase 1.2 |
| 6 | Letterbox mask shift | ~5 mm | Only at non-640×480 | High (conditional) | Phase 1.2 |
| 7 | Lens distortion, `int()` truncation | < 1.5 mm | Position-dependent | High | Phase 1.2 |

Items 1–2 best explain "*sometimes* shifted". Item 3 would show up as a repeatable offset that §4.5 will expose immediately. Because of item 4, the yaw of each pick should be logged next to its error.
