# Vision Recognition & Grasp Estimation Guide (Intel RealSense + UR10e)

This guide documents the vision subsystem located in `src/vision/` for real-time tool recognition, oriented grasp pose estimation, and coordinate projection for the **Universal Robots UR10e** and **OnRobot RG-2 Gripper**.

---

## Quick CLI Reference

| Task | Command |
| :--- | :--- |
| **Test on Sample Image** | `python tools/diag/vision/grasp_lab.py --source data/vision/desk.jpg` |
| **Live RealSense Stream** | `python tools/diag/vision/grasp_lab.py --source realsense` |
| **Latency Benchmark (50 runs)** | `python tools/diag/vision/grasp_lab.py --source data/vision/desk.jpg --benchmark --runs 50` |
| **Run Automated Integration Tests** | `python tools/diag/vision/grasp_lab.py --test` |

---

## 1. System Architecture

```mermaid
flowchart LR
    A["Camera Stream\n(RealSense / Still Image)"] --> B["Tool Detector\n(YOLOv8 Instance Segmentation)"]
    B --> C["Polygon Segmentation Mask & Bounding Box"]
    C --> D["Grasp Estimator\n(PCA Orientation θ + Affordance Shank Offset)"]
    D --> E["Camera Extrinsics Projection\n(camera_extrinsics.json)"]
    E --> F["UR10e Target Poses (Approach & Pick)\n+ RG-2 Opening Width"]
```

The vision pipeline is architected around a lean, single-engine **YOLO instance segmentation (`yolov8-seg`)** pipeline. It extracts pixel-accurate binary masks for oriented grasp calculation, supporting base COCO weights for lab proxies (e.g. `kitchen scissors`, `cutlery`) and custom fine-tuned Roboflow checkpoints for surgical instruments (`scalpel`, `scissors`, `hemostat`, `forceps`).

---

## 2. Input Sources Supported

1. **Still Image Photos (`--source data/vision/desk.jpg` or any image path)**:
   Pass any photo taken of your instruments or proxies on a desk or tray. The system immediately segments the objects, calculates yaw angle $\theta$, and displays the UR10e target pick coordinates.
2. **Intel RealSense D400 RGB-D Camera (`--source realsense`)**:
   Streams live color and depth over USB 3.0 via `pyrealsense2`.
3. **Automatic Fallback (`--source auto`)**:
   Attempts to initialize the physical Intel RealSense camera; if not connected, cleanly falls back to the sample dataset image `data/vision/desk.jpg`.

---

## 3. Quick Start: Running in the Lab

### Option A: Test with Sample Image (Recommended for Laptop / WSL2)

Run tests directly on the included sample image:

```bash
python3 tools/diag/vision/grasp_lab.py --source data/vision/desk.jpg
```

*(Displays the detected bounding boxes, masks, grasp crosshairs, and UR10e coordinates immediately)*.

### Option B: Live Stream with Intel RealSense

Connect the Intel RealSense to USB 3.0 and run:

```bash
python3 tools/diag/vision/grasp_lab.py --source realsense
```

### Option C: High-Speed Latency Benchmark

Profiles capture, detection, and grasping latencies:

```bash
python3 tools/diag/vision/grasp_lab.py --source data/vision/desk.jpg --benchmark --runs 50
```

---

## 4. Interactive Controls & GUI Display

When the live window opens (`cv2.imshow`), you will see:

* **Green / Colored Bounding Box**: Target classification and confidence score.
* **Translucent Mask**: Tool segmentation overlay (35% alpha blend).
* **Cyan / Yellow Line**: Tool's major longitudinal axis (measured via PCA).
* **Red Crosshair**: The exact **shank grasp target point** (offset away from sharp blades and tips).
* **Top-Left HUD**:
  * Active camera backend and loaded model checkpoint.
  * Real-time FPS and latency.
  * Calculated **UR10e Target Cartesian Pose** $[X, Y, Z, Rx, Ry, Rz]$.
  * Recommended **RG-2 Gripper Opening Width** (mm).

### Keyboard Shortcuts in GUI:

* `q` or `ESC`: Quit the live view.
* `s`: Save a high-resolution annotated snapshot image to disk (`vision_snapshot_<timestamp>.jpg`).

---

## 5. Detector Architecture & Model Storage

In accordance with repository guidelines (`AGENTS.md` Rule 3), all model weights are stored in:
`src/vision/models/`

The detector automatically resolves checkpoints relative to `src/vision/models/`, keeping the repository root clean of `.pt` binary weights.

### Dependencies

```bash
pip install ultralytics
```

### Active Checkpoint & Switching via `--model`

By default, the system loads the specialized fine-tuned surgical checkpoint:
`src/vision/models/surgical_tools_seg.pt`

You can seamlessly switch models using the `--model` flag across `mission_runner.py` and `test_vision_grasp.py`:

1. **Default Production Model (Specialized Surgical Instruments)**:

   ```bash
   # Automatically uses surgical_tools_seg.pt by default (or explicitly passed)
   python3 src/actuators/mission_runner.py --target scalpel --sim
   python3 tools/diag/vision/grasp_lab.py --source tray.jpg --model surgical_tools_seg.pt
   ```

   *Recognizes actual surgical instruments: `scalpel`, `scissors`, `forceps` (clamps & hemostats), `tweezers` (spring pickups).*

2. **Lab Proxy Demonstration Model (Generic COCO)**:

   ```bash
   python3 src/actuators/mission_runner.py --target scissors --model yolov8n-seg.pt --sim
   python3 tools/diag/vision/grasp_lab.py --source data/vision/desk.jpg --model yolov8n-seg.pt
   ```

   *Recognizes common everyday proxy objects (kitchen scissors, cutlery, knives).*

---

## 6. How Grasp Poses are Calculated

### 1. Affordance Shank Target (Avoiding Blades/Tips)

Rather than blindly grasping the center-of-mass (which may pinch blade shears or sharp tips), `GraspEstimator` measures the tool's major axis and samples the grip at the solid shank/neck:

* **Scissors, Hemostats, Clamps**: $35\%$ from working tip $\rightarrow$ targets the box-lock pivot screw and solid shank, leaving the finger rings $100\%$ open for handover.
* **Forceps, Pickups, Tweezers**: $50\%$ (mid-body) $\rightarrow$ targets the textured spring-grip pads.
* **Scalpels, Knives**: $30\%$ from blade tip $\rightarrow$ targets the forward neck behind the blade mount.
* **Pens, Slender Cylinders**: $45\%$ from tip $\rightarrow$ targets the central barrel.

### 2. Masked Depth Lookup & Live 3D Tray-Plane Fallback

To prevent specular reflections on stainless-steel instruments from causing depth dropouts or flying-pixel XY shifts, `GraspEstimator._resolve_depth()` uses a layered depth strategy:

1. **Mask-constrained stereo (Primary):** Intersects the `5×5` patch around `(round(gu), round(gv))` with the 1-px eroded interior tool mask (falling back to the raw mask if fewer than 3 valid pixels remain), excluding background tray pixels and boundary artifacts.
2. **Live 3D tray-plane ray–plane intersection (Fallback):** Fits a 3D plane ($n \cdot P + b = 0$) in camera coordinates via 2-pass SVD to valid matte tray pixels in a dilated ring (`3–20 px`) outside the tool mask, then intersects the grasp pixel's ray with that plane minus the nominal tool half-height. Used automatically whenever shiny steel drops out (`0` / `NaN`) or masked stereo deviates by `> 40 mm` from the surrounding tray plane. Because the plane is fitted live in camera coordinates, it adapts automatically to tray height or tilt changes.
3. **Mask-interior PCA & transverse shank re-centering:** PCA runs on filled mask interior pixels rather than sparse contour vertices, and `grasp_pt` is re-centered transversely onto the local shank midpoint within `±4 px` along the longitudinal axis.

Each `GraspEstimate` reports `depth_source` (`"stereo"`, `"tray_plane_fallback"`, `"none"`, or `"fallback_scan_height"`) and `depth_valid_ratio`, which `acquire_and_estimate_grasp()` logs alongside `pixel_grasp`, `camera_coords_m`, and live `tray_tcp`.

### 3. Robot Coordinate Transformation (6-DOF Hand-Eye Kinematics)

The estimator loads `src/actuators/camera_extrinsics.json` with the full 6-DOF Hand-Eye transformation matrix ($^{tcp}T_{cam}$):

* **Eye-in-Hand Rigid Kinematics**:
  The camera is rigidly mounted to the robot tool flange/TCP. For any 3D point $\mathbf{p}_{cam} = [X_{cam}, Y_{cam}, Z_{cam}]^T$ measured by the camera:

  $$
  \mathbf{p}_{tcp} = R_{tcp}^{cam} \cdot \mathbf{p}_{cam} + \mathbf{t}_{tcp}^{cam}
  $$

  $$
  \mathbf{p}_{base} = R_{base}^{tcp} \cdot \mathbf{p}_{tcp} + \mathbf{t}_{base}^{tcp}
  $$

  Where $\mathbf{t}_{tcp}^{cam} = [39.38, 23.22, 0.0]\text{ mm}$ and $R_{tcp}^{cam}$ is the rigid rotation between tool center point and camera optical frame.
* **Rotation & Height Invariance**:
  Because coordinate projection operates in full 3D forward kinematics, target coordinate projection is completely invariant to arbitrary wrist rotations (e.g. Joint 5 flipped by $180^\circ$) and scan heights.
* **Guarded Plunge to Table Contact Height**:
  The approach pose approaches at the tray scan standoff height, while the pick pose descends to table contact:

  $$
  Z_{pick} = 0.02561\text{ m}
  $$
* Aligns wrist 3 / Joint 6 with the measured in-plane yaw angle $\theta$ normal to table floor $[0, 0, -1]$.

---

## 7. Automated Testing

Run the automated integration test suite:

```bash
python3 tools/diag/vision/grasp_lab.py --test
```

Verifies image frame acquisition, contour segmentation, PCA major-axis calculation, UR10e target pose bounds, and RG-2 gripper millimeter clamping widths.

---

## 8. Exposure, Gain & USB Bandwidth Architecture

### 1. Deterministic Manual Exposure, Warmup & Multi-Frame Depth Median
To eliminate auto-exposure hunting on RGB and cold-start stereo IR depth dropouts on reflective stainless steel instruments, `RealSenseStream.capture_snapshot()` uses:
* **Framerate**: `15 FPS` (doubles the maximum allowable shutter window while halving USB bandwidth)
* **RGB Exposure**: `DEFAULT_EXPOSURE_US = 66000` (66 ms). On D435 color sensors where `rs.option.exposure` uses `100 µs` (`0.1 ms`) steps (`1–10000`), `_configure_color_sensor()` automatically converts `66000 µs → 660`, clamps to the hardware range, applies `gain` (`32`) and `auto_white_balance` independently, and logs hardware read-backs at `INFO`.
* **Warmup**: `DEFAULT_WARMUP_FRAMES = 20` (~1.33 s @ 15 FPS) so stereo IR auto-exposure and the projector stabilize after a cold pipeline start.
* **Temporal Depth Median**: `DEFAULT_DEPTH_MEDIAN_FRAMES = 5` (~0.33 s @ 15 FPS) computes a per-pixel median across stationary depth frames, ignoring zero/NaN dropouts before stopping the pipeline.

You can customize these via CLI flags if needed:
```bash
python3 tools/diag/vision/grasp_lab.py --source realsense --fps 15 --exposure 66000 --gain 32
```

### 2. USB 2.0 vs USB 3.0 Bandwidth Optimization
* **USB 3.0+**: Stream operates with raw, uncompressed `bgr8` + `z16` depth.
* **USB 2.0 / USB 2.1 (WSL2 / Raspberry Pi 4)**: The driver automatically leverages hardware `mjpeg` compression to deliver high-resolution color frames without bus saturation.

