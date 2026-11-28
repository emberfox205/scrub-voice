// =============================================================================
// OpenSCAD Parametric Model: OnRobot RG-2 Biomimetic Fingertip with Nail
// Project: scrub-voice (Autonomous Robotic Surgical Assistance)
// Reference Blueprints: OnRobot RG-2 Standard Fingertip & Linkage Geometry
// Design Inspiration: MIT/GelSight GET Gripper (arXiv:2505.09771) - Without-Gel Profile
// =============================================================================

/* [Finger Width & Lateral Geometry (mm)] */
FINGER_WIDTH        = 20.0;  // Grip pad lateral width (mm) - standard RG-2 full-width pad
NAIL_WIDTH          = 8.9;   // Distal fingernail width (mm) - GET standard taper

/* [GET Without-Gel Biomimetic Tip Profile (mm)] */
TAPE_SPACE_DEPTH    = 2.0;   // Recessed horizontal shelf depth providing space for tape/pad stack (mm)
INCLINE_DY          = 0.75;  // Horizontal depth of the lead-in incline slope (mm)
INCLINE_DZ          = 0.433; // Vertical height of the lead-in incline slope (~30 deg angle) (mm)
LIP_HEIGHT          = 0.50;  // Vertical lip / overhang pry edge height (mm) - GET nominal spec

/* [Cuff & Arm Slot Dimensions (mm)] */
CUFF_BACK_WALL      = 3.5;   // Thickness of solid back wall behind slot (mm)
ARM_SLOT_WIDTH      = 3.4;   // Slot thickness for 3.0mm metal arm (+0.4mm FDM slip-fit clearance)
ARM_TAB_WIDTH       = 12.0;  // Slot lateral width for 11.6mm metal tab (+0.4mm FDM slip-fit clearance)
CUFF_FRONT_WALL     = 3.3;   // Thickness of front wall in front of arm slot (mm)
TOTAL_CUFF_DEPTH    = CUFF_BACK_WALL + ARM_SLOT_WIDTH + CUFF_FRONT_WALL; // 10.2 mm

/* [Mounting Geometry (M4 Button Head ISO 7380)] */
M4_PITCH            = 12.0;  // Center-to-center pitch between M4 holes (mm)
M4_HOLE_DIA         = 4.5;   // Clearance through-hole diameter for M4 screw (mm)
M4_HEAD_DIA         = 8.2;   // Counterbore diameter for M4 button head (mm)
M4_HEAD_DEPTH       = 1.8;   // Counterbore depth (leaves 1.7mm solid shoulder under head)
M4_RELIEF_DEPTH     = 1.8;   // Blind screw-tip relief pocket depth inside front wall (mm)

/* [Vertical Layout Relative to Lower M4 Hole (Z = 0)] */
SLOT_BOTTOM_Z       = -6.0;  // Metal tab bottom insertion depth (mm)
CUFF_TOP_Z          = 12.0;  // Center of upper M4 hole (top of finger rounds to Z = 17.8)
TOP_ARC_R           = 5.8;   // Top semi-cylinder radius (5.8mm matches RG-2 tab & guarantees 4.9mm truss clearance)
SHOULDER_CHAMFER    = 2.5;   // Straight 45° planar chamfer on outer shoulders (mm) - clean miter with back bevel
BACK_CHAMFER_C      = 1.2;   // 45° chamfer on dorsal-lateral corners (mm) - smooth glancing deflection
DISTAL_TIP_Z        = -12.0; // Distal tip apex of fingernail (mm)
DORSAL_SLOPE_START_Z = -6.5; // Starts safely below slot floor (Z = -6.0) to guarantee 3.5mm solid back wall
LATERAL_TAPER_START_Z = 0.0; // Option B: Smooth lateral taper from 20.0mm to 8.9mm begins at lower M4 hole (Z = 0)
TOE_FLAT_DEPTH      = 1.5;   // Flat depth of the toe bottom bevel (mm)

/* [Rendering Quality] */
$fn = 64; // High-resolution mesh generation

// =============================================================================
// COORDINATE SYSTEM:
// Origin (0,0,0) is at:
//   X = 0 : Finger lateral centerline
//   Y = 0 : Front flat pad bed (where tape adhesive is stuck)
//   Z = 0 : Center of the LOWER M4 mounting hole
//
// Axes:
//   +X : Lateral width
//   +Y : Normal outward into grasp aperture (+2.75mm is nail lip contact face)
//   -Y : Thickness into finger body / mounting arm (-10.0mm is back face)
//   +Z : Upward towards gripper pivot / linkage arm
//   -Z : Downward towards distal fingernail tip apex (-12.0mm)
// =============================================================================

// Computed nail lip Y position (outermost contact face)
NAIL_LIP_Y   = TAPE_SPACE_DEPTH + INCLINE_DY; // 2.75 mm

// Computed Z levels for the multi-stage tip profile
Z_LIP_BASE   = DISTAL_TIP_Z + LIP_HEIGHT;    // -11.50 mm (top of vertical 0.5mm lip)
Z_TAPE_SHELF = Z_LIP_BASE + INCLINE_DZ;       // -11.067 mm (tape bed recess shelf)

// Lateral taper geometry
TAPER_DX     = (FINGER_WIDTH - NAIL_WIDTH) / 2;               // 5.55 mm
TAPER_DZ     = LATERAL_TAPER_START_Z - DISTAL_TIP_Z;          // 12.0 mm
TAPER_ANGLE  = atan2(TAPER_DX, TAPER_DZ);                     // 24.821 deg
TAPER_LENGTH = sqrt(TAPER_DX * TAPER_DX + TAPER_DZ * TAPER_DZ); // 13.22 mm

// 1. 2D Sagittal Profile in YZ Plane (GET Without-Gel multi-stage tip)
// Features: Tape shelf -> 30° Incline -> 0.50mm Vertical Lip -> Flat Toe Bevel
function get_sagittal_profile_points() = [
    // Top front corner (extends safely into top arc)
    [0.0, CUFF_TOP_Z + TOP_ARC_R + 1.0],
    // Top back corner
    [-TOTAL_CUFF_DEPTH, CUFF_TOP_Z + TOP_ARC_R + 1.0],
    // Back of mounting cuff: remains 100% flat (full 3.5mm wall behind entire slot!)
    [-TOTAL_CUFF_DEPTH, DORSAL_SLOPE_START_Z],
    // Clean straight dorsal incline down to bottom toe bevel
    [-TOE_FLAT_DEPTH, DISTAL_TIP_Z],
    // Bottom flat toe extending forward to the rigid fingernail lip
    [NAIL_LIP_Y, DISTAL_TIP_Z],
    // 1. Leading vertical rigid contact edge (0.50mm vertical lip overhang)
    [NAIL_LIP_Y, Z_LIP_BASE],
    // 2. Incline slope transitioning from lip base to tape shelf (~30 deg)
    [TAPE_SPACE_DEPTH, Z_TAPE_SHELF],
    // 3. Horizontal shelf providing space for the tapes / compliant pads
    [0.0, Z_TAPE_SHELF],
    // 4. Planar front tape bed extending all the way up
    [0.0, CUFF_TOP_Z + TOP_ARC_R + 1.0]
];

// 2. 2D Lateral Profile in XZ Plane
// Features: Option B taper (24.8°) below Z=0, full 20mm pad, and straight 45° chamfered top shoulders
function get_lateral_profile_points() = [
    [-NAIL_WIDTH / 2, DISTAL_TIP_Z - 1.0],
    [-NAIL_WIDTH / 2, DISTAL_TIP_Z],
    [-FINGER_WIDTH / 2, LATERAL_TAPER_START_Z],
    [-FINGER_WIDTH / 2, CUFF_TOP_Z - SHOULDER_CHAMFER],
    [-FINGER_WIDTH / 2 + SHOULDER_CHAMFER, CUFF_TOP_Z],
    [FINGER_WIDTH / 2 - SHOULDER_CHAMFER, CUFF_TOP_Z],
    [FINGER_WIDTH / 2, CUFF_TOP_Z - SHOULDER_CHAMFER],
    [FINGER_WIDTH / 2, LATERAL_TAPER_START_Z],
    [NAIL_WIDTH / 2, DISTAL_TIP_Z],
    [NAIL_WIDTH / 2, DISTAL_TIP_Z - 1.0]
];

module finger_body() {
    intersection() {
        // Sagittal Extrusion: Extruded along X
        rotate([90, 0, 90])
            linear_extrude(height = max(FINGER_WIDTH, 30.0) * 2, center = true)
                polygon(points = get_sagittal_profile_points());

        // Lateral Envelope: Extruded along Y
        union() {
            // Main column with clean lateral taper and 45° straight chamfer shoulders
            rotate([90, 0, 0])
                linear_extrude(height = (TOTAL_CUFF_DEPTH + NAIL_LIP_Y) * 3, center = true)
                    polygon(points = get_lateral_profile_points());

            // Top semi-cylinder (R = TOP_ARC_R)
            translate([0, -TOTAL_CUFF_DEPTH - 1, CUFF_TOP_Z])
                rotate([-90, 0, 0])
                    cylinder(r = TOP_ARC_R, h = TOTAL_CUFF_DEPTH * 2 + 2);
        }
    }
}

module rg2_finger_w_nail() {
    difference() {
        // 1. ADDITIVE: Solid finger body with GET without-gel multi-stage tip
        finger_body();

        // 2. SUBTRACTIVE: Arm Mounting Socket for RG-2 Metal Tab (Enclosed Box Socket)
        // Encloses the steel arm in a clean precision pocket (12.0mm x 3.4mm, +0.4mm slip-fit clearance).
        // Leaves solid 4.0mm walls on left and right to rigidly bridge front pad and back cuff.
        translate([
            -ARM_TAB_WIDTH / 2,
            -(CUFF_FRONT_WALL + ARM_SLOT_WIDTH),
            SLOT_BOTTOM_Z
        ])
            cube([
                ARM_TAB_WIDTH,
                ARM_SLOT_WIDTH,
                (CUFF_TOP_Z + TOP_ARC_R - SLOT_BOTTOM_Z) + 5.0
            ]);

        // 3. SUBTRACTIVE: M4 Mounting Fastener Holes & Counterbores
        for (z_pos = [0, M4_PITCH]) {
            // A. Button Head Counterbore (on dorsal back face)
            translate([0, -TOTAL_CUFF_DEPTH - 0.1, z_pos])
                rotate([-90, 0, 0])
                    cylinder(r = M4_HEAD_DIA / 2, h = M4_HEAD_DEPTH + 0.1);

            // B. M4 Through-Hole & Front Relief Pocket
            translate([0, -TOTAL_CUFF_DEPTH + M4_HEAD_DEPTH - 0.05, z_pos])
                rotate([-90, 0, 0])
                    cylinder(
                        r = M4_HOLE_DIA / 2,
                        h = (TOTAL_CUFF_DEPTH - M4_HEAD_DEPTH - CUFF_FRONT_WALL + M4_RELIEF_DEPTH) + 0.05
                    );
        }

        // 4A. SUBTRACTIVE: Vertical Back Chamfers on Upper Cuff (Z >= 0)
        // Creates clean planar triangular miters with the 45° straight shoulder chamfers
        for (s = [-1, 1]) {
            translate([
                s * FINGER_WIDTH / 2,
                -TOTAL_CUFF_DEPTH,
                (CUFF_TOP_Z + TOP_ARC_R + LATERAL_TAPER_START_Z) / 2
            ])
                rotate([0, 0, 45])
                    cube([
                        BACK_CHAMFER_C * sqrt(2),
                        BACK_CHAMFER_C * sqrt(2),
                        (CUFF_TOP_Z + TOP_ARC_R - LATERAL_TAPER_START_Z) + 4.0
                    ], center = true);
        }

        // 4B. SUBTRACTIVE: Continuous Back Chamfers Tracking the Lateral Taper (Z <= 0)
        // Eliminates the sharp 90° edge down the distal wedge and provides continuous glancing deflection
        for (s = [-1, 1]) {
            translate([s * FINGER_WIDTH / 2, -TOTAL_CUFF_DEPTH, LATERAL_TAPER_START_Z])
                rotate([0, s * TAPER_ANGLE, 0])
                    translate([0, 0, -TAPER_LENGTH / 2])
                        rotate([0, 0, 45])
                            cube([
                                BACK_CHAMFER_C * sqrt(2),
                                BACK_CHAMFER_C * sqrt(2),
                                TAPER_LENGTH + 2.0
                            ], center = true);
        }
    }
}

// Render assembly
rg2_finger_w_nail();
