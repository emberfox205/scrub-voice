// =============================================================================
// OpenSCAD Parametric Model: OnRobot RG-2 Biomimetic Fingertip with Nail
// Project: scrub-voice (Autonomous Robotic Surgical Assistance)
// Reference Blueprints: OnRobot RG-2 Standard Fingertip & Linkage Geometry
// Design Inspiration: MIT/GelSight GET Gripper (arXiv:2505.09771) - Without-Gel Profile
// =============================================================================

/* [Variant Selection: Bolted Slip-Fit (No Rails) vs Press-Fit (With Rails)] */
// Set false -> clean support-free bolted box socket (+0.2mm snug slip-fit, no rails)
// Set true  -> press-fit box socket (+0.15mm) with interlocking 2.9mm side rails
ENABLE_RAILS        = false; // Override via CLI (-D ENABLE_RAILS=true) for rail press-fit STL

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
CUFF_FRONT_WALL     = 3.3;   // Thickness of front wall in front of arm slot (mm)

// Clearance adapts automatically by variant:
// - Bolted (no rails): +0.20mm FDM snug slip-fit (7.20mm x 11.80mm, floor -6.2mm)
// - Press-fit (rails): +0.15mm snug press-fit (7.15mm x 11.75mm, floor -6.2mm)
ARM_SLOT_WIDTH      = ENABLE_RAILS ? 7.15 : 7.20;
ARM_TAB_WIDTH       = ENABLE_RAILS ? 11.75 : 11.80;
SLOT_BOTTOM_Z       = ENABLE_RAILS ? -6.20 : -6.20;
TOTAL_CUFF_DEPTH    = CUFF_BACK_WALL + ARM_SLOT_WIDTH + CUFF_FRONT_WALL; // 13.95mm or 14.00mm

/* [Interlocking Side Guide Rails (Active when ENABLE_RAILS = true)] */
// Engages 3.0(+0.1/-0)mm x 2.0mm x 24mm grooves on the RG-2 steel tab.
// Printed at 2.90mm to achieve ~2.95-3.00mm actual FDM size for snug press-fit.
RAIL_THICKNESS      = 2.90;  // Y thickness inside 3.00-3.10mm steel groove
RAIL_PROTRUSION     = 1.95;  // X inward from +/-5.875mm wall to +/-3.925mm (leaves ~0.125mm/side off 7.6mm web)
RAIL_TOP_Z          = 16.5;  // Stops clear of 24mm groove end (~Z=+18mm) with 45 deg top lead-in ramp
RAIL_CENTER_Y       = -(CUFF_FRONT_WALL + ARM_SLOT_WIDTH / 2); // Centered in slot

/* [Mounting Geometry (M4x10mm Button Head ISO 7380)] */
M4_PITCH            = 12.0;  // Center-to-center pitch between M4 holes (mm)
M4_HOLE_DIA         = 4.5;   // Clearance through-hole diameter for M4 screw (mm)
M4_HEAD_DIA         = 8.2;   // Counterbore diameter for M4 button head (mm)
M4_HEAD_DEPTH       = 1.8;   // Counterbore depth (leaves 1.7mm solid shoulder under head)
M4_RELIEF_DEPTH     = 1.8;   // Blind screw-tip relief pocket depth inside front wall

/* [Vertical Layout Relative to Lower M4 Hole (Z = 0)] */
CUFF_TOP_Z          = 17.8;  // Top of cuff (5.8mm above upper M4 hole; clears clevis & truss arm >2.6mm)
SHOULDER_CHAMFER    = 1.2;   // Matched to BACK_CHAMFER_C (1.2mm) for symmetric miter & solid top rim walls
BACK_CHAMFER_C      = 1.2;   // 45° chamfer on dorsal-lateral corners (mm) - smooth glancing deflection
DISTAL_TIP_Z        = -12.0; // Distal tip apex of fingernail (mm)
DORSAL_SLOPE_START_Z = -6.8; // Starts safely below slot floor to guarantee solid floor backing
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
function get_sagittal_profile_points() = [
    [0.0, CUFF_TOP_Z],
    [-TOTAL_CUFF_DEPTH, CUFF_TOP_Z],
    [-TOTAL_CUFF_DEPTH, DORSAL_SLOPE_START_Z],
    [-TOE_FLAT_DEPTH, DISTAL_TIP_Z],
    [NAIL_LIP_Y, DISTAL_TIP_Z],
    [NAIL_LIP_Y, Z_LIP_BASE],
    [TAPE_SPACE_DEPTH, Z_TAPE_SHELF],
    [0.0, Z_TAPE_SHELF],
    [0.0, CUFF_TOP_Z]
];

// 2. 2D Lateral Profile in XZ Plane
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
        rotate([90, 0, 90])
            linear_extrude(height = max(FINGER_WIDTH, 30.0) * 2, center = true)
                polygon(points = get_sagittal_profile_points());

        rotate([90, 0, 0])
            linear_extrude(height = (TOTAL_CUFF_DEPTH + NAIL_LIP_Y) * 3, center = true)
                polygon(points = get_lateral_profile_points());
    }
}

module side_guide_rail(side) {
    // side = -1 (left inner wall) or +1 (right inner wall)
    wall_x    = side * (ARM_TAB_WIDTH / 2);
    tip_x     = side * (ARM_TAB_WIDTH / 2 - RAIL_PROTRUSION);
    overlap_x = side * (ARM_TAB_WIDTH / 2 + 0.5);

    translate([0, RAIL_CENTER_Y, 0])
        rotate([90, 0, 0])
            linear_extrude(height = RAIL_THICKNESS, center = true)
                polygon(points = [
                    [overlap_x, SLOT_BOTTOM_Z - 0.5],
                    [tip_x,     SLOT_BOTTOM_Z - 0.5],
                    [tip_x,     RAIL_TOP_Z - RAIL_PROTRUSION],
                    [wall_x,    RAIL_TOP_Z],
                    [overlap_x, RAIL_TOP_Z]
                ]);
}

module rg2_finger_w_nail() {
    union() {
        difference() {
            // 1. ADDITIVE: Solid finger body with GET without-gel multi-stage tip
            finger_body();

            // 2. SUBTRACTIVE: Arm Mounting Socket (Enclosed 4-Sided Box Socket)
            translate([
                -ARM_TAB_WIDTH / 2,
                -(CUFF_FRONT_WALL + ARM_SLOT_WIDTH),
                SLOT_BOTTOM_Z
            ])
                cube([
                    ARM_TAB_WIDTH,
                    ARM_SLOT_WIDTH,
                    (CUFF_TOP_Z - SLOT_BOTTOM_Z) + 5.0
                ]);

            // 3. SUBTRACTIVE: M4 Mounting Fastener Holes & Counterbores (Z = 0 and Z = 12)
            for (z_pos = [0, M4_PITCH]) {
                translate([0, -TOTAL_CUFF_DEPTH - 0.1, z_pos])
                    rotate([-90, 0, 0])
                        cylinder(r = M4_HEAD_DIA / 2, h = M4_HEAD_DEPTH + 0.1);

                translate([0, -TOTAL_CUFF_DEPTH + M4_HEAD_DEPTH - 0.05, z_pos])
                    rotate([-90, 0, 0])
                        cylinder(
                            r = M4_HOLE_DIA / 2,
                            h = (TOTAL_CUFF_DEPTH - M4_HEAD_DEPTH - CUFF_FRONT_WALL + M4_RELIEF_DEPTH) + 0.05
                        );
            }

            // 4A. SUBTRACTIVE: Vertical Back Chamfers on Upper Cuff (Z >= 0)
            for (s = [-1, 1]) {
                translate([
                    s * FINGER_WIDTH / 2,
                    -TOTAL_CUFF_DEPTH,
                    (CUFF_TOP_Z + LATERAL_TAPER_START_Z) / 2 + 0.02
                ])
                    rotate([0, 0, 45])
                        cube([
                            BACK_CHAMFER_C * sqrt(2),
                            BACK_CHAMFER_C * sqrt(2),
                            (CUFF_TOP_Z - LATERAL_TAPER_START_Z) + 4.0
                        ], center = true);
            }

            // 4B. SUBTRACTIVE: Continuous Back Chamfers Tracking the Lateral Taper (Z <= 0)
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

        // 5. ADDITIVE (Optional): Interlocking Side Guide Rails for Press-Fit Version
        if (ENABLE_RAILS) {
            side_guide_rail(-1);
            side_guide_rail(1);
        }
    }
}

// Render assembly
rg2_finger_w_nail();
