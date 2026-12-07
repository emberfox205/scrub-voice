"""
Vision recognition and grasp pose estimation subsystem for Universal Robots UR10e.

Provides Intel RealSense RGB-D capture, object segmentation (YOLOv8-Seg / YOLO-World / Classical),
oriented grasp pose estimation, and camera-to-robot coordinate projection.
"""

from src.vision.detector import DetectionResult, ToolDetector
from src.vision.grasp_estimator import GraspEstimate, GraspEstimator
from src.vision.realsense_stream import CameraIntrinsics, RealSenseStream

__all__ = [
    "RealSenseStream",
    "CameraIntrinsics",
    "ToolDetector",
    "DetectionResult",
    "GraspEstimator",
    "GraspEstimate",
    "scan_object",
    "depth_to_pointcloud",
    "save_pointcloud_ply",
]

def __getattr__(name: str):
    if name in ("scan_object", "depth_to_pointcloud", "save_pointcloud_ply"):
        from src.vision import scan_3d
        return getattr(scan_3d, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

