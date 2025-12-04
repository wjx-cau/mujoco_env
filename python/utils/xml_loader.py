"""XML model loader with path resolution and validation."""

import mujoco
from pathlib import Path
import os


def load_mujoco_model(xml_path: str) -> mujoco.MjModel:
    """
    Load MuJoCo model from XML file.
    
    Args:
        xml_path: Path to XML model file
    
    Returns:
        model: Loaded MuJoCo model
    """
    xml_path = Path(xml_path)
    
    if not xml_path.exists():
        raise FileNotFoundError(f"Model file not found: {xml_path}")
    
    # Change to model directory for relative includes
    original_dir = os.getcwd()
    os.chdir(xml_path.parent)
    
    try:
        model = mujoco.MjModel.from_xml_path(xml_path.name)
    finally:
        os.chdir(original_dir)
    
    return model


def validate_model(model: mujoco.MjModel) -> bool:
    """
    Validate that model has expected components.
    
    Args:
        model: MuJoCo model to validate
    
    Returns:
        valid: True if model is valid
    """
    # Check for essential actuators
    expected_actuators = [
        "rail_motor", "lift_motor", "rotation_motor",
        "shoulder_motor", "elbow_motor",
        "s1_m1", "s2_m1", "s3_m1"
    ]
    
    for actuator_name in expected_actuators:
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
        if act_id < 0:
            print(f"Warning: Missing actuator '{actuator_name}'")
            return False
    
    # Check for cameras
    expected_cameras = ["left_rgb", "right_rgb", "depth_camera"]
    for cam_name in expected_cameras:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            print(f"Warning: Missing camera '{cam_name}'")
    
    return True
