"""Explicit per-item disclosure switches for the G1-G17 information protocol.

Every item is a boolean in [model_information]. An omitted key keeps the
behaviour that existed before this protocol was added; writing true/false is
always explicit. No switch reads object pose, evaluator metrics or success.
"""

from dataclasses import dataclass
import hashlib

import numpy as np

from .robots.transforms import pose_transform, transform_pose


# G1/G2 follow observation.include_depth when omitted, so existing depth runs
# keep their behaviour. All other switches are opt-in disclosure blocks: an
# omitted key adds nothing, regardless of what the old workflow already sent.
FOLLOW_DEPTH = ("g1_depth_map", "g2_depth_to_3d")
DEFAULTS = {
    "g3_camera_intrinsics": False,
    "g4_camera_distortion": False,
    "g5_camera_extrinsics": False,
    "g6_camera_model": False,
    "g7_camera_cad_mount": False,
    "g8_camera_clipping": False,
    "g9_calibration_provenance": False,
    "g10_robot_urdf": False,
    "g11_kinematic_chain": False,
    "g12_base_pose": False,
    "g13_gripper_calibration": False,
    "g14_joint_limits": False,
    "g15_joint_velocity_fingers": False,
    "g16_gripper_timing": False,
    "g17_camera_to_tcp": False,
}
KEYS = tuple(FOLLOW_DEPTH) + tuple(DEFAULTS)
LABELS = {
    "g1_depth_map": "G1 aligned simulation depth image",
    "g2_depth_to_3d": "G2 depth pixel to visible-surface 3D point queries",
    "g3_camera_intrinsics": "G3 camera intrinsics and resolution",
    "g4_camera_distortion": "G4 camera distortion coefficients",
    "g5_camera_extrinsics": "G5 camera extrinsics / mounting pose",
    "g6_camera_model": "G6 camera model and shell asset",
    "g7_camera_cad_mount": "G7 camera CAD mounting frame",
    "g8_camera_clipping": "G8 camera near/far clipping planes",
    "g9_calibration_provenance": "G9 camera calibration artefacts and provenance",
    "g10_robot_urdf": "G10 robot URDF description",
    "g11_kinematic_chain": "G11 robot kinematic chain",
    "g12_base_pose": "G12 robot base world pose",
    "g13_gripper_calibration": "G13 gripper opening calibration",
    "g14_joint_limits": "G14 joint position / effort / velocity limits",
    "g15_joint_velocity_fingers": "G15 measured joint velocities and finger positions",
    "g16_gripper_timing": "G16 gripper command timing",
    "g17_camera_to_tcp": "G17 wrist-camera mount to TCP fixed transform",
}


@dataclass(frozen=True)
class ModelInformation:
    g1_depth_map: bool
    g2_depth_to_3d: bool
    g3_camera_intrinsics: bool
    g4_camera_distortion: bool
    g5_camera_extrinsics: bool
    g6_camera_model: bool
    g7_camera_cad_mount: bool
    g8_camera_clipping: bool
    g9_calibration_provenance: bool
    g10_robot_urdf: bool
    g11_kinematic_chain: bool
    g12_base_pose: bool
    g13_gripper_calibration: bool
    g14_joint_limits: bool
    g15_joint_velocity_fingers: bool
    g16_gripper_timing: bool
    g17_camera_to_tcp: bool
    # G1/G2 keys written explicitly in the config; the rest follow include_depth.
    explicit_depth_switches: frozenset[str] = frozenset()

    @classmethod
    def from_raw(cls, raw: dict, include_depth: bool) -> "ModelInformation":
        unknown = set(raw) - set(KEYS)
        if unknown:
            raise ValueError(f"Unknown model_information switches: {sorted(unknown)}")
        for key, value in raw.items():
            if type(value) is not bool:
                raise ValueError(f"model_information.{key} must be true or false")
        values = {key: include_depth if key in FOLLOW_DEPTH else default
                  for key, default in DEFAULTS.items()}
        values.update({key: raw[key] for key in KEYS if key in raw})
        # G1/G2 can never disclose more than the rendered depth channel: a
        # command-line --no-depth override therefore also disables them.
        values.update({key: (include_depth and raw.get(key, include_depth)) for key in FOLLOW_DEPTH})
        values["explicit_depth_switches"] = frozenset(key for key in FOLLOW_DEPTH if key in raw)
        return cls(**values)

    def with_depth(self, include_depth: bool) -> "ModelInformation":
        """Re-resolve G1/G2 after a caller changes include_depth via dataclasses.replace."""
        from dataclasses import replace
        updates = {key: (include_depth and raw_value)
                   for key, raw_value in (
                       (key, getattr(self, key) if key in self.explicit_depth_switches else True)
                       for key in FOLLOW_DEPTH)}
        return replace(self, **updates)

    def enabled(self) -> dict[str, bool]:
        return {key: getattr(self, key) for key in KEYS}

    def disclosed(self) -> list[str]:
        return [LABELS[key] for key, value in self.enabled().items() if value]


def _selected_cameras(config):
    from .cameras.profile import load_camera_rig
    profile = config.raw.get("simulation", {}).get("camera_profile")
    if not profile:
        return None, ()
    rig = load_camera_rig(config.source.parent / profile)
    return rig, rig.select(config.cameras)


def information_notes(config) -> dict:
    """Static G3-G17 facts, emitted only for switches that are explicitly on."""
    info = config.information
    notes = {}
    if not any(value for key, value in info.enabled().items() if key not in FOLLOW_DEPTH):
        return notes
    rig, cameras = _selected_cameras(config)
    profile = config.robot
    if info.g3_camera_intrinsics and cameras:
        notes["G3_camera_intrinsics"] = {
            c.name: {"fx_fy_cx_cy_px_at_native_resolution": list(c.intrinsics),
                     "resolution_wh": list(c.resolution)} for c in cameras}
    if info.g4_camera_distortion and cameras:
        notes["G4_camera_distortion"] = {
            c.name: {"opencv_radial_tangential_k1_k2_p1_p2_k3_k4_k5_k6": list(c.distortion)}
            for c in cameras}
    if info.g5_camera_extrinsics and cameras:
        notes["G5_camera_extrinsics"] = {
            c.name: {"pose_xyz_wxyz": list(c.optical_pose_wxyz), "parent": c.parent,
                     "frame": "world" if c.parent == "world" else f"arm {c.parent} link6",
                     "axes": "USD: +X right, +Y up, -Z forward"} for c in cameras}
    if info.g6_camera_model and cameras:
        notes["G6_camera_model"] = {
            c.name: {"model": c.model, "shell_asset": str(c.asset),
                     "housing_physics": "visual_only"} for c in cameras}
    if info.g7_camera_cad_mount and cameras:
        notes["G7_camera_cad_mount"] = {
            c.name: {"asset_pose_xyz_wxyz": list(c.asset_pose_wxyz),
                     "asset_pose_source": c.asset_pose_source,
                     "existing_prim_path": c.existing_prim_path} for c in cameras}
    if info.g8_camera_clipping and cameras:
        notes["G8_camera_clipping"] = {c.name: {"near_far_m": list(c.clipping_m)} for c in cameras}
    if info.g9_calibration_provenance and rig is not None:
        notes["G9_calibration_provenance"] = {
            "calibration_status": rig.calibration_status, "rig_notes": rig.notes,
            "source_file": str(rig.source), "hardware_calibrated": False,
            "per_camera": {c.name: {"intrinsics_source": c.intrinsics_source,
                                    "pose_source": c.pose_source} for c in cameras}}
    if info.g10_robot_urdf:
        asset = profile.asset_path
        notes["G10_robot_urdf"] = {
            "path": str(asset), "robot_name": profile.asset_robot_name,
            "base_link": profile.base_link, "ee_link": profile.ee_link,
            "sha256": (hashlib.sha256(asset.read_bytes()).hexdigest() if asset.is_file() else None),
            "availability": ("file_present_in_workspace" if asset.is_file() else
                             "asset submodule not initialised; path and digest are unverified"),
            "scope": "URDF description metadata; not a hardware calibration"}
    if info.g11_kinematic_chain:
        notes["G11_kinematic_chain"] = {
            "base_link": profile.base_link, "ee_link": profile.ee_link,
            "ordered_revolute_joints": list(profile.joint_names),
            "tcp_pose_in_ee_xyz_wxyz": (list(profile.tcp_pose_wxyz)
                                        if profile.tcp_pose_wxyz is not None else None),
            "tcp_source": profile.tcp_source}
    if info.g12_base_pose:
        notes["G12_base_pose"] = {
            mount.name: {"base_pose_world_xyz_wxyz": (list(mount.base_pose_wxyz)
                                                       if mount.base_pose_wxyz is not None else None),
                         "prim_path": mount.prim_path,
                         "home_positions_rad": list(mount.home_positions_rad)}
            for mount in profile.mounts}
    if info.g13_gripper_calibration:
        notes["G13_gripper_calibration"] = {
            "finger_joints": list(profile.gripper.joint_names),
            "total_width_limits_m": (list(profile.gripper.width_limits_m)
                                     if profile.gripper.width_limits_m is not None else None),
            "joint_scale": (list(profile.gripper.joint_scale)
                            if profile.gripper.joint_scale is not None else None),
            "joint_offset_m": (list(profile.gripper.joint_offset_m)
                               if profile.gripper.joint_offset_m is not None else None),
            "calibration_source": profile.gripper.calibration_source}
    if info.g14_joint_limits:
        notes["G14_joint_limits"] = {
            bound.joint: {"lower_rad_or_m": bound.lower, "upper_rad_or_m": bound.upper,
                          "effort_nm": bound.effort, "velocity": bound.velocity}
            for bound in profile.operating_limits}
        notes["G14_joint_limits"]["source"] = profile.limits_source or "unspecified"
    if info.g15_joint_velocity_fingers:
        notes["G15_joint_velocity_fingers"] = {
            "fields": ["joint_velocities_rad_s", "finger_positions_m", "finger_velocities_m_s"],
            "source": "measured per-arm state in every observation; SI units, radians and metres",
            "caveat": "instantaneous measurements, not a force or grasp-validity signal"}
    if info.g16_gripper_timing:
        from .config import ExecutionSettings
        notes["G16_gripper_timing"] = ExecutionSettings.from_config(config).gripper_timing
    if info.g17_camera_to_tcp and cameras:
        if profile.tcp_pose_wxyz is None:
            notes["G17_camera_to_tcp"] = "unavailable: no configured TCP"
        else:
            from_tcp = pose_transform(profile.tcp_pose_wxyz)
            notes["G17_camera_to_tcp"] = {}
            for camera in cameras:
                if camera.parent == "world":
                    notes["G17_camera_to_tcp"][camera.name] = None
                    continue
                mount = pose_transform(camera.optical_pose_wxyz)
                transform = np.linalg.inv(from_tcp) @ mount
                notes["G17_camera_to_tcp"][camera.name] = {
                    "camera_pose_in_tcp_xyz_wxyz": list(transform_pose(transform)),
                    "meaning": "fixed optical-frame pose in the TCP frame; parent is "
                               f"arm {camera.parent} link6",
                    "source": camera.pose_source}
    return notes
