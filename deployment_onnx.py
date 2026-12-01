"""Load the repository's deployed ONNX policy in the Isaac Lab playback loop."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import yaml


def ensure_onnxruntime_available():
    """Fail early with an actionable message when ONNX Runtime is missing."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Deployment ONNX playback needs onnxruntime in the active Isaac Sim Conda environment. "
            "Install it with `python -m pip install onnxruntime` after activating that environment."
        ) from exc


def configure_deployment_actuators(env_cfg, policy_dir: str | Path):
    """Set Isaac Lab PD gains to the values shipped in the deployment config."""
    policy_dir = Path(policy_dir).expanduser().resolve()
    config_path = policy_dir / "params" / "deploy.yaml"
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    robot_cfg = env_cfg.scene.robot
    sdk_joint_names = list(getattr(robot_cfg, "joint_sdk_names", None) or [])
    if not sdk_joint_names:
        raise ValueError("The selected Isaac Lab robot config has no joint_sdk_names mapping.")
    stiffness = np.asarray(config["stiffness"], dtype=np.float32)
    damping = np.asarray(config["damping"], dtype=np.float32)
    if stiffness.size != len(sdk_joint_names) or damping.size != len(sdk_joint_names):
        raise ValueError("Deployment stiffness/damping dimensions do not match the G1 SDK joint list.")
    gains = {
        name: (float(stiffness[index]), float(damping[index]))
        for index, name in enumerate(sdk_joint_names)
    }

    covered_names = set()
    for actuator in robot_cfg.actuators.values():
        expressions = actuator.joint_names_expr
        matched = {
            name: gains[name]
            for name in sdk_joint_names
            if any(re.fullmatch(expression, name) for expression in expressions)
        }
        if not matched:
            raise ValueError(f"No G1 SDK joints match actuator expressions {expressions}.")
        actuator.stiffness = {name: values[0] for name, values in matched.items()}
        actuator.damping = {name: values[1] for name, values in matched.items()}
        covered_names.update(matched)
    if covered_names != set(sdk_joint_names):
        missing = sorted(set(sdk_joint_names) - covered_names)
        raise ValueError(f"Isaac Lab actuator configs do not cover deployment joints: {missing}.")


class DeploymentOnnxPolicy:
    """ONNX inference with checks that Isaac Lab matches the deployment config."""

    def __init__(self, env, policy_dir: str | Path):
        ensure_onnxruntime_available()
        import onnxruntime as ort

        self.env = env.unwrapped
        self.policy_dir = Path(policy_dir).expanduser().resolve()
        self.model_path = (self.policy_dir / "exported" / "policy.onnx").resolve()
        self.config_path = (self.policy_dir / "params" / "deploy.yaml").resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Deployment ONNX policy not found: {self.model_path}")
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Deployment config not found: {self.config_path}")

        with self.config_path.open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)
        self._validate_environment()

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if len(self.session.get_inputs()) != 1 or len(self.session.get_outputs()) != 1:
            raise ValueError("Expected a single-input, single-output locomotion ONNX model.")
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_shape = self.session.get_outputs()[0].shape
        print(f"[INFO] Deployment ONNX policy: {self.model_path}")
        print(f"[INFO] Deployment config: {self.config_path}")

    def _validate_environment(self):
        env = self.env
        config = self.config
        robot = env.scene["robot"]

        sdk_joint_names = getattr(env.cfg.scene.robot, "joint_sdk_names", None)
        if not sdk_joint_names:
            raise ValueError("The selected Isaac Lab robot config has no joint_sdk_names mapping.")
        from isaaclab.utils.string import resolve_matching_names

        resolved_map, _ = resolve_matching_names(robot.data.joint_names, sdk_joint_names, preserve_order=True)
        if list(resolved_map) != list(config["joint_ids_map"]):
            raise ValueError(
                "Isaac Lab and deployment joint order differ. "
                f"Isaac Lab resolves joint_ids_map={list(resolved_map)}, "
                f"deployment config has {list(config['joint_ids_map'])}."
            )

        sdk_names = list(sdk_joint_names)
        if len(config["stiffness"]) != len(sdk_names) or len(config["damping"]) != len(sdk_names):
            raise ValueError("Deployment stiffness/damping dimensions do not match the G1 SDK joint list.")
        stiffness_by_name = dict(zip(sdk_names, config["stiffness"], strict=True))
        damping_by_name = dict(zip(sdk_names, config["damping"], strict=True))
        sim_joint_names = list(robot.data.joint_names)
        expected_stiffness = np.asarray([stiffness_by_name[name] for name in sim_joint_names], dtype=np.float32)
        expected_damping = np.asarray([damping_by_name[name] for name in sim_joint_names], dtype=np.float32)
        actual_stiffness = robot.data.default_joint_stiffness[0].detach().cpu().numpy()
        actual_damping = robot.data.default_joint_damping[0].detach().cpu().numpy()
        if not np.allclose(actual_stiffness, expected_stiffness, atol=1e-5, rtol=0.0):
            raise ValueError("Isaac Lab and deployment joint stiffness values differ.")
        if not np.allclose(actual_damping, expected_damping, atol=1e-5, rtol=0.0):
            raise ValueError("Isaac Lab and deployment joint damping values differ.")

        action_names = list(env.action_manager.active_terms)
        deploy_action_names = list(config["actions"])
        if action_names != deploy_action_names:
            raise ValueError(
                f"Action term order mismatch: Isaac Lab {action_names}, deployment {deploy_action_names}."
            )
        if action_names != ["JointPositionAction"]:
            raise ValueError(f"Expected only JointPositionAction, found {action_names}.")
        action_cfg = env.cfg.actions.JointPositionAction
        deploy_action = config["actions"]["JointPositionAction"]
        if list(action_cfg.joint_names) != list(deploy_action["joint_names"]):
            raise ValueError(
                f"Action joint selection mismatch: Isaac Lab {list(action_cfg.joint_names)}, "
                f"deployment {list(deploy_action['joint_names'])}."
            )
        if not action_cfg.use_default_offset:
            raise ValueError("Isaac Lab JointPositionAction must use the default joint-position offset.")
        env_scale = np.asarray(action_cfg.scale, dtype=np.float32)
        if env_scale.ndim == 0:
            env_scale = np.full(len(robot.data.joint_names), float(env_scale), dtype=np.float32)
        deploy_scale = np.asarray(deploy_action["scale"], dtype=np.float32)
        env_offset = robot.data.default_joint_pos[0].detach().cpu().numpy().astype(np.float32)
        deploy_offset = np.asarray(deploy_action["offset"], dtype=np.float32)
        if not np.allclose(env_scale, deploy_scale, atol=1e-6, rtol=0.0):
            raise ValueError("Isaac Lab and deployment action scales differ.")
        if not np.allclose(env_offset, deploy_offset, atol=1e-5, rtol=0.0):
            raise ValueError("Isaac Lab default joint positions and deployment action offsets differ.")
        if action_cfg.clip != deploy_action.get("clip"):
            raise ValueError("Isaac Lab and deployment action clipping differ.")
        if deploy_action.get("joint_ids") is not None:
            raise ValueError("This harness expects deployment actions to target every joint in simulator order.")

        if "base_velocity" not in config.get("commands", {}):
            raise ValueError("Deployment config has no base_velocity command definition.")
        if not hasattr(env.cfg.commands, "base_velocity"):
            raise ValueError("Isaac Lab task has no base_velocity command term.")

        obs_names = list(env.observation_manager.active_terms["policy"])
        deploy_obs = config["observations"]
        # Hardware may wrap the 3-element base-velocity command in an input
        # selector (joystick/keyboard) while Isaac Lab supplies the same
        # normalized command vector through its command manager and /cmd_vel
        # bridge. These names differ, but the ONNX observation slot semantics
        # are identical; validate all parameters/scales/history below against
        # the corresponding simulator velocity_commands term.
        observation_aliases = {
            "keyboard_velocity_commands": "velocity_commands",
            "joystick_keyboard_velocity_commands": "velocity_commands",
        }
        deploy_to_sim_names = [observation_aliases.get(name, name) for name in deploy_obs]
        if obs_names != deploy_to_sim_names:
            raise ValueError(
                "Observation term order mismatch: "
                f"Isaac Lab {obs_names}, deployment {list(deploy_obs)} "
                f"(mapped to simulation terms {deploy_to_sim_names})."
            )
        manager_terms = dict(
            zip(obs_names, env.observation_manager._group_obs_term_cfgs["policy"], strict=True)
        )
        policy_cfg = env.cfg.observations.policy
        for deploy_name, sim_name in zip(deploy_obs, deploy_to_sim_names, strict=True):
            manager_term = manager_terms[sim_name]
            deploy_term = deploy_obs[deploy_name]
            env_params = dict(manager_term.params or {})
            deploy_params = dict(deploy_term.get("params") or {})
            if env_params != deploy_params:
                raise ValueError(
                    f"Observation parameter mismatch for {deploy_name}: "
                    f"Isaac Lab {env_params}, deployment {deploy_params}."
                )
            expected_history = policy_cfg.history_length or manager_term.history_length
            if int(expected_history) != int(deploy_term["history_length"]):
                raise ValueError(
                    f"Observation history mismatch for {deploy_name}: Isaac Lab {expected_history}, "
                    f"deployment {deploy_term['history_length']}."
                )
            env_scale = manager_term.scale
            if env_scale is None:
                env_scale = np.ones(len(deploy_term["scale"]), dtype=np.float32)
            elif hasattr(env_scale, "detach"):
                env_scale = env_scale.detach().cpu().numpy()
            else:
                env_scale = np.asarray(env_scale)
            if np.asarray(env_scale).ndim == 0:
                env_scale = np.full(len(deploy_term["scale"]), float(env_scale), dtype=np.float32)
            deploy_scale = np.asarray(deploy_term["scale"], dtype=np.float32)
            if not np.allclose(env_scale, deploy_scale, atol=1e-6, rtol=0.0):
                raise ValueError(f"Observation scale mismatch for {deploy_name}.")
            env_clip = manager_term.clip
            deploy_clip = deploy_term.get("clip")
            if env_clip is not None and hasattr(env_clip, "detach"):
                env_clip = env_clip.detach().cpu().numpy().tolist()
            if env_clip is not None and not isinstance(env_clip, list):
                env_clip = list(env_clip)
            if env_clip != deploy_clip:
                raise ValueError(f"Observation clipping mismatch for {deploy_name}.")

        deploy_dt = float(config["step_dt"])
        sim_dt = float(env.step_dt)
        if not np.isclose(sim_dt, deploy_dt, atol=1e-9, rtol=0.0):
            raise ValueError(f"Control period mismatch: Isaac Lab {sim_dt}s, deployment config {deploy_dt}s.")
        print(
            "[INFO] Isaac Lab joint mapping/gains, action scale/offset, observation "
            "order/params/scales/history (including command-source aliases), and "
            "control period match deploy.yaml."
        )

    def act(self, observations):
        if isinstance(observations, tuple):
            observations = observations[0]
        if hasattr(observations, "keys"):
            if "policy" not in observations:
                raise ValueError("Expected a policy observation group.")
            observations = observations["policy"]
        obs = observations.detach().to("cpu").numpy().astype(np.float32, copy=False)
        if obs.ndim != 2:
            raise ValueError(f"Expected batched observations with rank 2, received shape {obs.shape}.")
        input_shape = self.input_shape
        if len(input_shape) != 2 or (isinstance(input_shape[0], int) and input_shape[0] != obs.shape[0]):
            raise ValueError(f"Unsupported ONNX input shape {input_shape} for Isaac Lab batch {obs.shape}.")
        expected_size = input_shape[-1] if isinstance(input_shape[-1], int) else None
        if expected_size is not None and obs.shape[-1] != expected_size:
            raise ValueError(
                f"ONNX expects {expected_size} observation values per environment; Isaac Lab gave {obs.shape[-1]}."
            )
        actions = self.session.run([self.output_name], {self.input_name: obs})[0]
        if actions.ndim != 2 or actions.shape[0] != obs.shape[0] or actions.shape[-1] != len(
            self.env.scene["robot"].data.joint_names
        ):
            raise ValueError(f"ONNX output has unexpected action shape {actions.shape}.")
        if not np.isfinite(actions).all():
            raise FloatingPointError("Deployment ONNX policy produced non-finite joint actions.")
        import torch

        return torch.as_tensor(actions, dtype=torch.float32, device=self.env.device)
