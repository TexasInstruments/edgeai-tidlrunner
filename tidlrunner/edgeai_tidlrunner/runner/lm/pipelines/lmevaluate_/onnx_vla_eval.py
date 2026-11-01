# Copyright (c) 2018-2026, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""
vla-eval model server backed by UnifiedInference (SmolVLA ONNX pipeline).

Mirrors edgeai-lm-benchmark ti_vla_benchmark/servers/smolvla_onnx.py, but the
ONNX pipeline itself lives in UnifiedInference.generate_actions().
"""

from typing import Any, Dict

import numpy as np

from vla_eval.model_servers.base import SessionContext
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.specs import (
    GRIPPER_CLOSE_POS,
    IMAGE_RGB,
    LANGUAGE,
    POSITION_DELTA,
    ROTATION_AA,
    STATE_EEF_POS_AA_GRIP,
    DimSpec,
)
from vla_eval.types import Action, Observation

# vla-eval camera names, in the order they map onto the checkpoint's image_keys
_CAMERA_ORDER = ("agentview", "wrist")


def _patch_robosuite_mujoco3_compat() -> None:
    """Make robosuite 1.4.x work with MuJoCo 3.x (applied at import time).

    1. jnt_type[i] is numpy.int32, which does not compare equal to MuJoCo 3.x
       enums, so get_joint_qpos_addr / get_joint_qvel_addr hit the assertion.
       Fix: cast joint_type to int before comparing.
    2. data.qM was removed: mj_fullM(model, dst, data.qM) became
       mj_fullM(model, data, dst). Fix: patch Controller.update().

    Same patch as edgeai-lm-benchmark ti_vla_benchmark/servers/smolvla_onnx.py.
    """
    import logging
    try:
        import mujoco
        if int(mujoco.__version__.split(".")[0]) < 3:
            return

        from robosuite.utils import binding_utils
        from robosuite.controllers import base_controller

        def _get_joint_qpos_addr(self, name):
            joint_id = self.joint_name2id(name)
            joint_type = int(self.jnt_type[joint_id])
            joint_addr = self.jnt_qposadr[joint_id]
            if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
                ndim = 7
            elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
                ndim = 4
            else:
                ndim = 1
            return joint_addr if ndim == 1 else (joint_addr, joint_addr + ndim)

        def _get_joint_qvel_addr(self, name):
            joint_id = self.joint_name2id(name)
            joint_type = int(self.jnt_type[joint_id])
            joint_addr = self.jnt_dofadr[joint_id]
            if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
                ndim = 6
            elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
                ndim = 3
            else:
                ndim = 1
            return joint_addr if ndim == 1 else (joint_addr, joint_addr + ndim)

        binding_utils.MjModel.get_joint_qpos_addr = _get_joint_qpos_addr
        binding_utils.MjModel.get_joint_qvel_addr = _get_joint_qvel_addr

        def _patched_update(self, force=False):
            if self.new_update or force:
                self.sim.forward()

                self.ee_pos = np.array(self.sim.data.site_xpos[self.sim.model.site_name2id(self.eef_name)])
                self.ee_ori_mat = np.array(
                    self.sim.data.site_xmat[self.sim.model.site_name2id(self.eef_name)].reshape([3, 3])
                )
                self.ee_pos_vel = np.array(self.sim.data.get_site_xvelp(self.eef_name))
                self.ee_ori_vel = np.array(self.sim.data.get_site_xvelr(self.eef_name))

                self.joint_pos = np.array(self.sim.data.qpos[self.qpos_index])
                self.joint_vel = np.array(self.sim.data.qvel[self.qvel_index])

                self.J_pos = np.array(self.sim.data.get_site_jacp(self.eef_name).reshape((3, -1))[:, self.qvel_index])
                self.J_ori = np.array(self.sim.data.get_site_jacr(self.eef_name).reshape((3, -1))[:, self.qvel_index])
                self.J_full = np.array(np.vstack([self.J_pos, self.J_ori]))

                mass_matrix = np.ndarray(shape=(self.sim.model.nv, self.sim.model.nv), dtype=np.float64, order="C")
                mujoco.mj_fullM(self.sim.model._model, self.sim.data._data, mass_matrix)
                mass_matrix = np.reshape(mass_matrix, (len(self.sim.data.qvel), len(self.sim.data.qvel)))
                self.mass_matrix = mass_matrix[self.qvel_index, :][:, self.qvel_index]

                self.new_update = False

        base_controller.Controller.update = _patched_update
    except Exception as e:
        logging.getLogger(__name__).warning("robosuite MuJoCo 3.x patch failed (non-fatal): %s", e)


_patch_robosuite_mujoco3_compat()


class OnnxVLAEval(PredictModelServer):
    """vla-eval model server wrapping UnifiedInference.generate_actions()."""

    def __init__(
        self,
        pipeline_config_path: str,
        model_dir: str,
        execution_horizon: int = 16,
        send_state: bool = True,
    ):
        from edgeai_tidlrunner.runner.lm.blocks.inference.unified_inference import UnifiedInference

        self.engine = UnifiedInference(pipeline_config_path)
        self.cfg = self.engine.cfg
        if self.cfg.task != "vla":
            raise ValueError(f"OnnxVLAEval needs a task=vla pipeline config, got '{self.cfg.task}'")
        if execution_horizon > self.cfg.chunk_size:
            raise ValueError(f"execution_horizon={execution_horizon} > chunk_size={self.cfg.chunk_size}")
        self.send_state = send_state
        self._num_cameras = len(self.cfg.vla_config["image_keys"])
        super().__init__(chunk_size=execution_horizon)

    def get_action_spec(self) -> Dict[str, DimSpec]:
        return {
            "position": POSITION_DELTA,
            "rotation": ROTATION_AA,
            "gripper": GRIPPER_CLOSE_POS,
        }

    def get_observation_spec(self) -> Dict[str, DimSpec]:
        spec = {"agentview": IMAGE_RGB, "language": LANGUAGE}
        if self._num_cameras >= 2:
            spec["wrist"] = IMAGE_RGB
        if self.send_state:
            spec["state"] = STATE_EEF_POS_AA_GRIP
        return spec

    async def on_episode_start(self, config: Dict[str, Any], ctx: SessionContext) -> None:
        # reseed the denoising noise so every episode starts from the same RNG state
        self.engine.rng = np.random.default_rng(42)
        await super().on_episode_start(config, ctx)

    def predict(self, obs: Observation, ctx: SessionContext) -> Action:
        # vla-eval cameras map onto the config's image_keys by order
        images = [obs["images"][c] for c in _CAMERA_ORDER[: self._num_cameras]]
        state = None
        if self.send_state:
            if "states" not in obs:
                raise KeyError("send_state=True but 'states' not in observation")
            state = np.asarray(obs["states"], dtype=np.float32)
        actions = self.engine.generate_actions(images, obs["task_description"], state)
        if self.cfg.components["vision_encoder"].get("preprocessor") == "gr00t_n17":
            # GR00T LIBERO gripper is 0=close, 1=open; vla-eval expects close-positive in [-1, 1]
            # (same mapping as Isaac-GR00T's LiberoEnv: normalize_gripper_action + invert_gripper_action)
            actions = actions.copy()
            actions[:, -1] = 1.0 - 2.0 * actions[:, -1]
        return {"actions": actions}   # [chunk_size, action_dim]
