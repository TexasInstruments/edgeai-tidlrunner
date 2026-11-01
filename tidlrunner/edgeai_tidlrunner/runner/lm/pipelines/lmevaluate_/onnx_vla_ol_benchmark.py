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
Open-loop LIBERO benchmark for vla-eval: replays recorded demonstrations instead of simulating.

The observation at each step comes from a LeRobot-format LIBERO dataset (images, 8-D state) and
the action returned by the model is compared with the recorded action instead of being executed.
The model server is unchanged; it sees the same observation format as with LIBEROBenchmark.
Metrics are MSE / MAE over the 7-D end-effector action [pos(3), axis-angle(3), gripper(1)].

Dataset images are already upright, so (unlike LIBEROBenchmark) they are not flipped.
"""

import io
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from vla_eval.benchmarks.base import StepBenchmark, StepResult
from vla_eval.specs import (
    GRIPPER_CLOSE_POS,
    IMAGE_RGB,
    LANGUAGE,
    POSITION_DELTA,
    ROTATION_AA,
    STATE_EEF_POS_AA_GRIP,
    DimSpec,
)
from vla_eval.types import Action, EpisodeResult, Observation, Task

# action dims grouped for reporting: [pos(3), axis-angle(3), gripper(1)]
_ACTION_GROUPS = {"position": slice(0, 3), "rotation": slice(3, 6), "gripper": slice(6, 7)}


class OnnxVLAOpenLoopBenchmark(StepBenchmark):
    """Replay of LIBERO demonstrations; reports action error instead of task success.

    Args:
        dataset_path: root of a LeRobot v3 LIBERO dataset (contains meta/ and data/).
        suite: LIBERO suite whose 10 task names select the dataset episodes (e.g. "libero_spatial").
        send_state: include the recorded 8-D proprioceptive state in the observation.
        send_wrist_image: include the wrist camera (dataset key observation.images.image2).
    """

    def __init__(
        self,
        dataset_path: str,
        suite: str = "libero_spatial",
        send_state: bool = True,
        send_wrist_image: bool = True,
    ) -> None:
        super().__init__()
        import pandas as pd
        import pyarrow.parquet as pq

        self.root = Path(dataset_path)
        self.suite = suite
        self.send_state = send_state
        self.send_wrist_image = send_wrist_image

        # meta/episodes' data/file_index does not match the data files in this dataset, so the
        # episode -> parquet file map is read from the data files themselves
        self._files: Dict[int, Path] = {}
        for path in sorted((self.root / "data").glob("*/*.parquet")):
            for ep in pq.read_table(path, columns=["episode_index"]).column(0).unique().to_pylist():
                self._files[ep] = path

        eps = pd.concat([pd.read_parquet(p, columns=["episode_index", "tasks", "length"])
                         for p in sorted((self.root / "meta" / "episodes").glob("*/*.parquet"))])
        self._max_len = int(eps["length"].max())
        # task text -> [episode_index] in episode order
        self._episodes: Dict[str, List[int]] = {}
        for ep, tasks in zip(eps["episode_index"], eps["tasks"]):
            self._episodes.setdefault(tasks[0], []).append(int(ep))

        self._frames: Dict[str, list] = {}
        self._t = 0
        self._sq = np.zeros(7)
        self._abs = np.zeros(7)

    # -- dataset ----------------------------------------------------------

    def get_tasks(self) -> List[Task]:
        from libero.libero import benchmark as libero_benchmark
        suite = libero_benchmark.get_benchmark_dict()[self.suite]()
        tasks = []
        for task_id in range(suite.n_tasks):
            name = suite.get_task(task_id).language
            if name not in self._episodes:
                raise KeyError(f"LIBERO task '{name}' ({self.suite}) not found in dataset {self.root}")
            tasks.append({"name": name, "suite": self.suite, "task_id": task_id})
        return tasks

    def _load_episode(self, task: Task) -> None:
        import pyarrow.parquet as pq
        episodes = self._episodes[task["name"]]
        ep = episodes[task.get("episode_idx", 0) % len(episodes)]
        path = self._files[ep]
        cols = ["observation.images.image", "observation.images.image2", "observation.state", "action", "frame_index"]
        data = pq.read_table(path, columns=cols, filters=[("episode_index", "==", ep)]).to_pydict()
        order = np.argsort(data["frame_index"])
        self._frames = {k: [v[i] for i in order] for k, v in data.items()}
        self._frames["action"] = np.asarray(self._frames["action"], dtype=np.float32)

    # -- StepBenchmark ----------------------------------------------------

    def reset(self, task: Task) -> Any:
        self._load_episode(task)
        self._t = 0
        self._sq[:] = 0
        self._abs[:] = 0
        return self._t

    def step(self, action: Action) -> StepResult:
        pred = np.asarray(action.get("actions", action.get("action")), dtype=np.float32)
        assert pred.shape == (7,), f"Action dimension mismatch: got {pred.shape}, expected (7,)"
        err = pred - self._frames["action"][self._t]
        self._sq += err ** 2
        self._abs += np.abs(err)
        self._t += 1
        return StepResult(obs=self._t, reward=0.0, done=self._t >= len(self._frames["action"]), info={})

    def make_obs(self, raw_obs: Any, task: Task) -> Observation:
        t, f = raw_obs, self._frames
        decode = lambda im: np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
        obs: Dict[str, Any] = {
            "images": {"agentview": decode(f["observation.images.image"][t])},
            "task_description": task["name"],
        }
        if self.send_wrist_image:
            obs["images"]["wrist"] = decode(f["observation.images.image2"][t])
        if self.send_state:
            obs["states"] = np.asarray(f["observation.state"][t], dtype=np.float32)
        return obs

    def get_step_result(self, step_result: StepResult) -> EpisodeResult:
        n = max(self._t, 1)
        metrics = {"mse": float(self._sq.sum() / (7 * n)), "mae": float(self._abs.sum() / (7 * n))}
        for name, sl in _ACTION_GROUPS.items():
            width = sl.stop - sl.start
            metrics[f"mse_{name}"] = float(self._sq[sl].sum() / (width * n))
            metrics[f"mae_{name}"] = float(self._abs[sl].sum() / (width * n))
        return metrics

    # -- declarations -----------------------------------------------------

    def get_metric_keys(self) -> Dict[str, str]:
        return {k: "mean" for k in ("mse", "mae", *(f"{m}_{g}" for m in ("mse", "mae") for g in _ACTION_GROUPS))}

    def get_metadata(self) -> Dict[str, Any]:
        return {"max_steps": self._max_len, "suite": self.suite}

    def get_action_spec(self) -> Dict[str, DimSpec]:
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_CLOSE_POS}

    def get_observation_spec(self) -> Dict[str, DimSpec]:
        spec: Dict[str, DimSpec] = {"agentview": IMAGE_RGB, "language": LANGUAGE}
        if self.send_wrist_image:
            spec["wrist"] = IMAGE_RGB
        if self.send_state:
            spec["state"] = STATE_EEF_POS_AA_GRIP
        return spec
