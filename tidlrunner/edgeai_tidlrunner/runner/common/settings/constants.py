# Copyright (c) 2018-2025, Texas Instruments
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


from typing import Any, Callable, Dict, List, Optional, Tuple

from edgeai_tidlrunner.rtwrapper.options import presets


class TargetModuleType:
    TARGET_MODULE_COMMON = 'common'

    
# task_type
class TaskType:
    TASK_TYPE_CLASSIFICATION = 'classification'
    TASK_TYPE_DETECTION = 'detection'
    TASK_TYPE_SEGMENTATION = 'segmentation'
    TASK_TYPE_INSTANCE_SEGMENTATION = 'instance_segmentation'
    TASK_TYPE_KEYPOINT_DETECTION = 'keypoint_detection'
    TASK_TYPE_HUMAN_POSE_ESTIMATION = 'human_pose_estimation'
    TASK_TYPE_DEPTH_ESTIMATION = 'depth_estimation'
    TASK_TYPE_DETECTION_3DOD = 'detection_3d'
    TASK_TYPE_BEV_DETECTION_3DOD = 'bev_detection'
    TASK_TYPE_OBJECT_6D_POSE_ESTIMATION = 'object_6d_pose_estimation'
    TASK_TYPE_VISUAL_LOCALIZATION = 'visual_localization'
    TASK_TYPE_DISPARITY_ESTIMATION = 'disparity_estimation'
    TASK_TYPE_AUDIO_CLASSIFICATION = 'audio_classification'
    TASK_TYPE_AUDIO_SPEECHENHANCEMENT = 'audio_speechenhancement'
    TASK_TYPE_LLM = 'llm'
    TASK_TYPE_VLM = 'vlm'
    TASK_TYPE_VLA = 'vla'


TaskTypeShortNames = {
    TaskType.TASK_TYPE_CLASSIFICATION: 'cl',
    TaskType.TASK_TYPE_DETECTION: 'od',
    TaskType.TASK_TYPE_SEGMENTATION: 'ss',
    TaskType.TASK_TYPE_INSTANCE_SEGMENTATION: 'is',
    TaskType.TASK_TYPE_KEYPOINT_DETECTION: 'kd',
    TaskType.TASK_TYPE_DEPTH_ESTIMATION: 'de',
    TaskType.TASK_TYPE_DETECTION_3DOD: '3dod',
    TaskType.TASK_TYPE_OBJECT_6D_POSE_ESTIMATION: '6dpose',
    TaskType.TASK_TYPE_VISUAL_LOCALIZATION: 'visloc',
    TaskType.TASK_TYPE_DISPARITY_ESTIMATION: 'sd',
    TaskType.TASK_TYPE_AUDIO_CLASSIFICATION: 'ac',
    TaskType.TASK_TYPE_AUDIO_SPEECHENHANCEMENT: 'ase',
    TaskType.TASK_TYPE_LLM: 'llm',
    TaskType.TASK_TYPE_VLM: 'vlm',
    TaskType.TASK_TYPE_VLA: 'vla',
}


class ModelCompilationPreset:
    PRESET_SANITY = 'SANITY'
    PRESET_QUICK = 'QUICK'
    PRESET_DEFAULT = 'DEFAULT'
    PRESET_BALANCED = 'BALANCED'
    PRESET_ACCURACY = 'ACCURACY'


SESSION_TYPE_DICT_DEFAULT = {
    presets.ModelType.MODEL_TYPE_ONNX: presets.RuntimeType.RUNTIME_TYPE_ONNXRT,
    presets.ModelType.MODEL_TYPE_TFLITE: presets.RuntimeType.RUNTIME_TYPE_TFLITERT
}


ONNX_OPSET_VERSION_DEFAULT = 18 #17


# default value to be used when running with aggregate configs file
# this is not used when running with individual config file
MODEL_SHORTLIST_DEFAULT = None


# this is where the help information for several options are kept
SETTINGS_HELP: Dict[str, Dict[str, Dict[str, Any]]] = {}
SETTINGS_HELP['dataloaders'] : Dict[str, Dict[str, Any]] = {}
