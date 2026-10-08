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


import os
import sys
import re
import shutil
import copy
import numpy as np
import glob
import math
import yaml
import xlsxwriter
import logging

from ....common import utils
from ....common import bases
from ...settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from .. common_ import compile_base
from .. import compile
from .. import infer

logger = logging.getLogger(__name__)

# TIDL maximum supported ONNX IR version
MAX_SUPPORTED_IR_VERSION = 9

# Matches both the standalone-onnxrt subgraph artifact naming
# ("subgraph_<N>_tidl_net...") and the TVM-delegated naming ("subgraph<N>_net...",
# no underscore before the digit, no "_tidl") -- mirrors modelinspector/
# data_extractor.py's SUBGRAPH_NUM_RE so subgraph-id extraction is consistent
# across both the trace-comparison path (here) and the JSON-generation path.
_SUBGRAPH_NUM_RE = re.compile(r'subgraph_?(\d+)_(?:tidl_)?net')

# --- Trace file patterns ---------------------------------------------------
# TIDL writes "_float.bin" traces plus a same-named ".y" (native int8/uint8) to /tmp.
# Only "_float.bin" is read for comparison; ".y" is moved along so it isn't left behind.
_TIDL_TMP_PATTERNS = ('tidl_*.bin', 'tidl_*.y')
# TVM (tvmrt): TIDL-delegated traces, and TVM-native traces + stats/trace files.
_TVM_CWD_TIDL_PATTERNS = ('tidl_subgraph_*.bin', 'tidl_subgraph_*.y', 'tvm_trace_c7xgraph_tidl_*.bin')
_TVM_CWD_TVM_PATTERNS = ('tvm_trace_c7xgraph__*_out0.bin', 'tvm_trace_c7xgraph_perf_stats.bin', 'tvm_trace_c7xgraph_stats.bin',
                         'tvm_arm.trace', 'tvm_c7x_hostemu.trace')


def _tvm_trace_roots():
    # /tmp is where TVM_RT_TRACE_BASE_PATH points; CWD is the fallback for older wheels
    return ['/tmp', os.getcwd()]


def _write_outputs_to_bin(root, basename, output_dict):
    os.makedirs(root, exist_ok=True)
    for output_name, output_tensor in output_dict.items():
        out = np.array(output_tensor, dtype=np.float32)
        out.tofile(os.path.join(root, basename + output_name.replace("/", "_") + '.bin'))


def _remove_glob(root, patterns):
    """Delete every file directly under root matching any of the given glob patterns."""
    for pattern in patterns:
        for f in glob.glob(os.path.join(root, pattern)):
            os.remove(f)


def _move_glob(src_root, patterns, dest_root):
    """Move every file directly under src_root matching any of the given glob
    patterns into dest_root (created on demand). Returns the number moved."""
    matches = []
    for pattern in patterns:
        matches.extend(glob.glob(os.path.join(src_root, pattern)))
    if matches:
        os.makedirs(dest_root, exist_ok=True)
        for f in matches:
            shutil.move(f, os.path.join(dest_root, os.path.basename(f)))
    return len(matches)


def _inspect_debug_level(kwargs):
    """debug_level that drives inspect (it defaults to 4 for the inspect command)."""
    return kwargs.get('session.runtime_options.debug_level', 0) or 0


def _per_layer_trace(kwargs):
    """Per-layer traces (and their comparison) need the float traces: debug_level 4 or 5."""
    return 4 <= _inspect_debug_level(kwargs) <= 5


def _pre_frame_trace_setup(is_tvm):
    """Clear stale trace files before running one inference frame."""
    if is_tvm:
        for root in _tvm_trace_roots():
            _remove_glob(root, _TVM_CWD_TIDL_PATTERNS + _TVM_CWD_TVM_PATTERNS)
    else:
        _remove_glob('/tmp', _TIDL_TMP_PATTERNS)


def _post_frame_trace_move(is_tvm, tidl_dest_root, tvm_dest_root=None):
    """Move the trace files a just-completed inference frame produced into
    their per-frame destination folder(s).

    tidl_dest_root: destination for TIDL(-delegated) per-layer traces
        (onnxrt: moved from /tmp; TVM: moved from CWD).
    tvm_dest_root: destination for genuine TVM-native per-layer traces +
        stats, moved from CWD -- ignored (and may be left None) when not TVM.
    """
    if is_tvm:
        for root in _tvm_trace_roots():
            _move_glob(root, _TVM_CWD_TIDL_PATTERNS, tidl_dest_root)
            if tvm_dest_root is not None:
                _move_glob(root, _TVM_CWD_TVM_PATTERNS, tvm_dest_root)
            else:
                _remove_glob(root, _TVM_CWD_TVM_PATTERNS)
    else:
        _move_glob('/tmp', _TIDL_TMP_PATTERNS, tidl_dest_root)


def _clear_tree(path):
    """Remove an entire destination directory tree (e.g. a stale traces_ root left
    by a prior inspect invocation on this run_dir) so the upcoming run repopulates
    it from scratch -- whole-tree removal (vs. clearing file-by-file inside each
    frame subfolder) also drops now-orphaned frame folders if the frame count
    differs from the prior invocation's. Must run *before* the fresh per-frame
    moves, never after -- clearing after would just delete what was just written.
    Guards against islink so this can never rmtree through the self-referential
    'tidl' symlink (which points back at run_dir itself) and nuke real content.
    """
    if os.path.lexists(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)


def _ensure_relative_symlink(target_dir, link_parent_dir, link_name):
    """Create link_parent_dir/link_name as a relative symlink to target_dir.

    Used to let a TVM run's 'tidl'/'tvm' comparison-key subfolders present an
    'outputs_' folder for InferAnalyzeFinal, without duplicating the actual
    output .bin files (which are only ever written once, directly under the
    base run_dir) -- mirrors the self-referential 'tidl' symlink the baseline
    TIDL path already uses for the same reason, just scoped to one subfolder
    instead of the whole run_dir.
    """
    os.makedirs(link_parent_dir, exist_ok=True)
    link_path = os.path.join(link_parent_dir, link_name)
    if os.path.lexists(link_path):
        os.remove(link_path)
    os.symlink(os.path.relpath(target_dir, link_parent_dir), link_path)


def _modify_work_path_and_run_dir(kargs_copy, suffix_folder=''):
    tensor_bits = kargs_copy.get('session.runtime_options.tensor_bits', '') or 'x'
    tensor_bits_str = f'{str(tensor_bits)}' if tensor_bits else ''
    tensor_bits_slash = f'{str(tensor_bits)}' + os.sep if tensor_bits else ''
    work_path = kargs_copy['common.work_path']
    work_path = work_path.replace('{tensor_bits}/', tensor_bits_slash)
    work_path = work_path.replace('{tensor_bits}', tensor_bits_str)
    run_dir = os.path.join(kargs_copy['session.run_dir'], suffix_folder)
    return work_path, run_dir


class CompileAnalyzeNoTIDL(compile.CompileModel):
    ARGS_DICT=SETTINGS_DEFAULT['commands.inspect']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.inspect']

    def __init__(self, **kwargs):
        kargs_copy = copy.deepcopy(kwargs)
        self._per_layer = _per_layer_trace(kargs_copy)
        kargs_copy['session.runtime_options.debug_level'] = 0   # reference pass: nothing to dump
        work_path, run_dir = _modify_work_path_and_run_dir(kargs_copy, 'notidl')
        kargs_copy['common.work_path'] = work_path
        kargs_copy['session.run_dir'] = run_dir
        kargs_copy['common.postprocess_enable'] = False        
        kargs_copy['common.clear_run_dir'] = False     
        kargs_copy['tidl_offload'] = False
        super().__init__(**kargs_copy)

    def _prepare_model(self):
        import onnx
        super()._prepare_model()
        if not self.model_path.endswith('.onnx'):
            # Not implemented for other model formats
            raise NotImplementedError(f"WARNING: This model format is currently not supported in {self.__class__.__name__} pipeline. ONNX model format is supported.")
        if self._per_layer:
            # Load the original ONNX model and add intermediate outputs
            model_path = self.model_path
            onnx_model = onnx.load(model_path)

            # Store original IR version for later comparison
            # original_ir_version = onnx_model.ir_version

            # using native onnx
            # intermediate_layer_value_info = onnx.helper.ValueInfoProto()
            # intermediate_layer_value_info.name = ''
            # for i in range(len(onnx_model.graph.node)):
            #     for j in range(len(onnx_model.graph.node[i].output)):
            #         intermediate_layer_value_info.name = onnx_model.graph.node[i].output[j]
            #         onnx_model.graph.output.append(intermediate_layer_value_info)
            #     #
            # #

            # using onnx graph surgeon
            import onnx_graphsurgeon as gs
            graph = gs.import_onnx(onnx_model)
            for node in list(graph.nodes):
                if node.op == 'DequantizeLinear' and isinstance(node.inputs[0], gs.Constant):
                    # weights need not be output
                    # there is an issue in QDQ models if this is done.
                    continue
                for out in node.outputs:
                    if out not in graph.outputs:
                        graph.outputs.append(out)
            
            onnx_model = gs.export_onnx(graph)
            # Check and downgrade IR version if needed (using stored original version)
            # if original_ir_version > MAX_SUPPORTED_IR_VERSION:
            #     print(f'WARNING: IR version of model: {original_ir_version} - not supported in TIDL - updating ONNX IR version to {MAX_SUPPORTED_IR_VERSION}')
            #     onnx_model.ir_version = MAX_SUPPORTED_IR_VERSION
            # else:
            #     onnx_model.ir_version = original_ir_version
            onnx.save(onnx_model, model_path)

    def _prepare(self):     
        # if os.path.exists(self.run_dir):
        #     base_dir = os.path.dirname(self.run_dir)
        #     print(f'INFO: clearing run_dir folder before analyze: {base_dir}')
        #     shutil.rmtree(base_dir, ignore_errors=True)
        # #    
        super()._prepare()   
        
    def _run(self):    
        super()._run()


class InferAnalyzeNoTIDL(infer.InferModel):
    ARGS_DICT=SETTINGS_DEFAULT['commands.inspect']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.inspect']

    def __init__(self, **kwargs):
        kargs_copy = copy.deepcopy(kwargs)
        self._per_layer = _per_layer_trace(kargs_copy)
        kargs_copy['session.runtime_options.debug_level'] = 0   # reference pass: nothing to dump
        work_path, run_dir = _modify_work_path_and_run_dir(kargs_copy, 'notidl')
        kargs_copy['common.work_path'] = work_path
        kargs_copy['session.run_dir'] = run_dir
        kargs_copy['common.postprocess_enable'] = False
        kargs_copy['tidl_offload'] = False
        super().__init__(**kargs_copy)

    def _run(self):
        super()._run()

        # Clean old output files from destination folders after inference (when run_data is available)
        if self._per_layer and self.run_data:
            import glob
            for frame_idx in range(len(self.run_data)):
                traces_root = os.path.join(self.run_dir, 'outputs_', str(frame_idx))
                if os.path.exists(traces_root):
                    for f in glob.glob(os.path.join(traces_root, '*.bin')):
                        os.remove(f)

        traces_root = os.path.join(self.run_dir, 'outputs_')
        os.makedirs(traces_root, exist_ok=True)
        for frame_idx in range(len(self.run_data)):
            frame_name = str(frame_idx)
            _write_outputs_to_bin(os.path.join(traces_root, frame_name), '', self.run_data[frame_idx]['output'])
        #
        print('INFO: onnxruntime outputs generated')


class CompileAnalyzeTIDL32(compile.CompileModel):
    ARGS_DICT = SETTINGS_DEFAULT['commands.inspect']
    COPY_ARGS = COPY_SETTINGS_DEFAULT['commands.inspect']

    def __init__(self, **kwargs):
        kargs_copy = copy.deepcopy(kwargs)
        self._per_layer = _per_layer_trace(kargs_copy)
        work_path, run_dir = _modify_work_path_and_run_dir(kargs_copy, 'tidl32')
        kargs_copy['common.work_path'] = work_path
        kargs_copy['session.run_dir'] = run_dir
        kargs_copy['session.runtime_options.tensor_bits'] = 32
        kargs_copy['common.postprocess_enable'] = False
        kargs_copy['common.clear_run_dir'] = False
        if kargs_copy.get('session.name', '') == 'tvmrt':
            # TVM bakes debug_level into tidl.compile_model(delegate_options=...)
            # at compile time, unlike onnxrt where it's purely an infer-time
            # provider_option -- without this, TVM never emits trace files later.
            kargs_copy['session.runtime_options.debug_level'] = _inspect_debug_level(kargs_copy)
        else:
            kargs_copy['session.runtime_options.debug_level'] = 0
        super().__init__(**kargs_copy)

    def _run(self):
        super()._run()


class InferAnalyzeTIDL32(infer.InferModel):
    ARGS_DICT=SETTINGS_DEFAULT['commands.inspect']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.inspect']

    def __init__(self, **kwargs):
        kargs_copy = copy.deepcopy(kwargs)
        self._per_layer = _per_layer_trace(kargs_copy)
        work_path, run_dir = _modify_work_path_and_run_dir(kargs_copy, 'tidl32')
        kargs_copy['common.work_path'] = work_path
        kargs_copy['session.run_dir'] = run_dir
        self._is_tvm = kargs_copy.get('session.name', '') == 'tvmrt'
        kargs_copy['session.runtime_options.debug_level'] = _inspect_debug_level(kargs_copy)   # tvmrt wrapper maps it to TVM_DEBUG_LEVEL
        kargs_copy['session.runtime_options.tensor_bits'] = 32
        kargs_copy['common.postprocess_enable'] = False
        super().__init__(**kargs_copy)

    def _run(self):
        # self.run_dir here is already the 'tidl32' subfolder (see _modify_work_path_and_run_dir
        # above), so TIDL(-delegated) traces for this run live directly under it. Genuine
        # TVM-native traces get their own 'tvm32' sibling folder, separate from InferAnalyzeTIDL's
        # 'tvm' -- a TVM-native op can sit downstream of a TIDL-delegated subgraph in the same
        # graph, so its output (and therefore its trace) depends on that subgraph's precision;
        # the 8-bit and 32-bit passes are not guaranteed to produce identical TVM-native traces,
        # so they must not share one folder (that would let the second pass silently overwrite
        # the first's same-named files). Clear stale state before this run's own per-frame moves
        # (in _run_frame, invoked by super()._run() below) repopulate it.
        tvm_dest_base = os.path.join(os.path.dirname(self.run_dir), 'tvm32')
        if self._per_layer:
            _clear_tree(os.path.join(self.run_dir, 'traces_'))
            if self._is_tvm:
                _clear_tree(os.path.join(tvm_dest_base, 'traces_'))

        super()._run()

        traces_root = os.path.join(self.run_dir, 'outputs_')
        os.makedirs(traces_root, exist_ok=True)
        for frame_idx in range(len(self.run_data)):
            frame_name = str(frame_idx)
            _write_outputs_to_bin(os.path.join(traces_root, frame_name), '', self.run_data[frame_idx]['output'])
        #
        print('INFO: TIDL outputs generated')
        print('INFO: TIDL traces generated')

        if self._is_tvm:
            # tvm32's own comparison folder needs 'outputs_' (outputs are only ever
            # written once, directly under self.run_dir, above) and 'artifacts' (its
            # compile artifacts are really tidl32's -- same compile step) symlinks.
            _ensure_relative_symlink(traces_root, tvm_dest_base, 'outputs_')
            _ensure_relative_symlink(os.path.join(self.run_dir, 'artifacts'), tvm_dest_base, 'artifacts')

    def _run_frame(self, input_index, *args, **kwargs):
        if self._per_layer:
            _pre_frame_trace_setup(self._is_tvm)
        #
        run_dict = super()._run_frame(input_index, *args, **kwargs)
        if self._per_layer:
            tidl_dest_root = os.path.join(self.run_dir, 'traces_', str(input_index))
            tvm_dest_root = os.path.join(os.path.dirname(self.run_dir), 'tvm32', 'traces_', str(input_index))
            _post_frame_trace_move(self._is_tvm, tidl_dest_root, tvm_dest_root)
        #
        return run_dict


class CompileAnalyzeTIDL(compile.CompileModel):
    ARGS_DICT = SETTINGS_DEFAULT['commands.inspect']
    COPY_ARGS = COPY_SETTINGS_DEFAULT['commands.inspect']

    def __init__(self, **kwargs):
        kargs_copy = copy.deepcopy(kwargs)
        self._per_layer = _per_layer_trace(kargs_copy)
        kargs_copy['common.postprocess_enable'] = False
        if kargs_copy.get('session.name', '') == 'tvmrt':
            # See CompileAnalyzeTIDL32 for why TVM needs this at compile time too.
            kargs_copy['session.runtime_options.debug_level'] = _inspect_debug_level(kargs_copy)
        else:
            kargs_copy['session.runtime_options.debug_level'] = 0
        super().__init__(**kargs_copy)

    def _run(self):
        super()._run()


class InferAnalyzeTIDL(infer.InferModel):
    ARGS_DICT=SETTINGS_DEFAULT['commands.inspect']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.inspect']

    def __init__(self, **kwargs):
        kargs_copy = copy.deepcopy(kwargs)
        self._per_layer = _per_layer_trace(kargs_copy)
        self._is_tvm = kargs_copy.get('session.name', '') == 'tvmrt'
        kargs_copy['session.runtime_options.debug_level'] = _inspect_debug_level(kargs_copy)   # tvmrt wrapper maps it to TVM_DEBUG_LEVEL
        kargs_copy['common.postprocess_enable'] = False
        super().__init__(**kargs_copy)

    def _run(self):
        # Unlike InferAnalyzeTIDL32, self.run_dir here is the *base* run_dir (this
        # class never calls _modify_work_path_and_run_dir), so both 'tidl' and
        # 'tvm' are new subfolders of it. Clear stale trace folders from a prior
        # inspect invocation *before* this run's own per-frame moves (in
        # _run_frame, invoked by super()._run() below) repopulate them.
        if self._per_layer:
            _clear_tree(os.path.join(self.run_dir, 'tidl', 'traces_'))
            if self._is_tvm:
                _clear_tree(os.path.join(self.run_dir, 'tvm', 'traces_'))
            else:
                _clear_tree(os.path.join(self.run_dir, 'traces_'))

        super()._run()

        traces_root = os.path.join(self.run_dir, 'outputs_')
        os.makedirs(traces_root, exist_ok=True)
        for frame_idx in range(len(self.run_data)):
            frame_name = str(frame_idx)
            _write_outputs_to_bin(os.path.join(traces_root, frame_name), '', self.run_data[frame_idx]['output'])
        #
        print('INFO: TIDL outputs generated')
        print('INFO: TIDL traces generated')
        if not self._is_tvm:
            # Self-referential: this class's own run_dir already holds TIDL's real
            # outputs_/traces_, so InferAnalyzeFinal can treat 'tidl' as just another
            # comparison-key subfolder (like 'notidl'/'tidl32') via this symlink back
            # to run_dir itself.
            _ensure_relative_symlink(self.run_dir, self.run_dir, 'tidl')
            logger.debug('Created self-referential tidl symlink')
        else:
            # For TVM, 'tidl' and 'tvm' are real subfolders populated by the trace
            # move step below -- but outputs_ is only ever written once, directly
            # under self.run_dir (above), and compile artifacts (layer_info.txt,
            # read by InferAnalyzeFinal) live under self.run_dir/artifacts too, so
            # give each comparison-key folder symlinks back to both.
            artifacts_dir = os.path.join(self.run_dir, 'artifacts')
            for subfolder in ('tidl', 'tvm'):
                dest = os.path.join(self.run_dir, subfolder)
                _ensure_relative_symlink(traces_root, dest, 'outputs_')
                _ensure_relative_symlink(artifacts_dir, dest, 'artifacts')
            logger.debug('TVM inference done (no self-symlink; tidl/tvm are real subfolders)')

    def _run_frame(self, input_index, *args, **kwargs):
        if self._per_layer:
            _pre_frame_trace_setup(self._is_tvm)
        #
        run_dict = super()._run_frame(input_index, *args, **kwargs)
        if self._per_layer:
            tidl_dest_root = os.path.join(self.run_dir, 'tidl', 'traces_', str(input_index))
            tvm_dest_root = os.path.join(self.run_dir, 'tvm', 'traces_', str(input_index))
            if self._is_tvm:
                _post_frame_trace_move(True, tidl_dest_root, tvm_dest_root)
            else:
                # Baseline TIDL destination is run_dir/traces_/<frame>, not
                # run_dir/tidl/traces_/<frame> -- 'tidl' only becomes a real
                # subfolder in the TVM branch above; for onnxrt it's the symlink
                # created in _run() once all frames are done.
                _post_frame_trace_move(False, os.path.join(self.run_dir, 'traces_', str(input_index)))
        #
        return run_dict


class InferAnalyzeFinal(compile_base.CompileModelBase):
    ARGS_DICT=SETTINGS_DEFAULT['commands.inspect']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.inspect']

    def __init__(self, **kwargs):
        self._per_layer = _per_layer_trace(kwargs)
        super().__init__(**kwargs)

    def _run(self):
        # This runs as its own pipeline step/process, separate from InferAnalyzeTIDL/32
        # -- there's no self._is_tvm to inherit here, so re-derive it the same way those
        # classes' own trace-move step already created the folders: by existence.
        # 'tvm' and 'tvm32' are kept separate (not merged): a TVM-native op can sit
        # downstream of a TIDL-delegated subgraph, so its trace depends on that
        # subgraph's precision -- the 8-bit and 32-bit passes' TVM-native traces
        # aren't guaranteed identical.
        comparison_patterns = [('notidl','tidl'), ('notidl','tidl32'), ('tidl32','tidl')]
        if os.path.exists(os.path.join(self.run_dir, 'tvm')):
            comparison_patterns.append(('notidl','tvm'))
        if os.path.exists(os.path.join(self.run_dir, 'tvm32')):
            comparison_patterns.append(('notidl','tvm32'))

        comparison_run_dir = dict()
        comparison_outputs_dir = dict()
        comparison_traces_dir = dict()
        comparison_outputs_dirs = dict()
        comparison_traces_dirs = dict()
        all_pattern_keys = [item for sublist in comparison_patterns for item in sublist]
        for k in all_pattern_keys:
            comparison_run_dir[k] = os.path.join(self.run_dir, k)
            comparison_outputs_dir[k] = os.path.join(comparison_run_dir[k], 'outputs_')
            traces_name = 'outputs_' if k == 'notidl' else 'traces_'
            comparison_traces_dir[k] = os.path.join(comparison_run_dir[k], traces_name)

            comparison_outputs_dirs[k] = [os.path.join(comparison_outputs_dir[k],f) for f in os.listdir(comparison_outputs_dir[k])] if os.path.exists(comparison_outputs_dir[k]) else []
            comparison_traces_dirs[k] = [os.path.join(comparison_traces_dir[k],f) for f in os.listdir(comparison_traces_dir[k])] if os.path.exists(comparison_traces_dir[k]) else []
            comparison_outputs_dirs[k].sort()
            comparison_traces_dirs[k].sort()
        
        analyze_xlsx_path = os.path.join(self.run_dir, "analyze.xlsx")
        analyze_xlsx =  xlsxwriter.Workbook(analyze_xlsx_path, options=dict(nan_inf_to_errors=True))

        column_start_idx = 0
        frame_worksheet = analyze_xlsx.add_worksheet('diff_outputs')
        for k, v in comparison_patterns:
            column_start_idx = self._analyze_model_outputs(comparison_outputs_dirs[k], comparison_outputs_dirs[v], frame_worksheet, column_start_idx, k, v)

        if not self._per_layer:
            print('INFO: per-layer trace comparison skipped (debug_level is not 4 or 5); compared model outputs only')
        if self._per_layer:
            for k, v in comparison_patterns:
                num_traces = len(comparison_traces_dirs[v])
                is_tvm_native_pair = v.startswith('tvm')
                layer_info_files = []
                if not is_tvm_native_pair:
                    layer_info_dir = os.path.join(comparison_run_dir[v], 'artifacts', 'tempDir')
                    # Only the real network's "*_net.bin.layer_info.txt": the "*_net.bin_calib.layer_info.txt"
                    # next to it describes the calibration graph, whose layer ids differ from the
                    # traces of the network that actually runs.
                    layer_info_files = sorted(
                        [os.path.join(layer_info_dir,f) for f in os.listdir(layer_info_dir) if f.endswith('.bin.layer_info.txt')]
                    )
                tidl_onnx_trace_mapping_dict = dict()
                for frame_idx in range(num_traces):
                    tidl_onnx_trace_mapping_dict[frame_idx] = dict()
                    if is_tvm_native_pair:
                        tidl_onnx_trace_mapping_dict[frame_idx].update(
                            self._get_tvm_traces(comparison_traces_dirs[k][frame_idx], comparison_traces_dirs[v][frame_idx]))
                    for layer_info_path in layer_info_files:
                        # Matches both onnxrt's "subgraph_<N>_tidl_net..." and TVM-delegated's
                        # "subgraph<N>_net..." naming (see _SUBGRAPH_NUM_RE for details).
                        sg_match = _SUBGRAPH_NUM_RE.search(os.path.basename(layer_info_path))
                        subgraph_idx = int(sg_match.group(1)) if sg_match else 0
                        # When both sides are TIDL runs (e.g. tidl32 vs tidl) they are two different
                        # compiles whose layer ids need not agree, so the reference side is looked up
                        # by ONNX layer name through its own layer_info file.
                        ref_layer_info_path = None
                        if k != 'notidl':
                            candidate = os.path.join(comparison_run_dir[k], 'artifacts', 'tempDir', os.path.basename(layer_info_path))
                            ref_layer_info_path = candidate if os.path.exists(candidate) else None
                        tidl_onnx_trace_mapping = self._get_traces(k, v, subgraph_idx, comparison_traces_dirs[k][frame_idx], comparison_traces_dirs[v][frame_idx], layer_info_path, ref_layer_info_path)
                        tidl_onnx_trace_mapping_dict[frame_idx].update(tidl_onnx_trace_mapping)
                    #
                #
                self._analyze_model_layers(k, v, tidl_onnx_trace_mapping_dict, analyze_xlsx)

                tidl_onnx_trace_mapping_obj = dict()
                for frame_idx in range(num_traces):
                        tidl_onnx_trace_mapping = tidl_onnx_trace_mapping_dict[frame_idx]
                        tidl_onnx_trace_mapping_obj[frame_idx] = {lk:[lventry for lventry in lv if not isinstance(lventry, np.ndarray)] for lk, lv in tidl_onnx_trace_mapping.items()}

                analyze_layer_mapping_file = os.path.join(self.run_dir, f'layer_output_mapping_{k}_{v}.yaml')
                with open(analyze_layer_mapping_file, 'w') as fp:
                    yaml.safe_dump(tidl_onnx_trace_mapping_obj, fp)
                #
            #
        #

        analyze_xlsx.close()
        print(f"INFO: Data successfully written to {analyze_xlsx_path}")

    def _analyze_model_outputs(self, notidl_outputs_dirs, tidl_outputs_dirs, frame_worksheet, column_start_idx=0, refname='', tidlname=''):
        num_traces = len(tidl_outputs_dirs)
        for frame_idx in range(num_traces):
            golden_output_dir = notidl_outputs_dirs[frame_idx]
            tidl_output_dir = tidl_outputs_dirs[frame_idx]
            golden_output_files = [os.path.join(golden_output_dir, f) for f in os.listdir(golden_output_dir)]
            tidl_output_files = [os.path.join(tidl_output_dir, f) for f in os.listdir(tidl_output_dir)]
            golden_output_files.sort()
            tidl_output_files.sort()
            if len(tidl_output_files) == 0 or len(golden_output_files) == 0:
                print(f"ERROR: Number of traces in notidl and tidl outputs do not match")
                raise ValueError(f"ERROR: Number of traces in notidl and tidl outputs do not match")
            #
            num_outputs = len(tidl_output_files)
            
            for output_idx in range(num_outputs):
                tidl_output_file = tidl_output_files[output_idx]
                golden_output_file = os.path.join(golden_output_dir, os.path.basename(tidl_output_file))
                goldenBuffer = np.fromfile(golden_output_file, dtype=np.float32).flatten()
                tidlBuffer = np.fromfile(tidl_output_file, dtype=np.float32).flatten()
                diff_dict = self._get_tensor_diff(goldenBuffer, tidlBuffer)
                if diff_dict is None:
                    print(f"INFO: output {os.path.basename(golden_output_file)} skipped, not comparable (size or non-finite values; {goldenBuffer.size} vs {tidlBuffer.size})")
                    continue

                frame_worksheet.write_row(0, column_start_idx+0, ['FrameNum', f'RefLayer({refname})', f'TIDLONNXLayer({tidlname})'])
                frame_worksheet.write_row(0, column_start_idx+3, diff_dict.keys())

                frame_worksheet.write(frame_idx + 1, column_start_idx+0, str(frame_idx))
                frame_worksheet.write(frame_idx + 1, column_start_idx+1, os.path.splitext(os.path.basename(golden_output_file))[0])
                frame_worksheet.write(frame_idx + 1, column_start_idx+2, os.path.splitext(os.path.basename(tidl_output_file))[0])
                frame_worksheet.write_row(frame_idx + 1, column_start_idx+3, diff_dict.values())
                column_start_idx += (3 + len(diff_dict))
            #
        #
        return column_start_idx

    def _analyze_model_layers(self, refname, tidlname, tidl_onnx_trace_mapping_dict, analyze_xlsx):
        sanitize_val = lambda v: 0.0 if (v is None or math.isnan(v) or math.isinf(v)) else v
        # Median% is only meaningful for error metrics, not for ratio metrics like SNR
        skip_median_keys = {'SNR_dB'}
        num_frames = len(tidl_onnx_trace_mapping_dict)
        layers_diff_dict = dict()
        for frame_idx in range(num_frames):
            tidl_onnx_trace_mapping = tidl_onnx_trace_mapping_dict[frame_idx]
            layers_diff_dict[frame_idx] = layers_diff_dict.get(frame_idx, dict())
            layers_diff = self._get_layers_diff(tidl_onnx_trace_mapping)

            # Handle case where no traces were found (empty mapping)
            if not layers_diff:
                logger.debug(f"  WARNING: No matching traces found for {refname} vs {tidlname} frame {frame_idx}, skipping layer analysis")
                layers_diff_dict[frame_idx] = []
                continue

            layers_diff_dict[frame_idx] = layers_diff

            # find median
            layers_diff_keys = layers_diff[0].keys()
            layers_diff_transposed = {key: [] for key in layers_diff_keys}
            for layer_idx in range(len(layers_diff)):
                for key, v in layers_diff[layer_idx].items():
                    v = sanitize_val(v)
                    layers_diff[layer_idx][key] = v
                    layers_diff_transposed[key].append(v)
                #
            #
            layers_diff_median = {key: np.median(np.array(vs)) for key, vs in layers_diff_transposed.items()}
        #

        # add percentage values for error metrics only (not for SNR)
        for frame_idx in range(num_frames):
            layers_diff = layers_diff_dict[frame_idx]
            for layer_idx, layer_diff in enumerate(layers_diff):
                for key in layers_diff_median.keys():
                    if key in skip_median_keys:
                        continue
                    median_val = layers_diff_median[key]
                    eps = 1e-6 if median_val == 0 else 0
                    layer_diff[key + '_Median%'] = abs((layer_diff[key] + eps) * 100 / (median_val + eps))
                #
            #
        #

        for frame_idx in range(num_frames):
            frame_worksheet = analyze_xlsx.add_worksheet(f'diff_{refname}_{tidlname}_' + str(frame_idx))
            row_idx = 1
            tidl_onnx_trace_mapping = tidl_onnx_trace_mapping_dict[frame_idx]
            layers_diff = layers_diff_dict[frame_idx]

            # Skip if no traces were found for this frame
            if not layers_diff:
                logger.debug(f"  Skipping worksheet for {refname} vs {tidlname} frame {frame_idx} (no matching traces)")
                continue

            frame_worksheet.write_row(0, 0, ['Subgraph', 'SerialNum', 'ONNXLayer', 'TIDLDataID'])
            frame_worksheet.write_row(0, 4, layers_diff[0].keys())
            tidl_onnx_trace_mapping_keys = list(tidl_onnx_trace_mapping.keys())
            for layer_idx in range(len(layers_diff)):
                tidl_data_id = tidl_onnx_trace_mapping_keys[layer_idx]
                tidl_onnx_trace_mapping_entry = tidl_onnx_trace_mapping[tidl_data_id]
                subgraph_idx = tidl_onnx_trace_mapping_entry[4] if len(tidl_onnx_trace_mapping_entry) > 4 else 0
                layer_id_mapping_list = [str(subgraph_idx), str(layer_idx), tidl_onnx_trace_mapping_entry[2], tidl_onnx_trace_mapping_entry[3]]
                frame_worksheet.write_row(row_idx+layer_idx, 0, layer_id_mapping_list)
                frame_worksheet.write_row(row_idx+layer_idx, 4, layers_diff[layer_idx].values())
            #
            row_idx += len(layers_diff)
        #

    @staticmethod
    def _resolve_trace_path(folder, subgraph_idx, tidl_data_id_padded, onnx_layer_name, kind):
        """Resolve the trace file for one layer inside `folder`.

        kind: 'notidl' (ONNX reference, named by sanitized ONNX layer name, exact
        match only -- substring containment would also match a sibling's file when
        one layer's sanitized name is a prefix of another's, silently pairing the
        wrong-shaped buffer); 'tidl' (TIDL / TIDL-delegated per-layer trace, float dump).

        'tidl' has two real on-disk naming conventions, both confirmed against moved
        trace files, and both must keep working:
          onnxrt: tidl_trace_subgraph_<sg>_<id>_..._float.bin
          tvmrt : tidl_subgraph_<sg>_trace_<id>_..._float.bin
        """
        if kind == 'notidl':
            target_name = onnx_layer_name.replace("/", "_") + '.bin'
            path = os.path.join(folder, target_name)
            return path if os.path.exists(path) else None
        for pattern in (f"tidl_trace_subgraph_{subgraph_idx}_{tidl_data_id_padded}*_float.bin",
                        f"tidl_subgraph_{subgraph_idx}_trace_{tidl_data_id_padded}*_float.bin"):
            matches = glob.glob(os.path.join(folder, pattern))
            if matches:
                return matches[0]
        return None

    @staticmethod
    def _sanitize_tvm_name(name):
        """ONNX tensor name -> the form TVM uses inside its trace filenames."""
        return name.replace("/", "_").replace(".", "_")

    def _get_tvm_traces(self, onnx_trace_folder, tvm_trace_folder):
        """Pair genuine TVM-native per-layer traces with the ONNX reference outputs.

        TVM writes tvm_trace_c7xgraph_<sanitized ONNX output tensor name>_out0.bin, e.g.
        tensor '/conv1/conv1/Conv_output_0' -> tvm_trace_c7xgraph__conv1_conv1_Conv_output_0_out0.bin
        (the sanitized name starts with '_' because the tensor name starts with '/').
        These layers never appear in any layer_info.txt (that only lists TIDL layers), so the
        pairing is driven by the TVM trace files themselves rather than by layer_info.txt.
        """
        prefix, suffix = "tvm_trace_c7xgraph_", "_out0.bin"
        reference = {self._sanitize_tvm_name(os.path.splitext(f)[0]): f
                     for f in os.listdir(onnx_trace_folder) if f.endswith('.bin')}
        mapping = {}
        for idx, trace_file in enumerate(sorted(os.listdir(tvm_trace_folder))):
            if not (trace_file.startswith(prefix) and trace_file.endswith(suffix)):
                continue
            key = trace_file[len(prefix):-len(suffix)]
            # 'tvm_trace_c7xgraph_tidl_<N>_out0.bin' is a TIDL-in-TVM subgraph output, not a
            # TVM-native layer; and the aggregate stats files don't end in _out0.bin at all.
            if key not in reference:
                continue
            mapping[f"tvm_{key}"] = [
                os.path.join(onnx_trace_folder, reference[key]),
                os.path.join(tvm_trace_folder, trace_file),
                os.path.splitext(reference[key])[0],
                key,
                'tvm',
            ]
        return mapping

    @staticmethod
    def _layer_info_ids(layer_info_path):
        """ONNX layer name -> TIDL layer id, from one network's layer_info file."""
        ids = {}
        for line in open(layer_info_path):
            parts = line.split()
            if len(parts) >= 3 and parts[0] == parts[1]:
                ids[parts[-1]] = parts[0]
        return ids

    def _get_traces(self, refname, tidlname, subgraph_idx, onnx_trace_folder, tidl_trace_folder, layer_info_path, ref_layer_info_path=None):
        """
        Computes the mapping between TIDL/TVM and ONNX traces.
        layer_info_path describes the accelerated side; ref_layer_info_path (TIDL-vs-TIDL
        comparisons only) describes the reference side, whose layer ids may differ.
        """
        entries = [line.strip().split(" ") for line in open(layer_info_path)]
        ref_ids = self._layer_info_ids(ref_layer_info_path) if ref_layer_info_path else None
        tidl_onnx_trace_mapping = {}
        # TVM-native comparisons never come through here (see _get_tvm_traces); only
        # notidl/tidl/tidl32 pairs are driven by layer_info.txt.
        ref_kind = 'notidl' if refname == 'notidl' else 'tidl'
        tidl_kind = 'tidl'
        for entry in entries:
            if entry[0] != entry[1]:
                continue
            tidl_data_id = entry[0]
            tidl_data_id_padded = tidl_data_id.zfill(4)
            onnx_layer_name = entry[-1]
            if onnx_layer_name.startswith('const_'):
                continue   # TIDL constant tensors (weights/biases), not activations

            ref_id_padded = tidl_data_id_padded
            if ref_ids is not None:
                if onnx_layer_name not in ref_ids:
                    continue   # layer does not exist in the reference network
                ref_id_padded = ref_ids[onnx_layer_name].zfill(4)
            onnx_trace_path = self._resolve_trace_path(onnx_trace_folder, subgraph_idx, ref_id_padded, onnx_layer_name, ref_kind)
            tidl_trace_path = self._resolve_trace_path(tidl_trace_folder, subgraph_idx, tidl_data_id_padded, onnx_layer_name, tidl_kind)

            if onnx_trace_path and tidl_trace_path:
                # Use subgraph_idx in key to prevent collision across subgraphs
                unique_key = f"{subgraph_idx}_{tidl_data_id}"
                tidl_onnx_trace_mapping[unique_key] = [
                    onnx_trace_path,
                    tidl_trace_path,
                    onnx_layer_name,
                    tidl_data_id,
                    subgraph_idx
                ]
            #
        #
        return tidl_onnx_trace_mapping

    def _get_tensor_diff(self, goldenBuffer, tidlBuffer):
        """Error metrics between a reference and an accelerated buffer, or None when the
        two buffers are not comparable (different number of values)."""
        if goldenBuffer.shape != tidlBuffer.shape:
            return None
        #
        if not (np.isfinite(goldenBuffer).all() and np.isfinite(tidlBuffer).all()):
            return None
        eps = 1e-6
        golden64 = goldenBuffer.astype(np.float64)
        delta = golden64 - tidlBuffer.astype(np.float64)
        abs_delta = np.abs(delta)
        max_delta = np.max(abs_delta)
        mean_delta = np.mean(abs_delta)
        median_delta = np.median(abs_delta)
        mean_scale = np.mean(np.abs(golden64))
        mean_abs_rel_diff = mean_delta / mean_scale if mean_scale > eps else (mean_delta+eps) / (mean_scale+eps)
        # SNR in dB, relative to the signal: 100 only for an exact match, clipped to +-100
        signal_power = np.mean(golden64 ** 2)
        noise_power = np.mean(delta ** 2)
        if noise_power == 0:
            snr_db = 100.0
        elif signal_power == 0:
            snr_db = -100.0
        else:
            snr_db = float(np.clip(10 * np.log10(signal_power / noise_power), -100.0, 100.0))
        diff_dict = {'SNR_dB': snr_db, 'MeanAbsRelDiff': float(mean_abs_rel_diff), 'MeanAbsDiff': float(mean_delta), 'MedianAbsDiff': float(median_delta), 'MaxAbsDiff': float(max_delta)}
        return diff_dict

    def _get_layers_diff(self, tidl_onnx_trace_mapping):
        """
        Generate error summary for the entire network
        """
        traces_files = list(tidl_onnx_trace_mapping.keys())
        num_traces_files = len(traces_files)
        combined_diff = []
        skipped = []
        for idx in range(num_traces_files):
            layer_idx = traces_files[idx]
            tidl = tidl_onnx_trace_mapping[layer_idx][1]
            golden = tidl_onnx_trace_mapping[layer_idx][0]
            goldenBuffer = np.fromfile(golden, dtype=np.float32).flatten()
            tidlBuffer = np.fromfile(tidl, dtype=np.float32).flatten()
            diff_dict = self._get_tensor_diff(goldenBuffer, tidlBuffer)
            if diff_dict is None:
                # not comparable: drop the pair instead of scoring it as a perfect match
                skipped.append((tidl_onnx_trace_mapping[layer_idx][2], goldenBuffer.size, tidlBuffer.size))
                tidl_onnx_trace_mapping.pop(layer_idx)
                continue
            tidl_onnx_trace_mapping[layer_idx].extend([goldenBuffer, tidlBuffer])
            combined_diff.append(diff_dict)
        #
        if skipped:
            print(f"INFO: {len(skipped)} layer(s) skipped, reference and accelerated outputs are not comparable (sizes differ or non-finite values):")
            for name, n_ref, n_acc in skipped:
                print(f"INFO:   {name}: {n_ref} vs {n_acc} values")
        #
        return combined_diff
