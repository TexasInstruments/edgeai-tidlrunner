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
import json
import copy
import struct

from ..options import presets
from .basert_wrapper import BaseRuntimeWrapper


class TVMRuntimeWrapper(BaseRuntimeWrapper):
    def __init__(self, tidl_offload=True, **kwargs):
        super().__init__(tidl_offload=tidl_offload, **kwargs)
        self._num_run_import = 0
        self._input_list = []
        self.supported_machines = (
            presets.TargetMachineType.TARGET_MACHINE_PC_EMULATION,
            presets.TargetMachineType.TARGET_MACHINE_EVM
        )

        self.platform_mapping_dict = {
            'AM62'   : 'AM62',
            'AM62X'   : 'AM62',
            'AM62D'  : 'AM62D',  # feasibility: lowercased to 'am62d' when passed to tidl.compile_model
            'AM62A'  : 'AM62A',
            'AM62AX'  : 'AM62A',
            'J722S'  : 'AM67A',
            'AM67A'  : 'AM67A',
            'TDA4AEN' : 'AM67A',
            'J721E'  : 'AM68PA',
            'AM68PA'  : 'AM68PA',
            'TDA4VM'  : 'AM68PA',
            'J721S2' : 'AM68A',
            'AM68A' : 'AM68A',
            'TDA4VL' : 'AM68A',
            'TDA4AL' : 'AM68A',
            'J742S2' : 'AM69A', # to be corrected?
            'TDA4VP' : 'AM69A', # to be corrected?
            'TDA4AP' : 'AM69A', # to be corrected?
            'J784S4' : 'AM69A',
            'AM69A' : 'AM69A',
            'TDA4VH' : 'AM69A',
            'TDA4AH' : 'AM69A',
        }

    def start_import(self):
        if self._start_import_done:
            return self.interpreter
        #
        self.is_import = True
        self.kwargs = self._set_default_options(self.kwargs)
        self._calibration_frames = self.kwargs['runtime_options']['advanced_options:calibration_frames']
       # tvm/dlr requires input shape in prepare_for_import - so moved this ahead
        self.kwargs['input_details'] = self._get_input_details(None, self.kwargs.get('input_details', None))
        self.kwargs['output_details'] = self._get_output_details(None, self.kwargs.get('output_details', None))
        self._input_list = []
        self._start_import_done = True
        return True

    def run_import(self, input_data, output_keys=None):
        if not self._start_import_done:
            self.start_import()
        #
        self._num_run_import += 1

        #_format_input_data was not called yet, as shapes were not available - call it here:
        input_data = self._format_input_data(input_data)
        self._input_list.append(input_data)

        output = None
        if len(self._input_list) == self._calibration_frames:
            self.interpreter = self._create_interpreter_for_import(self._input_list)
        elif len(self._input_list) > self._calibration_frames:
            print(f"WARNING: not need to call run_import more than calibration_frames = {self._calibration_frames}")
        #
        return input_data, output

    _TVM_LEVEL_SENTINEL = '_TIDLRUNNER_SET_TVM_DEBUG_LEVEL'

    def _set_tvm_debug_level(self):
        """Derive TVM_DEBUG_LEVEL from the runner's debug_level: 0 -> not set, 1 -> 1,
        2 and 3 -> 2 (per-node cycles; TVM's own 3 only writes statistics), 4 and above -> 16
        (every node traced, which includes the per-layer float traces). Must run before the
        TVM module is loaded. A TVM_DEBUG_LEVEL exported
        by the user (not set by us earlier in this process) always wins."""
        if 'TVM_DEBUG_LEVEL' in os.environ and self._TVM_LEVEL_SENTINEL not in os.environ:
            return
        level = self.kwargs['runtime_options'].get('debug_level', 0) or 0
        tvm_level = 0 if level <= 0 else (1 if level == 1 else (2 if level <= 3 else 16))
        if tvm_level == 0:
            os.environ.pop('TVM_DEBUG_LEVEL', None)
            os.environ.pop(self._TVM_LEVEL_SENTINEL, None)
        else:
            os.environ['TVM_DEBUG_LEVEL'] = str(tvm_level)
            os.environ.setdefault('TVM_RT_TRACE_BASE_PATH', '/tmp/')   # the trailing '/' is required
            os.environ[self._TVM_LEVEL_SENTINEL] = '1'

    def start_inference(self):
        if self._start_inference_done:
            return self.interpreter
        #
        self.is_import = False
        self.kwargs = self._set_default_options(self.kwargs)
        self._set_tvm_debug_level()
        self._calibration_frames = self.kwargs['runtime_options']['advanced_options:calibration_frames']
        self.kwargs['input_details'] = self._get_input_details(None, self.kwargs.get('input_details', None))
        self.kwargs['output_details'] = self._get_output_details(None, self.kwargs.get('output_details', None))
        # moved the import inside the function, so that dlr needs to be installed only if someone wants to use it
        import tvm
        from tvm.contrib import graph_executor as runtime
        artifacts_folder = self.kwargs['artifacts_folder']
        if not os.path.exists(artifacts_folder):
            return False

        target_machine = self.kwargs['target_machine']

        def _artifact(name):
            # prefer the machine-specific artifact; fall back to the plain name
            # (e.g. artifacts produced by an older/compile-on-same-machine flow)
            machine_path = os.path.join(artifacts_folder, f'{name}.{target_machine}')
            return machine_path if os.path.exists(machine_path) else os.path.join(artifacts_folder, name)

        loaded_json = open(_artifact('deploy_graph.json')).read()
        loaded_lib = tvm.runtime.load_module(_artifact('deploy_lib.so'), "so")
        loaded_params = bytearray(open(_artifact('deploy_param.params'), "rb").read())
        # create a runtime executor module
        sess = runtime.create(loaded_json, loaded_lib, tvm.cpu())
        sess.load_params(loaded_params)
        self.interpreter = sess
        self._num_tidl_subgraphs = self._count_tidl_subgraphs(artifacts_folder)

        self._start_inference_done = True
        return self.interpreter

    @staticmethod
    def _count_tidl_subgraphs(artifacts_folder):
        """Number of TIDL subgraphs in the compiled partition, or None if model_info.json is absent.
        The runtime can't tell us: AM62D dispatches the whole C7x module (all TIDL subgraphs plus
        TVM-generated ops) as one RPMsg call, so get_TI_benchmark_data() only has subgraph_0 keys."""
        path = os.path.join(artifacts_folder, 'model_info.json')
        if not os.path.exists(path):
            return None
        try:
            with open(path) as fp:
                model_info = json.load(fp)
        except (OSError, ValueError):
            return None
        names = set()
        stack = [model_info]
        while stack:
            obj = stack.pop()
            if isinstance(obj, dict):
                name = obj.get('subgraph_name')
                if isinstance(name, str) and name.startswith('tidl_'):
                    names.add(name)
                stack.extend(obj.values())
            elif isinstance(obj, list):
                stack.extend(obj)
        return len(names)

    def run_inference(self, input_data, output_keys=None):
        if not self._start_inference_done:
            self.start_inference()
        #
        input_data = self._format_input_data(input_data)
        super()._pre_inference(input_data, output_keys)
        input_data, outputs = self._run(input_data, output_keys)
        super()._post_inference(input_data, output_keys)
        return input_data, outputs

    # Layout of tvm_trace_c7xgraph_perf_stats.bin (see tvm/ti_example/decode_tvm_traces.py):
    # 2 x int32 header, then 544-byte entries: uint32 node_idx, 4 pad, uint64 start/end/duration
    # (cycles), 2 x 256-byte names. The last entry is a sentinel (node_idx 0xFFFFFFFF).
    _PERF_HEADER_SIZE = 8
    _PERF_ENTRY_SIZE = 544
    _PERF_SENTINEL = 0xFFFFFFFF

    def _perf_stats_path(self):
        return os.path.join(os.environ.get('TVM_RT_TRACE_BASE_PATH', '/tmp/'), 'tvm_trace_c7xgraph_perf_stats.bin')

    def _read_node_cycles(self):
        """Per-node C7x cycles [(node_name, cycles)] of the last frame, or None when not dumped."""
        path = self._perf_stats_path()
        if not os.path.exists(path):
            return None
        with open(path, 'rb') as fp:
            data = fp.read()
        valid_count = struct.unpack_from('<i', data, 0)[0]
        nodes = []
        for i in range(valid_count):
            off = self._PERF_HEADER_SIZE + i * self._PERF_ENTRY_SIZE
            if off + self._PERF_ENTRY_SIZE > len(data):
                break
            node_idx, _, _, duration = struct.unpack_from('<I4xQQQ', data, off)
            if node_idx == self._PERF_SENTINEL:
                continue
            name = data[off + 32:off + 32 + 256].split(b'\x00')[0].decode('utf-8', errors='replace')
            nodes.append((name, duration))
        return nodes

    # Second section of the same file: int32 count, then 104-byte TidlLayerPerfEntry records
    # '<IIii11Q' (subgraph_id, layer_idx, layer_exec_id, layer_type, 11 x uint64 profile points).
    # ddr_bw_read_bytes / ddr_bw_write_bytes are the 9th and 10th uint64 (indices 12 and 13).
    _TIDL_LAYER_FMT = '<IIii11Q'
    _TIDL_LAYER_SIZE = struct.calcsize(_TIDL_LAYER_FMT)   # 104

    def _read_tidl_layer_ddr(self):
        """(read_bytes, write_bytes) summed over all TIDL layers of the last frame, or None."""
        path = self._perf_stats_path()
        if not os.path.exists(path):
            return None
        with open(path, 'rb') as fp:
            data = fp.read()
        valid_count = struct.unpack_from('<i', data, 0)[0]
        off = self._PERF_HEADER_SIZE + valid_count * self._PERF_ENTRY_SIZE
        if len(data) < off + 4:
            return None   # no TIDL per-layer section in this trace
        (count,) = struct.unpack_from('<i', data, off)
        read_total = write_total = 0
        for i in range(count):
            entry_off = off + 4 + i * self._TIDL_LAYER_SIZE
            if entry_off + self._TIDL_LAYER_SIZE > len(data):
                break
            vals = struct.unpack_from(self._TIDL_LAYER_FMT, data, entry_off)
            read_total += vals[12]
            write_total += vals[13]
        return (read_total, write_total) if count > 0 else None

    @staticmethod
    def _tidl_ddr_stats_enabled():
        # TIDL fills the per-layer DDR counters only at traceLogLevel >= 2, which the TVM runtime
        # takes from TIDL_RT_DEBUG. That logging slows inference, so use a separate run for latency.
        try:
            return int(os.environ.get('TIDL_RT_DEBUG', '0')) >= 2
        except ValueError:
            return False

    def _measured_copy_time(self):
        """Measured copy-in + copy-out time (seconds) summed over all TIDL subgraphs, or None.
        The AM62D runtime stamps these on the Arm side in ns (CLOCK_MONOTONIC)."""
        if not hasattr(self.interpreter, 'get_TI_benchmark_data'):
            return None
        bench = self.interpreter.get_TI_benchmark_data()
        total = 0
        found = False
        for key in bench:
            if key.startswith('ts:subgraph_') and key.endswith('_copy_in_start'):
                prefix = key[:-len('copy_in_start')]
                total += bench[prefix + 'copy_in_end'] - bench[prefix + 'copy_in_start']
                total += bench[prefix + 'copy_out_end'] - bench[prefix + 'copy_out_start']
                found = True
        return total / presets.DSP_FREQ if found else None

    def _infer_frame_stats(self):
        stats_dict = super()._infer_frame_stats()
        stats_dict['total_cycles'] = None
        # tvmrt-only extras (the shared base wrapper ignores these keys):
        #   tvm_copy_time - measured copy time; tvm_ddr - (read, write) bytes from the TIDL trace.
        # The AM62D runtime has no DDR query (tidl_runtime_rpmsg.cc returns no "ddrstats"
        # function), so the base wrapper's DDR from get_TI_benchmark_data() is always 0.
        stats_dict['tvm_ddr'] = None
        num_tidl_subgraphs = getattr(self, '_num_tidl_subgraphs', None)
        if num_tidl_subgraphs is not None:
            stats_dict['num_subgraphs'] = num_tidl_subgraphs
        if self.kwargs.get('target_machine') == presets.TargetMachineType.TARGET_MACHINE_EVM:
            stats_dict['tvm_copy_time'] = self._measured_copy_time()
        if os.environ.get('TVM_DEBUG_LEVEL') != '2':
            return stats_dict   # other levels (e.g. inspect's 16) distort the cycle counts
        if self._tidl_ddr_stats_enabled():
            stats_dict['tvm_ddr'] = self._read_tidl_layer_ddr()   # TIDL layers only; TVM C7x ops have no counter
        nodes = self._read_node_cycles()
        if nodes:
            total_cycles = sum(cycles for _, cycles in nodes)
            stats_dict['total_cycles'] = total_cycles
            stats_dict['num_subgraphs'] = sum(1 for name, _ in nodes if name.startswith('tidl_'))
            # cycles are only turned into time on the target; host emulation reports cycles only.
            # The trace has one cycle count per layer (no I/O / kernel split), so the total is
            # reported as both core and subgraph time; DDR traffic is not available.
            if self.kwargs.get('target_machine') == presets.TargetMachineType.TARGET_MACHINE_EVM:
                total_time = total_cycles / presets.DSP_FREQ   # seconds
                stats_dict['core_time'] = total_time
                stats_dict['subgraph_time'] = total_time
        return stats_dict

    def _infer_stats(self):
        frame_stats = self._infer_frame_stats()
        total_cycles = frame_stats.get('total_cycles')
        if total_cycles is not None:
            self._infer_stats_sum['infer_cycles_total'] = self._infer_stats_sum.get('infer_cycles_total', 0) + total_cycles
        super()._infer_stats()
        if self.kwargs.get('target_machine') != presets.TargetMachineType.TARGET_MACHINE_EVM:
            return
        # Kept in a tvmrt-only accumulator (not _infer_stats_sum) so the base wrapper's
        # per-frame averaging is untouched; each metric averages over the frames that reported it.
        tvm_sum = self.__dict__.setdefault('_tvm_stats_sum', {})
        copy_time = frame_stats.get('tvm_copy_time')
        if copy_time is not None:
            tvm_sum['copy_ms'] = tvm_sum.get('copy_ms', 0) + copy_time * presets.MILLI_CONST
            tvm_sum['copy_n'] = tvm_sum.get('copy_n', 0) + 1
        ddr = frame_stats.get('tvm_ddr')
        if ddr is not None:
            tvm_sum['read_mb'] = tvm_sum.get('read_mb', 0) + ddr[0] / presets.MEGA_CONST
            tvm_sum['write_mb'] = tvm_sum.get('write_mb', 0) + ddr[1] / presets.MEGA_CONST
            tvm_sum['ddr_n'] = tvm_sum.get('ddr_n', 0) + 1
        copy_n, ddr_n = tvm_sum.get('copy_n', 0), tvm_sum.get('ddr_n', 0)
        self.infer_stats_dict['infer_time_copy_ms'] = tvm_sum['copy_ms'] / copy_n if copy_n else None
        if ddr_n:
            self.infer_stats_dict['ddr_read_mb'] = tvm_sum['read_mb'] / ddr_n
            self.infer_stats_dict['ddr_write_mb'] = tvm_sum['write_mb'] / ddr_n
            self.infer_stats_dict['ddr_transfer_mb'] = (tvm_sum['read_mb'] + tvm_sum['write_mb']) / ddr_n
        else:
            # not measured: replaces the base wrapper's 0 from the always-zero runtime counters
            self.infer_stats_dict['ddr_read_mb'] = self.infer_stats_dict['ddr_write_mb'] = None
            self.infer_stats_dict['ddr_transfer_mb'] = None

    def _run(self, input_data, output_keys=None):
        try:
            os.remove(self._perf_stats_path())   # never read a previous frame's dump
        except OSError:
            pass
        # if model needs additional inputs given in extra_inputs
        if self.kwargs.get('extra_inputs'):
            input_data.update(self.kwargs['extra_inputs'])
        #
        # feed input data
        for key, value in input_data.items():
            self.interpreter.set_input(key, value)
        self.interpreter.run()
        outputs = []
        for i in range(self.interpreter.get_num_outputs()):
            outputs.append(self.interpreter.get_output(i).asnumpy())

        output_keys = output_keys or [d_info['name'] for d_info in self.kwargs['output_details']]
        output_dict = {output_key:output for output_key, output in zip(output_keys, outputs)}
        return input_data, output_dict

    def _create_interpreter_for_import(self, calib_list):
        # onnx and tvm are required only for model import
        # so import inside the function so that inference can be done without it
        from tvm import relay
        from tvm.relay.backend.contrib import tidl

        target_machine = self.kwargs['target_machine']
        target_device = self.kwargs['target_device']
        platform_name = self.platform_mapping_dict[target_device]

        model_path = self.kwargs['model_path']
        model_path0 = model_path[0] if isinstance(model_path, (list,tuple)) else model_path

        input_details = self.kwargs['input_details']
        input_shape = {inp_d['name']:inp_d['shape'] for inp_d in input_details}
        input_keys = list(input_shape.keys())

        artifacts_folder = self.kwargs['artifacts_folder']
        os.makedirs(artifacts_folder, exist_ok=True)

        from tvm.contrib import tidl

        # the artifact files that are generated
        deploy_lib = 'deploy_lib.so'
        deploy_graph = 'deploy_graph.json'
        deploy_params = 'deploy_param.params'

        for target_machine_cur in self.supported_machines:
            if target_machine_cur == presets.TargetMachineType.TARGET_MACHINE_EVM:
                if(os.path.exists(os.path.join(artifacts_folder, f'{deploy_lib}.pc'))):
                    print("INFO: Reusing TIDL artifacts from x86 compilation for target compilation")
                    os.environ["REUSE_TIDL_ARTIFACTS"] = '1'

            print(f"INFO: Compiling for target device -- {target_machine_cur}")
            status = tidl.compile_model(
                                        platform = platform_name.lower(),
                                        compile_for_device = (True if (target_machine_cur == presets.TargetMachineType.TARGET_MACHINE_EVM) else False),
                                        enable_tidl_offload = self.kwargs.get('tidl_offload', True),
                                        delegate_options = self.kwargs['runtime_options'],
                                        calibration_input_list = calib_list,
                                        model_path = model_path0,
                                        input_shape_dict = input_shape
                                        ### Optional arguments: This API does model to Relay conversion internally, however it can be overridden using already converted IR module and params 
                                        # mod = mod,   # Input Relay IR module.
                                        # params = params   # The parameter dict used by Relay.
                                        )
            assert(status)
            os.listdir(artifacts_folder)
            
            # save the deployables
            path_lib_orig = os.path.join(artifacts_folder, f'{deploy_lib}')
            path_graph_orig = os.path.join(artifacts_folder, f'{deploy_graph}')
            path_params_orig = os.path.join(artifacts_folder, f'{deploy_params}')

            path_lib_target_machine = os.path.join(artifacts_folder, f'{deploy_lib}.{target_machine_cur}')
            path_graph_target_machine = os.path.join(artifacts_folder, f'{deploy_graph}.{target_machine_cur}')
            path_params_target_machine = os.path.join(artifacts_folder, f'{deploy_params}.{target_machine_cur}')

            os.rename(path_lib_orig, path_lib_target_machine)
            os.rename(path_graph_orig, path_graph_target_machine)
            os.rename(path_params_orig, path_params_target_machine)

            os.environ.pop("REUSE_TIDL_ARTIFACTS", None) # Clean up this env variable for next run

        # create a symbolic link to the deploy_lib specified in target_machine
        artifacts_folder = self.kwargs['artifacts_folder']
        cwd = os.getcwd()
        os.chdir(artifacts_folder)
        artifact_files = [deploy_lib, deploy_graph, deploy_params]
        for artifact_file in artifact_files:
            os.symlink(f'{artifact_file}.{target_machine}', artifact_file)
        #
        os.chdir(cwd)
        return status

    def _format_input_data(self, input_data):
        if isinstance(input_data, dict):
            return input_data

        if not isinstance(input_data, (list,tuple)):
            input_data = (input_data,)

        input_details = self.kwargs['input_details']
        input_shape = {inp_d['name']:inp_d['shape'] for inp_d in input_details}
        input_keys = list(input_shape.keys())
        input_data = {d_name:d for d_name, d in zip(input_keys,input_data)}
        return input_data

    def _set_default_options(self, kwargs):
        return kwargs

    def set_runtime_option(self, option, value):
        advanced_options_prefix = 'advanced_options:'
        if advanced_options_prefix in option:
            option = option.replace(advanced_options_prefix, '')
            self.kwargs['runtime_options']['advanced_options'][option] = value
        else:
            self.kwargs['runtime_options'][option] = value

    def get_runtime_option(self, option, default=None):
        advanced_options_prefix = 'advanced_options:'
        if advanced_options_prefix in option:
            option = option.replace(advanced_options_prefix, '')
            return self.kwargs['runtime_options']['advanced_options'].get(option, default)
        else:
            return self.kwargs['runtime_options'].get(option, default)

    def _get_input_details(self, dlr_interpreter, input_details=None):
        if input_details is None:
            model_path = self.kwargs['model_path']
            model_path0 = model_path[0] if isinstance(model_path, (list,tuple)) else model_path
            model_type = self.kwargs.get('model_type',None) or os.path.splitext(model_path0)[1][1:]
            if model_type == 'onnx':
                try:
                    input_details = self._get_io_details_onnx_graph(model_path0, 'input')
                except ImportError:
                    import onnxruntime  # legacy fallback if onnx pkg unavailable
                    sess_options = onnxruntime.SessionOptions()
                    ep_list = ['CPUExecutionProvider']
                    interpreter = onnxruntime.InferenceSession(model_path0, providers=ep_list,
                                    provider_options=[{}], sess_options=sess_options)
                    input_details = super()._get_input_details_onnx(interpreter, input_details)
                    del interpreter
            elif model_type == 'tflite':
                import tflite_runtime.interpreter as tflitert_interpreter
                runtime_options_temp = copy.deepcopy(self.kwargs['runtime_options'])
                runtime_options_temp['artifacts_folder'] = os.path.join(runtime_options_temp['artifacts_folder'], '_temp_details')
                self.kwargs['runtime_options']['import'] = 'yes'
                os.makedirs(runtime_options_temp['artifacts_folder'], exist_ok=True)
                self._clear_folder(runtime_options_temp['artifacts_folder'])
                interpreter = tflitert_interpreter.Interpreter(model_path0)
                input_details = self._get_input_details_tflite(interpreter, input_details)
                self._clear_folder(runtime_options_temp['artifacts_folder'], remove_base_folder=True)
                del interpreter
                del runtime_options_temp
            else:
                raise RuntimeError('input_details can be obtained for onnx and tiflite models - for others, it must be provided')
            #
        #
        return input_details

    def _get_output_details(self, dlr_interpreter, output_details=None):
        if output_details is None:
            model_path = self.kwargs['model_path']
            model_path0 = model_path[0] if isinstance(model_path, (list,tuple)) else model_path
            model_type = self.kwargs.get('model_type',None) or os.path.splitext(model_path0)[1][1:]
            if model_type == 'onnx':
                try:
                    output_details = self._get_io_details_onnx_graph(model_path0, 'output')
                except ImportError:
                    import onnxruntime  # legacy fallback if onnx pkg unavailable
                    sess_options = onnxruntime.SessionOptions()
                    ep_list = ['CPUExecutionProvider']
                    interpreter = onnxruntime.InferenceSession(model_path0, providers=ep_list,
                                    provider_options=[{}], sess_options=sess_options)
                    output_details = super()._get_output_details_onnx(interpreter, output_details)
                    del interpreter
            elif model_type == 'tflite':
                import tflite_runtime.interpreter as tflitert_interpreter
                runtime_options_temp = copy.deepcopy(self.kwargs['runtime_options'])
                runtime_options_temp['artifacts_folder'] = os.path.join(runtime_options_temp['artifacts_folder'], '_temp_details')
                self.kwargs['runtime_options']['import'] = 'yes'
                os.makedirs(runtime_options_temp['artifacts_folder'], exist_ok=True)
                self._clear_folder(runtime_options_temp['artifacts_folder'])
                interpreter = tflitert_interpreter.Interpreter(model_path0)
                output_details = self._get_output_details_tflite(interpreter, output_details)
                self._clear_folder(runtime_options_temp['artifacts_folder'], remove_base_folder=True)
                del interpreter
                del runtime_options_temp
            else:
                raise RuntimeError('output_details can be obtained for onnx and tiflite models - for others, it must be provided')
            #
        #
        return output_details

    def _load_mxnet_model(self, model_path):
        import mxnet
        assert isinstance(model_path, list) and len(model_path) == 2, 'mxnet model path must be a list of size 2'

        model_json = mxnet.symbol.load(model_path[0])
        save_dict = mxnet.ndarray.load(model_path[1])
        arg_params = {}
        aux_params = {}
        for key, param in save_dict.items():
            tp, name = key.split(':', 1)
            if tp == 'arg':
                arg_params[name] = param
            elif tp == 'aux':
                aux_params[name] = param
            #
        #
        return model_json, arg_params, aux_params
