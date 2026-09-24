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
import csv
import time
import re

from .. import options


class BaseRuntimeWrapper:
    def __init__(self, **kwargs):
        if not isinstance(kwargs['runtime_options'], options.RuntimeOptions):
            kwargs['runtime_options'] = options.RuntimeOptions(**kwargs['runtime_options']).get_runtime_options()
        #
        self._start_import_done = False
        self._start_inference_done = False
        if not hasattr(self, 'kwargs'):
            self.kwargs = kwargs
        else:
            self.kwargs.update(kwargs)
        #

        meta_file_path = self.kwargs['runtime_options'].get('object_detection:meta_layers_names_list', None)
        if meta_file_path is not None and os.path.exists(meta_file_path):
            # replace confidence_threshold in opject detection prototxt
            self._replace_confidence_threshold(meta_file_path)
        #
                    
        self.infer_stats_dict = {}
        self._infer_stats_sum = {}

    def get_kwargs(self):
        return self.kwargs

    def get_runtime_options(self):
        return self.kwargs['runtime_options']

    def get_input_output_details(self):
        if self._start_import_done or self._start_inference_done:
            return self.kwargs['input_details'], self.kwargs['output_details']
        else:
            return None, None

    def get_stats(self):
        return self.infer_stats_dict
    
    def _get_input_details_onnx(self, interpreter, input_details=None):
        if input_details is None:
            properties = {'name':'name', 'shape':'shape', 'type':'type'}
            input_details = []
            model_input_details = interpreter.get_inputs()
            for inp_d in model_input_details:
                inp_dict = {}
                for p_key, p_val in properties.items():
                    inp_d_val = getattr(inp_d, p_key)
                    if p_key == 'type':
                        inp_d_val = str(inp_d_val)
                    #
                    if p_key == 'shape':
                        inp_d_val = list(inp_d_val)
                    #
                    inp_dict[p_val] = inp_d_val
                #
                input_details.append(inp_dict)
            #
        #
        return input_details

    def _get_output_details_onnx(self, interpreter, output_details=None):
        if output_details is None:
            properties = {'name':'name', 'shape':'shape', 'type':'type'}
            output_details = []
            model_output_details = interpreter.get_outputs()
            for oup_d in model_output_details:
                oup_dict = {}
                for p_key, p_val in properties.items():
                    oup_d_val = getattr(oup_d, p_key)
                    if p_key == 'type':
                        oup_d_val = str(oup_d_val)
                    #
                    if p_key == 'shape':
                        oup_d_val = list(oup_d_val)
                    #
                    oup_dict[p_val] = oup_d_val
                #
                output_details.append(oup_dict)
            #
        #
        return output_details

    def _onnx_type_str(self, elem_type):
        import onnx
        return f"tensor({onnx.TensorProto.DataType.Name(elem_type).lower()})"

    def _get_io_details_onnx_graph(self, model_path, which):
        import onnx
        model = onnx.load(model_path)
        graph = model.graph
        initializer_names = {init.name for init in graph.initializer}
        value_infos = graph.input if which == 'input' else graph.output
        details = []
        for value_info in value_infos:
            if value_info.name in initializer_names:
                continue
            #
            tensor_type = value_info.type.tensor_type
            shape = []
            for dim in tensor_type.shape.dim:
                shape.append(dim.dim_value if dim.HasField('dim_value') else (dim.dim_param or None))
            #
            details.append({
                'name': value_info.name,
                'shape': shape,
                'type': self._onnx_type_str(tensor_type.elem_type),
            })
        #
        return details

    def _get_input_details_tflite(self, interpreter, input_details=None):
        if input_details is None:
            properties = {'name':'name', 'shape':'shape', 'dtype':'type', 'index':'index'}
            input_details = []
            model_input_details = interpreter.get_input_details()
            for inp_d in model_input_details:
                inp_dict = {}
                for p_key, p_val in properties.items():
                    inp_d_val = inp_d[p_key]
                    if p_key == 'dtype':
                        inp_d_val = str(inp_d_val)
                    #
                    if p_key == 'shape':
                        inp_d_val = [int(val) for val in inp_d_val]
                    #
                    inp_dict[p_val] = inp_d_val
                #
                input_details.append(inp_dict)
            #
        #
        return input_details

    def _get_output_details_tflite(self, interpreter, output_details=None):
        if output_details is None:
            properties = {'name':'name', 'shape':'shape', 'dtype':'type', 'index':'index'}
            output_details = []
            model_output_details = interpreter.get_output_details()
            for oup_d in model_output_details:
                oup_dict = {}
                for p_key, p_val in properties.items():
                    oup_d_val = oup_d[p_key]
                    if p_key == 'dtype':
                        oup_d_val = str(oup_d_val)
                    #
                    if p_key == 'shape':
                        oup_d_val = [int(val) for val in oup_d_val]
                    #
                    oup_dict[p_val] = oup_d_val
                #
                output_details.append(oup_dict)
            #
        #
        return output_details

    def _pre_inference(self, *args, **kwargs):
        if self.kwargs['target_machine'] == options.presets.TargetMachineType.TARGET_MACHINE_EVM:        
            self._infer_stats_sum['invoke_start_time'] = time.time()
        #
        
    def _post_inference(self, *args, **kwargs):
        if self.kwargs['target_machine'] == options.presets.TargetMachineType.TARGET_MACHINE_EVM:        
            delta_time = time.time() - self._infer_stats_sum['invoke_start_time']
            self._infer_stats_sum['infer_time_invoke_ms'] = self._infer_stats_sum.get('infer_time_invoke_ms', 0) + delta_time * options.presets.MILLI_CONST
        #
        self._infer_stats()
        
    def _infer_stats(self):
        stats_dict = self._infer_frame_stats()
        self.infer_stats_dict['num_frames'] = self.infer_stats_dict.get('num_frames', 0) + 1
        # compute and populate final stats so that it can be used in result
        num_subgraphs = stats_dict.get('num_subgraphs', 0) or 0 # 0 if None
        self._infer_stats_sum['num_subgraphs'] = int(self._infer_stats_sum.get('num_subgraphs', 0) + num_subgraphs)
        if self.kwargs['target_machine'] == options.presets.TargetMachineType.TARGET_MACHINE_EVM:
            core_time = stats_dict.get('core_time', 0) or 0 # 0 if None
            subgraph_time = stats_dict.get('subgraph_time', 0) or 0 # 0 if None
            read_total = stats_dict.get('read_total', 0) or 0 # 0 if None
            write_total = stats_dict.get('write_total', 0) or 0 # 0 if None
            self._infer_stats_sum['infer_time_core_ms'] = self._infer_stats_sum.get('infer_time_core_ms', 0) + core_time * options.presets.MILLI_CONST
            self._infer_stats_sum['infer_time_subgraph_ms'] = self._infer_stats_sum.get('infer_time_subgraph_ms', 0) + subgraph_time * options.presets.MILLI_CONST
            self._infer_stats_sum['ddr_transfer_mb'] = self._infer_stats_sum.get('ddr_transfer_mb', 0) + (read_total + write_total) / options.presets.MEGA_CONST
        #
        for k, v in self._infer_stats_sum.items():
            self.infer_stats_dict[k] = self._infer_stats_sum[k] / self.infer_stats_dict['num_frames']
        #
        if 'perfsim_time' in stats_dict:
            self.infer_stats_dict.update({'perfsim_time_ms': stats_dict['perfsim_time'] * options.presets.MILLI_CONST if stats_dict['perfsim_time'] else None})
        #
        if 'perfsim_ddr_transfer' in stats_dict:
            self.infer_stats_dict.update({'perfsim_ddr_transfer_mb': stats_dict['perfsim_ddr_transfer'] / options.presets.MEGA_CONST if stats_dict['perfsim_ddr_transfer'] else None})
        #
        if 'perfsim_macs' in stats_dict:
            self.infer_stats_dict.update({'perfsim_gmacs': stats_dict['perfsim_macs'] / options.presets.GIGA_CONST if stats_dict['perfsim_macs'] else None})
        #

    def _infer_frame_stats(self):
        stats_dict = dict()
        stats_dict['num_subgraphs'] = None
        stats_dict['num_frames'] = None

        stats_dict['total_time'] = None
        stats_dict['core_time'] = None
        stats_dict['subgraph_time'] = None
        stats_dict['read_total'] = None
        stats_dict['write_total'] = None

        stats_dict['perfsim_macs'] = None
        stats_dict['perfsim_time'] = None
        stats_dict['perfsim_ddr_transfer'] = None

        if hasattr(self.interpreter, 'get_TI_benchmark_data'):
            stats_dict = self._tidl_infer_stats()
            stats_dict['num_frames'] = 1
        #
        try:
            perfsim_stats = self._infer_perfsim_stats()
            stats_dict.update(perfsim_stats)
        except Exception as e:
            print(f'WARNING: perfsim stats could not be obtained: {e}')
        #
        return stats_dict


    def _replace_confidence_threshold(self, filename):
        if not filename.endswith('.prototxt'):
            return
        #
        detection_threshold = self.kwargs['runtime_options'].get('object_detection:confidence_threshold', None)
        detection_top_k = self.kwargs['runtime_options'].get('object_detection:top_k', None)
        detection_nms_threshold = self.kwargs['runtime_options'].get('object_detection:nms_threshold', None)
        detection_keep_top_k = self.kwargs['runtime_options'].get('object_detection:keep_top_k', None)

        space_string = ' '
        with open(filename) as fp:
            lines = fp.readlines()
        #
        for line_index, line in enumerate(lines):
            line = line.rstrip()
            if detection_threshold is not None:
                match_str1 = 'confidence_threshold:'
                replacement_key1 = line.lstrip(space_string).split(space_string)[0]
                if match_str1 == replacement_key1: # exact match
                    replacement_str1 = f'{replacement_key1} {detection_threshold}'
                    leading_spaces = len(line) - len(line.lstrip(space_string))
                    line = space_string * leading_spaces + replacement_str1
                #
            #
            if detection_top_k is not None:
                match_str2 = 'top_k:'
                replacement_key2 = line.lstrip(space_string).split(space_string)[0]
                if match_str2 == replacement_key2: # exact match
                    replacement_str2 = f'{replacement_key2} {detection_top_k}'
                    leading_spaces = len(line) - len(line.lstrip(space_string))
                    line = space_string * leading_spaces + replacement_str2
                #
            #
            if detection_nms_threshold is not None:
                match_str3 = 'nms_threshold:'
                replacement_key3 = line.lstrip(space_string).split(space_string)[0]
                if match_str3 == replacement_key3: # exact match
                    replacement_str3 = f'{replacement_key3} {detection_nms_threshold}'
                    leading_spaces = len(line) - len(line.lstrip(space_string))
                    line = space_string * leading_spaces + replacement_str3
                #
            #
            if detection_keep_top_k is not None:
                match_str4 = 'keep_top_k:'
                replacement_key4 = line.lstrip(space_string).split(space_string)[0]
                if match_str4 == replacement_key4: # exact match
                    replacement_str4 = f'{replacement_key4} {detection_keep_top_k}'
                    leading_spaces = len(line) - len(line.lstrip(space_string))
                    line = space_string * leading_spaces + replacement_str4
                #
            #
            lines[line_index] = line
        #

        with open(filename, 'w') as fp:
            fp.write('\n'.join(lines))
        #
        
    def _tidl_infer_stats(self):
        benchmark_dict = self.interpreter.get_TI_benchmark_data()
        subgraph_time = copy_time = 0
        cp_in_time = cp_out_time = 0
        subgraphIds = []
        for stat in benchmark_dict.keys():
            if 'proc_start' in stat:
                if self.kwargs['name'] == 'onnxrt':
                    value = stat.split("ts:subgraph_")
                    value = value[1].split("_proc_start")
                    subgraphIds.append(value[0])
                else:
                    subgraphIds.append(int(re.sub("[^0-9]", "", stat)))
                #
            #
        #
        for i in range(len(subgraphIds)):
            subgraph_time += benchmark_dict['ts:subgraph_'+str(subgraphIds[i])+'_proc_end'] - benchmark_dict['ts:subgraph_'+str(subgraphIds[i])+'_proc_start']
            cp_in_time += benchmark_dict['ts:subgraph_'+str(subgraphIds[i])+'_copy_in_end'] - benchmark_dict['ts:subgraph_'+str(subgraphIds[i])+'_copy_in_start']
            cp_out_time += benchmark_dict['ts:subgraph_'+str(subgraphIds[i])+'_copy_out_end'] - benchmark_dict['ts:subgraph_'+str(subgraphIds[i])+'_copy_out_start']
        #
        copy_time = cp_in_time + cp_out_time
        copy_time = copy_time if len(subgraphIds) == 1 else 0
        total_time = benchmark_dict['ts:run_end'] - benchmark_dict['ts:run_start']
        write_total = benchmark_dict['ddr:read_end'] - benchmark_dict['ddr:read_start']
        read_total = benchmark_dict['ddr:write_end'] - benchmark_dict['ddr:write_start']
        # change units
        total_time = total_time / options.presets.DSP_FREQ
        copy_time = copy_time / options.presets.DSP_FREQ
        subgraph_time = subgraph_time / options.presets.DSP_FREQ
        write_total = write_total
        read_total = read_total
        # core time excluding the copy overhead
        core_time = total_time - copy_time
        stats = {
            'num_subgraphs': len(subgraphIds),
        }
        if self.kwargs['target_machine'] == options.presets.TargetMachineType.TARGET_MACHINE_EVM:
            stats.update({
                'total_time': total_time,
                'core_time': core_time,
                'subgraph_time': subgraph_time,
                'write_total': write_total,
                'read_total': read_total
            })
        #
        return stats

    def _infer_perfsim_stats(self):
        artifacts_folder = self.kwargs['artifacts_folder']
        subgraph_root = os.path.join(artifacts_folder, 'tempDir') \
            if os.path.isdir(os.path.join(artifacts_folder, 'tempDir')) else artifacts_folder
        perfsim_folders = [os.path.join(subgraph_root, d) for d in os.listdir(subgraph_root)]
        perfsim_folders = [d for d in perfsim_folders if os.path.isdir(d)]
        perfsim_dict = {}
        for perfsim_folder in perfsim_folders:
            subgraph_stats = self._subgraph_perfsim_stats(perfsim_folder)
            for k, v in subgraph_stats.items():
                if k in perfsim_dict:
                    perfsim_dict[k] += v
                else:
                    perfsim_dict[k] = v
                #
            #
        #
        return perfsim_dict
    #

    def _subgraph_perfsim_stats(self, perfsim_folder):
        perfsim_files = os.listdir(perfsim_folder)
        if len(perfsim_files) == 0:
            return None
        #
        subgraph_perfsim_dict = {}
        # get the gmac number from netLog file
        netlog_file = perfsim_folder + '.bin_netLog.txt'
        with open(netlog_file) as netlog_fp:
            netlog_reader = csv.reader(netlog_fp)
            netlog_data = [data for data in netlog_reader]
            perfsim_macs = [row for row in netlog_data if 'total giga macs' in row[0].lower()][0][0]
            perfsim_macs = float(perfsim_macs.split(':')[1])
            # change units - convert gmacs to macs
            perfsim_macs = perfsim_macs * options.presets.GIGA_CONST
            subgraph_perfsim_dict.update({'perfsim_macs': perfsim_macs})
        #
        # get the perfsim cycles
        graph_name = os.path.basename(perfsim_folder)
        perfsim_csv = [p for p in perfsim_files if graph_name in p and os.path.splitext(p)[1] == '.csv' and not p.startswith('.')][0]
        perfsim_csv = os.path.join(perfsim_folder, perfsim_csv)
        with open(perfsim_csv) as perfsim_fp:
            perfsim_reader = csv.reader(perfsim_fp)
            perfsim_data = [data for data in perfsim_reader]

            # perfsim time - read from file
            perfsim_time = [row for row in perfsim_data if 'total network time (us)' in row[0].lower()][0][0]
            perfsim_time = float(perfsim_time.split('=')[1])
            # change units - convert from ultrasec to seconds
            perfsim_time = perfsim_time / options.presets.ULTRA_CONST
            subgraph_perfsim_dict.update({'perfsim_time': perfsim_time})

            # perfsim cycles - read from file
            # perfsim_cycles = [row for row in perfsim_data if 'total network cycles (mega)' in row[0].lower()][0][0]
            # perfsim_cycles = float(perfsim_cycles.split('=')[1])
            # change units - convert from mega cycles to cycles
            # perfsim_cycles = perfsim_cycles * options.presets.MEGA_CONST
            # subgraph_perfsim_dict.update({'perfsim_cycles': perfsim_cycles})

            # perfsim ddr transfer - read from file
            perfsim_ddr_transfer = [row for row in perfsim_data if 'ddr bw (mega bytes) : total' in row[0].lower()][0][0]
            perfsim_ddr_transfer = float(perfsim_ddr_transfer.split('=')[1])
            # change units - convert from megabytes to bytes
            perfsim_ddr_transfer = perfsim_ddr_transfer * options.presets.MEGA_CONST
            subgraph_perfsim_dict.update({'perfsim_ddr_transfer': perfsim_ddr_transfer})
        #
        return subgraph_perfsim_dict
