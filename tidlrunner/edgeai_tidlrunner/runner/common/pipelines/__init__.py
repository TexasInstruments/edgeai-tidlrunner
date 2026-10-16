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


from .infer import InferModel
from .compile import CompileModel
from .evaluate import InferEvaluate
from .inspect_.inspect_analyze import CompileAnalyzeNoTIDL, InferAnalyzeNoTIDL, CompileAnalyzeTIDL32, InferAnalyzeTIDL32, CompileAnalyzeTIDL, InferAnalyzeTIDL, InferAnalyzeFinal
from .report import GenReport
from .surgery import ModelSurgery
from .extract import ExtractNodes
from .package import PackageArtifacts
from .inspect import GenerateModelInspectorJSON, GenerateModelInspectorHTML, UpdateModelInspectorEVMPerfJSON, UpdateModelInspectorEVMAccuracyJSON
from .help import HelpRunner


def get_command_pipelines(**kwargs):
    command_module_name_dict = {
        # compile related
        'compile': ['CompileModel', 'GenerateModelInspectorJSON', 'GenerateModelInspectorHTML'],
        'infer': ['InferModel', 'UpdateModelInspectorEVMPerfJSON', 'GenerateModelInspectorHTML'],
        'evaluate': ['InferEvaluate', 'UpdateModelInspectorEVMPerfJSON', 'UpdateModelInspectorEVMAccuracyJSON', 'GenerateModelInspectorHTML'],
        'compile+infer': ['CompileModel', 'GenerateModelInspectorJSON', 'GenerateModelInspectorHTML', 'InferModel'],
        'compile+evaluate': ['CompileModel', 'InferEvaluate', 'GenerateModelInspectorJSON', 'GenerateModelInspectorHTML'],
        'inspect': ['CompileAnalyzeTIDL', 'InferAnalyzeTIDL', 'CompileAnalyzeNoTIDL', 'InferAnalyzeNoTIDL', 'CompileAnalyzeTIDL32', 'InferAnalyzeTIDL32', 'InferAnalyzeFinal','GenerateModelInspectorJSON', 'GenerateModelInspectorHTML'],
        'report': ['GenReport'],   
        'package': ['PackageArtifacts'],
        # other
        'surgery':'ModelSurgery',
        'extract':'ExtractNodes',
        'help':'HelpRunner',
    }
    return command_module_name_dict


def get_pipeline(pipeline_name):
    command_pipelines_dict = get_command_pipelines()
    return command_pipelines_dict[pipeline_name]


def get_command_modules(**kwargs):
    return {
        'InferModel': InferModel,
        'CompileModel': CompileModel,
        'InferEvaluate': InferEvaluate,
        'CompileAnalyzeNoTIDL': CompileAnalyzeNoTIDL,
        'InferAnalyzeNoTIDL': InferAnalyzeNoTIDL,
        'CompileAnalyzeTIDL32': CompileAnalyzeTIDL32,
        'InferAnalyzeTIDL32': InferAnalyzeTIDL32,
        'CompileAnalyzeTIDL': CompileAnalyzeTIDL,
        'InferAnalyzeTIDL': InferAnalyzeTIDL,
        'InferAnalyzeFinal': InferAnalyzeFinal,
        'GenReport': GenReport,
        'ModelSurgery': ModelSurgery,
        'ExtractNodes': ExtractNodes,
        'PackageArtifacts': PackageArtifacts,
        'GenerateModelInspectorJSON': GenerateModelInspectorJSON,
        'GenerateModelInspectorHTML': GenerateModelInspectorHTML,
        'UpdateModelInspectorEVMPerfJSON': UpdateModelInspectorEVMPerfJSON,
        'UpdateModelInspectorEVMAccuracyJSON': UpdateModelInspectorEVMAccuracyJSON,
        'HelpRunner': HelpRunner,
    }

