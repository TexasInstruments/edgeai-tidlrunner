"""
OnnxComponentLoader — loads ONNX sessions for all components listed in an infer_config.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import onnxruntime as ort

from .config import ModelZooConfig


class OnnxComponentLoader:
    """Load ONNX sessions for all components listed in the config."""

    def __init__(self, cfg: ModelZooConfig, verbose: bool = False):
        self.cfg = cfg
        self.verbose = verbose
        self.sessions: Dict[str, ort.InferenceSession] = {}

    def load_all(self) -> Dict[str, ort.InferenceSession]:
        runtime_cfg = self.cfg.runtime
        provider_priority = runtime_cfg.get(
            "provider_priority",
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        auto_select = runtime_cfg.get("auto_select_provider", True)
        available = set(ort.get_available_providers())

        print(f"\n{'='*60}")
        print(f"Loading model: {self.cfg.model.get('name', self.cfg.model_dir.name)}")
        print(f"Model dir:     {self.cfg.model_dir}")
        print(f"Available ORT providers: {', '.join(available)}")
        print(f"{'='*60}")

        sess_opts = self._build_session_options(runtime_cfg.get("session_options", {}))

        for name in self.cfg.component_names:
            if self.cfg.components[name].get("format") == "safetensors":
                print(f"\n  Skipping {name} (safetensors — loaded as weight tensor)")
                continue

            model_file = self.cfg.component_file(name)
            if not model_file.exists():
                print(f"  [SKIP] {name}: file not found ({model_file.name})")
                continue

            print(f"\n  Loading {name}: {model_file.name}")
            session = self._load_with_provider_fallback(
                model_file, sess_opts, provider_priority, available, auto_select
            )
            self.sessions[name] = session

            if self.verbose:
                self._print_io(name, session)

        print(f"\n{'='*60}\n")
        return self.sessions

    def _build_session_options(self, opts: Dict) -> ort.SessionOptions:
        so = ort.SessionOptions()
        level_map = {
            "ORT_DISABLE_ALL":     ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "ORT_ENABLE_BASIC":    ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "ORT_ENABLE_EXTENDED": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "ORT_ENABLE_ALL":      ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }
        so.graph_optimization_level = level_map.get(
            opts.get("graph_optimization_level", "ORT_ENABLE_ALL"),
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        )
        if opts.get("intra_op_num_threads", 0) > 0:
            so.intra_op_num_threads = opts["intra_op_num_threads"]
        if opts.get("inter_op_num_threads", 0) > 0:
            so.inter_op_num_threads = opts["inter_op_num_threads"]
        if opts.get("enable_profiling", False):
            so.enable_profiling = True
        return so

    def _load_with_provider_fallback(
        self,
        model_path: Path,
        sess_opts: ort.SessionOptions,
        provider_priority: List[str],
        available: set,
        auto_select: bool,
    ) -> ort.InferenceSession:
        abs_path = str(model_path.resolve())

        preferred = (
            [p for p in provider_priority if p in available]
            if auto_select
            else ([provider_priority[0]] if provider_priority else [])
        )
        if "CPUExecutionProvider" not in preferred:
            preferred.append("CPUExecutionProvider")

        # Warn when GPU is requested but shadowed by the CPU-only onnxruntime package.
        if "CUDAExecutionProvider" in provider_priority and "CUDAExecutionProvider" not in available:
            try:
                import importlib.metadata
                pkgs = {d.metadata["Name"].lower() for d in importlib.metadata.distributions()}
                if "onnxruntime" in pkgs and "onnxruntime-gpu" in pkgs:
                    print(
                        "  [WARN] CUDAExecutionProvider not available even though "
                        "onnxruntime-gpu is installed.\n"
                        "         Both 'onnxruntime' and 'onnxruntime-gpu' are installed — "
                        "the CPU version shadows the GPU one.\n"
                        "         Fix: pip uninstall onnxruntime"
                    )
            except Exception:
                pass

        ort_log_level_env = os.environ.get("ORT_LOGGING_LEVEL", "")

        def _try_load(providers: List[str]) -> Optional[ort.InferenceSession]:
            suppress = providers != ["CPUExecutionProvider"]
            try:
                if suppress:
                    os.environ["ORT_LOGGING_LEVEL"] = "4"
                session = ort.InferenceSession(
                    abs_path, sess_options=sess_opts, providers=providers
                )
                session.get_inputs()
                return session
            except Exception:
                return None
            finally:
                if suppress:
                    if ort_log_level_env:
                        os.environ["ORT_LOGGING_LEVEL"] = ort_log_level_env
                    else:
                        os.environ.pop("ORT_LOGGING_LEVEL", None)

        # Strategy 1: combined provider list (recommended — ORT dispatches per-op)
        session = _try_load(preferred)
        if session is not None:
            label = "+".join(p.replace("ExecutionProvider", "") for p in preferred)
            print(f"    Providers: {label} ✓")
            return session

        # Strategy 2: probe each provider individually
        for provider in preferred:
            session = _try_load([provider])
            if session is not None:
                print(f"    Provider: {provider} ✓")
                return session

        raise RuntimeError(
            f"Failed to load {model_path.name} with any provider "
            f"(tried {preferred}). "
            "This model may require a GPU — check that onnxruntime-gpu is installed."
        )

    def _print_io(self, name: str, session: ort.InferenceSession):
        print("    Inputs:")
        for inp in session.get_inputs():
            print(f"      {inp.name:40s} {inp.type:12s} {inp.shape}")
        print("    Outputs:")
        for out in session.get_outputs():
            print(f"      {out.name:40s} {out.type:12s} {out.shape}")
