#!/usr/bin/env python3
"""
Thin shim — delegates to the canonical generate_pipeline_config.py in the
central pipeline_configs/ store.

The generator has been moved to:
  runner/lm/blocks/pipeline_configs/generate_pipeline_config.py

This file exists only for backward-compatibility with any scripts that
referenced the old path.
"""
import sys
from pathlib import Path

# Import everything from the canonical location so callers of
# `from generate_pipeline_config import build_pipeline_config, ...` still work.
_canonical = Path(__file__).parent.parent.parent.parent / "blocks" / "pipeline_configs"
if str(_canonical) not in sys.path:
    sys.path.insert(0, str(_canonical))

from generate_pipeline_config import (   # noqa: F401, F403  (re-export)
    build_pipeline_config,
    detect_layout,
    detect_model_type,
    main,
    DECODER_CANDIDATES,
    VISION_CANDIDATES,
    EMBED_ONNX_CANDIDATES,
    EMBED_ST_CANDIDATES,
    PREPROCESSOR_MAP,
    MROPE_MODELS,
    MODEL_TYPE_TO_FILENAME,
)

if __name__ == "__main__":
    sys.exit(main())
