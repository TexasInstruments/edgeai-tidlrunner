# Canonical location: edgeai_tidlrunner.runner.lm.blocks.inference.unified_inference
# This shim re-exports everything so existing imports keep working.
from edgeai_tidlrunner.runner.lm.blocks.inference.unified_inference import (  # noqa: F401
    UnifiedInference,
    inspect_model,
    main,
)
