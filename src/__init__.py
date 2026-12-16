"""Dev-design implementation (docs/IMPLEMENTATION.md). Run modules as `python -m src.<module>`."""
import os as _os

# Defaults for unattended runs (override by exporting the variables yourself):
# - never send a stored Hugging Face token to public repos (an expired token makes public downloads fail with 401)
# - use transformers' built-in layers instead of fetching optimized kernels from the Hub at load time
_os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
_os.environ.setdefault("USE_HUB_KERNELS", "NO")
