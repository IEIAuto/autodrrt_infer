"""Check Thor dependencies and bundled entry points without loading weights."""
import ctypes
from importlib import import_module
from pathlib import Path
import torch
import triton
if triton.__version__ != "3.7.0":
    raise RuntimeError("Expected Triton 3.7.0")
import AutoDRRT.Infer as sdk

print("SDK", sdk.__version__, sdk.__file__, "torch", torch.__version__)
if torch.cuda.get_device_capability() != (11, 0):
    raise RuntimeError("Expected Thor SM110")
for name in ("flashdrive", "alpamayo1_5", "paroquant", "AutoDRRT.Infer.autodrrt_infer_kernels",
             "AutoDRRT.Infer._alpamayo15_nvfp4"):
    import_module(name)
for lib, entry in (("shift", "fused_shift"), ("act", "act64")):
    getattr(ctypes.CDLL(str(sdk.kernel_dir / (lib+".so"))), entry)
print("Thor runtime import and symbol checks passed")
