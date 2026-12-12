"""Versions of everything the GPU records depend on (gpu_versions.txt)."""
import ctypes
import platform
import subprocess

import torch
import triton

p = torch.cuda.get_device_properties(0)
drv = ctypes.c_int()
ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(drv))
gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()
lines = [
    f"gpu\t{p.name}",
    f"compute_capability\t{p.major}.{p.minor}",
    f"sms\t{p.multi_processor_count}",
    f"memory_mib\t{p.total_memory // 2**20}",
    f"cuda_driver_api\t{drv.value}",
    f"torch\t{torch.__version__}",
    f"torch_cuda\t{torch.version.cuda}",
    f"cudnn\t{torch.backends.cudnn.version()}",
    f"triton\t{triton.__version__}",
    f"python\t{platform.python_version()}",
    f"gcc\t{gcc[0] if gcc else 'none'}",
    f"arch_list\t{' '.join(torch.cuda.get_arch_list())}",
]
print("\n".join(lines))
