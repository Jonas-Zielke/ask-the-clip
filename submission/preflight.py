from __future__ import annotations

import importlib
import os
import sys

MODEL = "/opt/app/models/Qwen3-VL-4B-Instruct"
ADAPTERS = "/opt/app/adapters"
RUNTIME_MODULES = (
    "torchvision",
    "transformers",
    "cv2",
    "sklearn",
    "peft",
    "avcsr.runtime.pipeline",
)


def missing_files() -> list[str]:
    missing = []
    if not os.path.exists(os.path.join(MODEL, "config.json")):
        missing.append(MODEL)
    for adapter in filter(None, os.environ.get("AVCSR_ADAPTERS", "").split(",")):
        if not os.path.exists(os.path.join(adapter, "adapter_config.json")):
            missing.append(adapter)
    if not any(
        os.path.exists(os.path.join(ADAPTERS, name, "adapter_config.json"))
        for name in os.listdir(ADAPTERS)
    ):
        missing.append(f"{ADAPTERS}/*")
    return missing


def check_build() -> int:
    for module in RUNTIME_MODULES:
        importlib.import_module(module)
    if missing := missing_files():
        print("FAIL: missing model files:", missing)
        return 1
    print("OK (build-time check); model:", MODEL)
    return 0


def check_device() -> int:
    import torch

    if not torch.cuda.is_available():
        print("FAIL: no CUDA device visible")
        return 1
    archs = torch.cuda.get_arch_list()
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print("device", name, "capability", capability, "archs", archs)
    if "sm_80" not in archs:
        print("FAIL: sm_80 missing from torch arch list")
        return 1
    x = torch.randn(256, 256, device="cuda")
    print(f"OK: {name} capability {capability} matmul={(x @ x).sum().item():.1f}")
    return 0


def main() -> int:
    import torch

    built = torch.backends.cuda.is_built()
    print("torch", torch.__version__, "cuda build", torch.version.cuda, "cuda built", built)
    if not built or not str(torch.version.cuda or "").startswith("12"):
        print("FAIL: torch is not a CUDA 12 build")
        return 1
    return check_build() if "--build" in sys.argv else check_device()


if __name__ == "__main__":
    sys.exit(main())
