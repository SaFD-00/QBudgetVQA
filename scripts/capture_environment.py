"""Record the actual inference environment without reading credentials."""

import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

PACKAGES = ["torch", "torchvision", "transformers", "accelerate", "psutil", "huggingface-hub", "tokenizers",
            "safetensors", "Pillow", "numpy", "pyarrow", "PyYAML", "pytest"]


def main():
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "environment.json")
    data = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "torch_build": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpus": [{"index": i, "name": torch.cuda.get_device_name(i),
                  "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                  "capability": torch.cuda.get_device_capability(i)}
                 for i in range(torch.cuda.device_count())],
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).splitlines(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
