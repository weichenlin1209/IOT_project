#!/usr/bin/env python3
"""Merge the local LoRA adapter and convert it to an ARM-friendly GGUF model.

Run this on the development workstation, not on the Raspberry Pi. The source
adapter and base model default to the paths used by this repository.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER = REPO_ROOT / "mods_model" / "model_120_30"
DEFAULT_BASE = REPO_ROOT / "crawler" / "data" / "models" / "Llama-3.2-3B-Instruct"
DEFAULT_LLAMA_CPP = REPO_ROOT / "llama.cpp"
DEFAULT_MODEL_OUTPUT = Path(__file__).resolve().parents[1] / "models" / "chapter-q4_k_m.gguf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--llama-cpp", type=Path, default=DEFAULT_LLAMA_CPP)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--quantization", default="Q4_K_M", choices=("Q3_K_M", "Q4_K_M", "Q5_K_M"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_model = args.base_model.expanduser().resolve()
    adapter = args.adapter.expanduser().resolve()
    llama_cpp = args.llama_cpp.expanduser().resolve()
    output = args.output.expanduser().resolve()

    for path, label in ((base_model, "base model"), (adapter, "LoRA adapter"), (llama_cpp, "llama.cpp source")):
        if not path.is_dir():
            raise SystemExit(f"{label} directory does not exist: {path}")
    if not (base_model / "model.safetensors.index.json").is_file():
        raise SystemExit(f"Base model is missing its safetensors index: {base_model}")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise SystemExit(f"Adapter weights not found: {adapter}")

    converter = llama_cpp / "convert_hf_to_gguf.py"
    quantizer = llama_cpp / "build" / "bin" / "llama-quantize"
    if not converter.is_file():
        raise SystemExit(f"llama.cpp converter not found: {converter}")
    if not quantizer.is_file():
        raise SystemExit(f"Build llama-quantize first; expected: {quantizer}")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit(
            "Model conversion requires the project's training environment (torch, transformers, peft)."
        ) from error

    output.parent.mkdir(parents=True, exist_ok=True)
    conversion_root = output.parent / ".conversion"
    conversion_root.mkdir(parents=True, exist_ok=True)
    compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device_map = "auto" if torch.cuda.is_available() else "cpu"

    with tempfile.TemporaryDirectory(prefix="chapter-gguf-", dir=conversion_root) as temporary_dir:
        temporary = Path(temporary_dir)
        merged_dir = temporary / "merged"
        f16_model = temporary / "chapter-f16.gguf"
        temporary_output = temporary / output.name

        print(f"Loading base model on {device_map} using {compute_dtype}…", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(base_model),
            torch_dtype=compute_dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            use_safetensors=True,
        )
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        print("Merging LoRA adapter…", flush=True)
        model = model.merge_and_unload()
        model.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
        tokenizer = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)
        tokenizer.save_pretrained(merged_dir)
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("Converting merged model to GGUF F16…", flush=True)
        subprocess.run(
            [sys.executable, str(converter), str(merged_dir), "--outfile", str(f16_model), "--outtype", "f16"],
            check=True,
        )
        print(f"Quantizing to {args.quantization}…", flush=True)
        subprocess.run([str(quantizer), str(f16_model), str(temporary_output), args.quantization], check=True)
        os.replace(temporary_output, output)

    for filename in ("LICENSE.txt", "USE_POLICY.md"):
        source = base_model / filename
        if source.is_file():
            shutil.copy2(source, output.parent / filename)

    print(f"Ready: {output} ({output.stat().st_size / (1024**3):.2f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
