"""Evaluate a fine-tuned chapter model against the compiled validation JSONL.

Run from the workspace root with::

    python -m crawler.yt_tool.evaluate_model

The evaluator reports strict/fuzzy chapter boundaries, string and semantic title
similarity, classification metrics, and categorized error examples.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

from . import core_utils
from .evaluation_metrics import build_error_buckets, calculate_metrics, normalize_title
from .inferencer import _resolve_model_directory


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = WORKSPACE_ROOT / "mods_model" / "final_model"
DEFAULT_DATASET = (
    WORKSPACE_ROOT
    / "crawler"
    / "data"
    / "YTDownload"
    / "Datasets_Processed"
    / "active_session"
    / "val.jsonl"
)

_CHAPTER_LINE = re.compile(r"^\s*(?:[-*]\s*)?\[(\d+)\]\s+(.+?)\s*$")
_SUBTITLE_LINE = re.compile(r"^\s*\[(\d+)\]", re.MULTILINE)


def parse_completion(text: str, local_count: int) -> dict[str, Any]:
    """Parse the trained ``[local_index] title`` format and validate indices."""
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", cleaned).strip()
    if re.fullmatch(r"none[.!]?", cleaned, flags=re.IGNORECASE):
        return {"chapters": [], "valid": True, "no_chapter": True}

    chapters = []
    valid = bool(cleaned)
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _CHAPTER_LINE.match(line)
        if not match:
            valid = False
            continue
        index = int(match.group(1))
        title = match.group(2).strip()
        if not title:
            valid = False
            continue
        if not (0 <= index < local_count):
            valid = False
        chapters.append({"index": index, "title": title})

    if not chapters:
        valid = False
    return {"chapters": chapters, "valid": valid, "no_chapter": False}


def _load_records(dataset_path: Path, limit: int | None) -> list[dict[str, Any]]:
    records = []
    with dataset_path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, 1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSONL 第 {line_number} 行格式錯誤：{error}") from error

            messages = example.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"JSONL 第 {line_number} 行缺少有效的 messages 欄位")
            if messages[-1].get("role") != "assistant":
                raise ValueError(f"JSONL 第 {line_number} 行最後一則訊息不是 assistant 標準答案")

            prompt_messages = messages[:-1]
            user_text = "\n".join(
                str(message.get("content", ""))
                for message in prompt_messages
                if message.get("role") == "user"
            )
            line_indices = [int(match.group(1)) for match in _SUBTITLE_LINE.finditer(user_text)]
            if not line_indices:
                raise ValueError(f"JSONL 第 {line_number} 行找不到字幕行號 [n]")
            local_count = max(line_indices) + 1

            reference = parse_completion(messages[-1].get("content", ""), local_count)
            if not reference["valid"]:
                raise ValueError(f"JSONL 第 {line_number} 行的 assistant 標準答案格式無效")
            records.append({
                "source_line": line_number,
                "prompt_messages": prompt_messages,
                "local_count": local_count,
                "reference": reference,
            })
            if limit is not None and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"驗證資料集沒有有效樣本：{dataset_path}")
    return records


class SentenceTitleScorer:
    """Cache normalized sentence embeddings and return cosine similarities."""

    def __init__(self, model_name: str, device: str = "auto"):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "語意評測需要 sentence-transformers。請安裝 crawler/requirements.txt 中的相依套件。"
            ) from error

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("指定 embedding device=cuda，但目前 PyTorch 未偵測到 GPU")
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.embeddings: dict[str, Any] = {}

    @staticmethod
    def _key(title: str) -> str:
        return " ".join(str(title).casefold().split())

    def fit(self, titles: list[str]) -> None:
        unique_titles = {
            self._key(title): str(title).strip()
            for title in titles
            if str(title).strip()
        }
        if not unique_titles:
            return
        keys = sorted(unique_titles)
        vectors = self.model.encode(
            [unique_titles[key] for key in keys],
            batch_size=128,
            show_progress_bar=len(keys) > 128,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.embeddings = {key: vectors[index] for index, key in enumerate(keys)}

    def cosine(self, left: str, right: str) -> float:
        left_key, right_key = self._key(left), self._key(right)
        if left_key not in self.embeddings or right_key not in self.embeddings:
            raise KeyError("標題尚未建立 sentence embedding")
        # encode(normalize_embeddings=True) makes the dot product cosine similarity.
        return float(self.embeddings[left_key] @ self.embeddings[right_key])


def _load_model(args: argparse.Namespace):
    try:
        import torch
        from packaging.version import Version
        from transformers import (
            __version__ as transformers_version,
            AutoModelForCausalLM,
            AutoTokenizer,
        )
        from transformers import BitsAndBytesConfig
        from peft import PeftModel
    except ImportError as error:
        raise RuntimeError(
            "缺少模型推論相依套件。請在專案虛擬環境安裝 torch、transformers、peft、accelerate；"
            "使用量化時另需 bitsandbytes。"
        ) from error

    model_dir, is_adapter = _resolve_model_directory(str(args.model))
    if not model_dir:
        raise ValueError(f"找不到有效的模型或 LoRA adapter：{args.model}")

    base_model_id = args.base_model
    if is_adapter and not base_model_id:
        adapter_config_path = Path(model_dir) / "adapter_config.json"
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        base_model_id = str(adapter_config.get("base_model_name_or_path", "")).strip()
        if not base_model_id:
            raise ValueError("adapter_config.json 沒有 base_model_name_or_path，請使用 --base-model 指定基礎模型")
    if not is_adapter:
        base_model_id = model_dir

    if not core_utils.is_hub_repo_id(base_model_id) and not Path(base_model_id).exists():
        raise ValueError(f"找不到基礎模型：{base_model_id}（可用 --base-model 覆寫）")

    has_gpu = torch.cuda.is_available()
    if args.quantization == "auto":
        quantization = "4bit" if has_gpu else "none"
    else:
        quantization = args.quantization
    if quantization != "none" and not has_gpu:
        raise ValueError("4-bit/8-bit 量化需要 CUDA 或 ROCm GPU；CPU 請使用 --quantization none")

    if args.precision == "auto":
        if not has_gpu:
            compute_dtype = torch.float32
        elif torch.cuda.is_bf16_supported():
            compute_dtype = torch.bfloat16
        else:
            compute_dtype = torch.float16
    else:
        compute_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.precision]
        if not has_gpu and compute_dtype != torch.float32:
            print("注意：CPU 推論使用 float32，忽略所選的低精度模式。", file=sys.stderr)
            compute_dtype = torch.float32
        elif compute_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print("注意：GPU 不支援 bfloat16，改用 float16。", file=sys.stderr)
            compute_dtype = torch.float16

    quant_config = None
    if quantization == "4bit":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif quantization == "8bit":
        quant_config = BitsAndBytesConfig(load_in_8bit=True)

    device_map = {"": 0} if has_gpu and torch.cuda.device_count() == 1 else ("auto" if has_gpu else "cpu")
    dtype_argument = "dtype" if Version(transformers_version) >= Version("4.57.0") else "torch_dtype"
    model_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
        dtype_argument: compute_dtype,
    }
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config

    tokenizer_path = model_dir if (Path(model_dir) / "tokenizer_config.json").is_file() else base_model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    core_utils.resolve_pad_token(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)
    if is_adapter:
        model = PeftModel.from_pretrained(model, model_dir)
    model.eval()
    print(f"模型：{model_dir}")
    print(f"基礎模型：{base_model_id}")
    print(f"裝置：{'GPU' if has_gpu else 'CPU'}；量化：{quantization}；精度：{compute_dtype}")
    model_info = {
        "resolved_model": model_dir,
        "base_model": base_model_id,
        "quantization": quantization,
        "precision": str(compute_dtype).replace("torch.", ""),
    }
    return torch, model, tokenizer, model_info


def _generate_prediction(torch, model, tokenizer, prompt_messages, max_new_tokens: int) -> str:
    if getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    else:
        prompt_text = "\n\n".join(
            str(message.get("content", "")) for message in prompt_messages
        ) + "\n"
        inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = inputs.to(model.device)
    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
    generated_ids = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用 val.jsonl 評估微調章節模型的章節位置與標題生成品質。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="LoRA adapter 或完整模型路徑")
    parser.add_argument("--base-model", default=None, help="覆寫 LoRA adapter 中記錄的基礎模型路徑")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="JSONL 驗證資料路徑")
    parser.add_argument("--limit", type=int, default=None, help="只評估前 N 筆；省略則評估完整資料集")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="每筆生成 token 上限")
    parser.add_argument(
        "--quantization", choices=("auto", "none", "4bit", "8bit"), default="auto",
        help="auto 在 GPU 使用 4-bit，在 CPU 使用全精度",
    )
    parser.add_argument(
        "--precision", choices=("auto", "float16", "bfloat16", "float32"), default="auto",
        help="auto 根據硬體選擇精度",
    )
    parser.add_argument(
        "--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2",
        help="用於標題語意 cosine similarity 的 sentence-transformers 模型",
    )
    parser.add_argument(
        "--embedding-device", choices=("auto", "cpu", "cuda"), default="auto",
        help="語意 embedding 運算裝置",
    )
    parser.add_argument("--report", type=Path, default=WORKSPACE_ROOT / "model_evaluation_report.json", help="評估摘要 JSON 輸出路徑")
    parser.add_argument("--predictions", type=Path, default=WORKSPACE_ROOT / "model_evaluation_predictions.jsonl", help="逐筆預測 JSONL 輸出路徑")
    parser.add_argument("--error-json", type=Path, default=WORKSPACE_ROOT / "model_evaluation_errors.json", help="分類錯誤案例 JSON 輸出路徑")
    parser.add_argument("--error-csv", type=Path, default=WORKSPACE_ROOT / "model_evaluation_errors.csv", help="分類錯誤案例 CSV 輸出路徑")
    parser.add_argument("--progress-every", type=int, default=25, help="每完成 N 筆顯示一次進度")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必須大於 0")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens 必須大於 0")
    if args.progress_every <= 0:
        parser.error("--progress-every 必須大於 0")
    if not args.dataset.is_file():
        parser.error(f"找不到驗證資料：{args.dataset}")

    try:
        records = _load_records(args.dataset, args.limit)
        print(f"載入 {len(records)} 筆驗證樣本：{args.dataset}")
        torch, model, tokenizer, model_info = _load_model(args)
        result_records = []
        total = len(records)
        for index, record in enumerate(records, 1):
            raw_prediction = _generate_prediction(
                torch,
                model,
                tokenizer,
                record["prompt_messages"],
                args.max_new_tokens,
            )
            prediction = parse_completion(raw_prediction, record["local_count"])
            result_records.append({
                "sample": index,
                "source_line": record["source_line"],
                "input_text": "\n".join(
                    str(message.get("content", ""))
                    for message in record["prompt_messages"]
                    if message.get("role") == "user"
                ),
                "raw_prediction": raw_prediction,
                "prediction": prediction,
                "reference": record["reference"],
            })
            if index % args.progress_every == 0 or index == total:
                print(f"評估進度：{index}/{total}")

        titles = [
            chapter["title"]
            for record in result_records
            for side in ("prediction", "reference")
            for chapter in record[side]["chapters"]
        ]
        scorer = SentenceTitleScorer(args.embedding_model, args.embedding_device)
        scorer.fit(titles)
        metrics = calculate_metrics(result_records, cosine_similarity=scorer.cosine)
        error_report = build_error_buckets(result_records, scorer.cosine)
        report = {
            **model_info,
            "requested_model": str(args.model),
            "dataset": str(args.dataset),
            "max_new_tokens": args.max_new_tokens,
            "embedding_model": args.embedding_model,
            "evaluation_sample_count": len(result_records),
            "metrics": metrics,
            "error_buckets": {
                "counts": error_report["counts"],
                "omitted_due_to_limit": error_report["omitted_due_to_limit"],
            },
        }
        for output_path in (args.report, args.predictions, args.error_json, args.error_csv):
            output_path.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with args.predictions.open("w", encoding="utf-8") as prediction_file:
            for record in result_records:
                prediction_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        args.error_json.write_text(
            json.dumps(error_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with args.error_csv.open("w", encoding="utf-8-sig", newline="") as error_file:
            columns = (
                "category", "sample", "source_line", "input", "raw_prediction",
                "prediction", "reference", "details",
            )
            writer = csv.DictWriter(error_file, fieldnames=columns)
            writer.writeheader()
            for category, examples in error_report["buckets"].items():
                for example in examples:
                    writer.writerow({
                        "category": category,
                        "sample": example["sample"],
                        "source_line": example["source_line"],
                        "input": example["input"],
                        "raw_prediction": example["raw_prediction"],
                        "prediction": json.dumps(example["prediction"], ensure_ascii=False),
                        "reference": json.dumps(example["reference"], ensure_ascii=False),
                        "details": json.dumps(example["details"], ensure_ascii=False),
                    })

        print("\n評估結果")
        for label, boundary in metrics["boundary"].items():
            tolerance = "exact" if boundary["tolerance_lines"] == 0 else f"±{boundary['tolerance_lines']} 行"
            print(f"章節位置 {tolerance} Precision / Recall / F1：{boundary['precision']:.4f} / {boundary['recall']:.4f} / {boundary['f1']:.4f}")
        print(f"標題 cosine（exact / ±2）：{metrics['titles']['exact']['mean_cosine_similarity']:.4f} / {metrics['titles']['within_plus_minus_2']['mean_cosine_similarity']:.4f}")
        print(f"標題字串相似度（exact / ±2）：{metrics['titles']['exact']['mean_string_similarity']:.4f} / {metrics['titles']['within_plus_minus_2']['mean_string_similarity']:.4f}")
        print(f"整筆完全符合率：{metrics['sample_exact_match']:.4f}")
        print(f"有／無章節分類混淆矩陣：{metrics['classification']['confusion_matrix']}")
        print(
            "有章節 Precision / Recall："
            f"{metrics['classification']['has_chapter']['precision']:.4f} / "
            f"{metrics['classification']['has_chapter']['recall']:.4f}"
        )
        print(
            "None Precision / Recall："
            f"{metrics['classification']['none']['precision']:.4f} / "
            f"{metrics['classification']['none']['recall']:.4f}"
        )
        positive = metrics["positive_samples_only"]
        print(
            "正樣本位置命中率（exact / ±1 / ±2）："
            f"{positive['exact']['sample_boundary_hit_rate']:.4f} / "
            f"{positive['plus_minus_1']['sample_boundary_hit_rate']:.4f} / "
            f"{positive['plus_minus_2']['sample_boundary_hit_rate']:.4f}"
        )
        print(f"輸出格式有效率：{metrics['valid_response_rate']:.4f}")
        print(f"錯誤案例分類數：{error_report['counts']}")
        print(f"摘要：{args.report}")
        print(f"逐筆結果：{args.predictions}")
        print(f"錯誤案例：{args.error_json} / {args.error_csv}")
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"評估失敗：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
