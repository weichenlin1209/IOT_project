"""
Isolated backend worker for SLM Fine-Tuning.
Loads heavy ML dependencies ONLY when executed in the background subprocess.
"""

import os
import inspect
import json
import math
import shutil
import sys
from collections.abc import Mapping
from . import core_utils
from .i18n import tr


def token_length_distribution(lengths, max_seq_len):
    """Summarize untruncated sequence lengths using nearest-rank percentiles."""
    values = sorted(int(length) for length in lengths)
    if not values:
        return {
            "sample_count": 0,
            "p50": 0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
            "max_seq_length": int(max_seq_len),
            "over_limit_count": 0,
            "over_limit_rate": 0.0,
        }

    def percentile(percent):
        index = max(0, math.ceil(percent * len(values)) - 1)
        return values[index]

    over_limit = sum(length > max_seq_len for length in values)
    return {
        "sample_count": len(values),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": values[-1],
        "max_seq_length": int(max_seq_len),
        "over_limit_count": over_limit,
        "over_limit_rate": over_limit / len(values),
    }


def checkpoint_strategy_args(has_validation, eval_strategy_key="eval_strategy"):
    """Build step-based save/eval settings with a best-checkpoint contract."""
    settings = {
        eval_strategy_key: "steps" if has_validation else "no",
        "save_strategy": "steps",
        "save_steps": 1000,
        "load_best_model_at_end": bool(has_validation),
    }
    if has_validation:
        settings.update({
            "eval_steps": 1000,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        })
    return settings


def validate_resume_checkpoint(checkpoint_path):
    """Validate and describe a complete Trainer checkpoint for resuming."""
    checkpoint_path = os.path.abspath(
        os.path.expanduser(os.path.expandvars(str(checkpoint_path or "").strip()))
    )
    if not os.path.isdir(checkpoint_path):
        raise ValueError(f"Checkpoint 資料夾不存在：{checkpoint_path}")

    required_files = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
    missing_files = [
        name for name in required_files
        if not os.path.isfile(os.path.join(checkpoint_path, name))
    ]
    if missing_files:
        raise ValueError(
            "這不是可續訓的完整 checkpoint，缺少："
            + ", ".join(missing_files)
        )

    has_rng_state = any(
        name == "rng_state.pth"
        or (name.startswith("rng_state_") and name.endswith(".pth"))
        for name in os.listdir(checkpoint_path)
    )
    if not has_rng_state:
        raise ValueError("Checkpoint 缺少 RNG 狀態檔，無法完整恢復訓練狀態。")

    has_model_weights = any(
        os.path.isfile(os.path.join(checkpoint_path, name))
        for name in (
            "adapter_model.safetensors",
            "adapter_model.bin",
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
    )
    if not has_model_weights:
        raise ValueError("Checkpoint 缺少模型或 LoRA 權重檔。")

    try:
        with open(os.path.join(checkpoint_path, "trainer_state.json"), "r", encoding="utf-8") as f:
            trainer_state = json.load(f)
        global_step = int(trainer_state["global_step"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Checkpoint 的 trainer_state.json 無效：{exc}") from exc

    if global_step < 0:
        raise ValueError("Checkpoint 的 global_step 不可小於 0。")
    return {"path": checkpoint_path, "global_step": global_step}


def find_latest_resume_checkpoint(output_dir):
    """Return the numerically latest valid checkpoint in an output directory."""
    if not output_dir or not os.path.isdir(output_dir):
        return None

    candidates = []
    try:
        entries = os.scandir(output_dir)
    except OSError:
        return None
    with entries:
        for entry in entries:
            if not entry.is_dir():
                continue
            prefix = "checkpoint-"
            if not entry.name.startswith(prefix):
                continue
            suffix = entry.name[len(prefix):]
            if suffix.isdigit():
                candidates.append((int(suffix), entry.path))

    for _, checkpoint_path in sorted(candidates, reverse=True):
        try:
            return validate_resume_checkpoint(checkpoint_path)
        except ValueError:
            continue
    return None


def chat_template_token_length(tokenizer, messages):
    """Return the number of token IDs, not the number of BatchEncoding keys."""
    tokenized = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    if isinstance(tokenized, Mapping):
        if "input_ids" not in tokenized:
            raise ValueError("Tokenizer 的 chat template 輸出缺少 input_ids")
        token_ids = tokenized["input_ids"]
    else:
        token_ids = tokenized

    if hasattr(token_ids, "shape"):
        return int(token_ids.shape[-1])
    if token_ids and isinstance(token_ids[0], (list, tuple)):
        if len(token_ids) != 1:
            raise ValueError("單筆對話 tokenization 回傳了多筆 input_ids")
        token_ids = token_ids[0]
    return len(token_ids)


def inspect_dataset_token_lengths(dataset, tokenizer, max_seq_len, emit_cb=None):
    """Inspect full conversational token lengths without modifying the dataset.

    Samples longer than ``max_seq_len`` are reported with their 1-based split
    indices so the caller can exclude them before SFTTrainer truncates them.
    """
    reports = {}
    for split_name in ("train", "val"):
        if split_name not in dataset:
            continue
        lengths = []
        over_limit_indices = []
        split = dataset[split_name]
        for index, example in enumerate(split, 1):
            messages = example.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{split_name} split 第 {index} 筆缺少 messages，無法檢查 token 長度")
            if messages[-1].get("role") != "assistant":
                raise ValueError(f"{split_name} split 第 {index} 筆末尾不是 assistant 答案")
            token_length = chat_template_token_length(tokenizer, messages)
            lengths.append(token_length)
            if token_length > max_seq_len:
                over_limit_indices.append(index)
            if emit_cb and index % 5000 == 0:
                emit_cb("LOG", tr("🔎 Token 長度檢查：{split} {count} 筆... ").format(
                    split=split_name, count=index
                ))
        reports[split_name] = token_length_distribution(lengths, max_seq_len)
        reports[split_name]["over_limit_indices"] = over_limit_indices
    return reports


def exclude_overlength_examples(dataset, token_length_report):
    """Remove reported overlength rows from the in-memory Hugging Face dataset."""
    excluded = {}
    for split_name, stats in token_length_report.items():
        indices = stats.pop("over_limit_indices", [])
        if not indices:
            continue
        excluded[split_name] = {"count": len(indices), "indices": indices}
        excluded_zero_based = {index - 1 for index in indices}
        split = dataset[split_name]
        keep_indices = [
            index for index in range(len(split))
            if index not in excluded_zero_based
        ]
        dataset[split_name] = split.select(keep_indices)
    return excluded


def _write_training_record(path, record):
    """Atomically persist the effective settings and preflight findings."""
    core_utils.safe_write_bytes(
        path,
        (json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n").encode("utf-8"),
    )


def task_training_worker(payload, emit_cb, cancel_event):
    """🚀 工作站四：動態建構 SLM 微調管線 (完全隔離之背景子處理程序)"""
    training_record = None
    training_record_path = None
    if not isinstance(payload, dict):
        emit_cb("ERROR", tr("無效的訓練參數配置！"))
        sys.exit(1)

    try:
        emit_cb("LOG", tr("正在初始化深度學習環境 (這可能需要數秒鐘)..."))
        import torch
        from packaging.version import Version
        from transformers import __version__ as transformers_version
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, TrainerCallback
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from datasets import load_dataset
        from trl import SFTTrainer
        
        # 依據 Payload 動態載入量化套件
        quant_mode = payload.get("quantization", "")
        BitsAndBytesConfig = None
        if "4-bit" in quant_mode or "8-bit" in quant_mode:
            from transformers import BitsAndBytesConfig
            
    except ImportError as e:
        emit_cb("ERROR", tr("缺少深度學習相依函式庫！\n請開啟終端機執行：pip install torch transformers peft accelerate datasets trl bitsandbytes\n詳細錯誤：{err}").format(err=str(e)))
        sys.exit(1)

    model_id = payload.get("model_id", "")
    out_dir = payload.get("output_dir", "")
    dataset_dir = payload.get("dataset_dir", "")
    resume_checkpoint = str(payload.get("resume_from_checkpoint") or "").strip()
    resume_info = None
    
    if not model_id or not out_dir or not dataset_dir:
        emit_cb("ERROR", tr("模型路徑或資料集路徑缺失！"))
        sys.exit(1)

    train_file = os.path.join(dataset_dir, "train.jsonl")
    val_file = os.path.join(dataset_dir, "val.jsonl")
    if not os.path.exists(train_file) or not os.path.exists(val_file):
        emit_cb("ERROR", tr("找不到編譯好的訓練集或驗證集 (train.jsonl / val.jsonl)！\n請先至分頁 3 執行「編譯訓練集」。"))
        sys.exit(1)

    def _has_nonempty_line(file_path):
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            return False
        with open(file_path, "r", encoding="utf-8") as f:
            return any(ln.strip() for ln in f)

    if not _has_nonempty_line(train_file):
        emit_cb("ERROR", tr("訓練集檔案 (train.jsonl) 內容為空，無法開始微調！"))
        sys.exit(1)

    # 1. 動態解析硬體與精度配置
    has_gpu = torch.cuda.is_available()
    optimizer_name = payload.get("optimizer", "paged_adamw_8bit")
    hip_version = getattr(torch.version, "hip", None)
    if has_gpu:
        backend_name = "ROCm/HIP" if hip_version else "CUDA"
        device_names = ", ".join(
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        )
        emit_cb("LOG", tr("🖥️ GPU 加速已啟用：{backend} ({devices})").format(
            backend=backend_name, devices=device_names
        ))
    elif os.name != "nt" and os.path.exists("/dev/kfd") and not hip_version:
        emit_cb("LOG", tr("⚠️ 偵測到 AMD GPU 裝置節點，但目前 PyTorch 不含 ROCm/HIP 支援；請以 ROCm 專用安裝設定重裝 PyTorch。"))

    if not has_gpu:
        if "4-bit" in quant_mode or "8-bit" in quant_mode or optimizer_name == "paged_adamw_8bit":
            emit_cb("ERROR", tr("未偵測到可用的 GPU 加速器，無法執行 4-bit/8-bit 量化或 8-bit 優化器訓練。\n請確認已安裝與顯示卡相符的 CUDA/ROCm 版 PyTorch，或改用 None 全精度搭配 adamw_torch。"))
            sys.exit(1)
        emit_cb("LOG", tr("⚠️ 未偵測到 GPU 加速器，自動降級為 CPU float32 訓練（速度極慢，僅建議測試流程）。"))
        compute_dtype = torch.float32
    else:
        compute_dtype = torch.bfloat16 if payload.get("precision", "bfloat16") == "bfloat16" else torch.float16
        if compute_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            compute_dtype = torch.float16
            emit_cb("LOG", tr("⚠️ 目前的顯示卡不支援硬體 bfloat16，已自動降級為 float16 以防止閃退。"))
    
    bnb_config = None
    if "4-bit" in quant_mode:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype
        )
        emit_cb("LOG", tr("⚙️ 已啟用 4-bit QLoRA 量化架構。"))
    elif "8-bit" in quant_mode:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        emit_cb("LOG", tr("⚙️ 已啟用 8-bit 量化架構。"))
    else:
        emit_cb("LOG", tr("⚙️ 警告：未使用量化，將以 {dtype} 全精度載入，可能佔用大量 VRAM。").format(dtype=payload.get("precision", "")))

    def abort_if_cancelled():
        if cancel_event.is_set():
            emit_cb("STOPPED", tr("訓練已於載入階段安全中斷（未覆蓋既有權重）。"))
            sys.exit(0)

    try:
        if resume_checkpoint:
            resume_info = validate_resume_checkpoint(resume_checkpoint)
            resume_checkpoint = resume_info["path"]
            emit_cb("LOG", tr(
                "⏯️ 將從 checkpoint 第 {step} 步繼續：{path}"
            ).format(step=resume_info["global_step"], path=resume_checkpoint))

        abort_if_cancelled()
        emit_cb("LOG", tr("正在載入 Tokenizer 與基礎模型權重：{model} ...").format(model=model_id))
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        core_utils.resolve_pad_token(tokenizer)

        if not getattr(tokenizer, "chat_template", None):
            emit_cb("ERROR", tr("選用的模型缺少對話範本 (chat_template)，請改用 Instruct 版本模型。"))
            sys.exit(1)
        tokenizer.padding_side = "right"

        max_seq_len = int(payload.get("max_seq_len", 1024))
        if max_seq_len <= 0:
            emit_cb("ERROR", tr("max_seq_length 必須大於 0。"))
            sys.exit(1)

        emit_cb("LOG", tr("正在檢查訓練集與驗證集的 Token 長度分佈，並排除超長樣本..."))
        has_val = _has_nonempty_line(val_file)
        data_files = {"train": train_file}
        if has_val:
            data_files["val"] = val_file
        else:
            emit_cb("LOG", tr("⚠️ 偵測到 val.jsonl 為空，本次無法進行驗證或最佳 checkpoint 選擇。"))
        dataset = load_dataset("json", data_files=data_files)
        token_length_report = inspect_dataset_token_lengths(
            dataset, tokenizer, max_seq_len, emit_cb=emit_cb
        )
        excluded_overlength_samples = exclude_overlength_examples(
            dataset, token_length_report
        )
        for split_name, stats in token_length_report.items():
            over_limit_indices = excluded_overlength_samples.get(split_name, {}).get(
                "indices", []
            )
            if not over_limit_indices:
                continue
            emit_cb("LOG", tr(
                "🧹 {split} 已排除 {count} 筆超過 max_seq_length={limit} 的樣本；"
                "JSONL 行號：{indices}"
            ).format(
                split=split_name,
                count=len(over_limit_indices),
                limit=max_seq_len,
                indices=", ".join(map(str, over_limit_indices)),
            ))

        if "train" not in dataset or len(dataset["train"]) == 0:
            emit_cb("ERROR", tr("排除超長樣本後，訓練集沒有剩餘資料，無法開始訓練。"))
            sys.exit(1)
        if "val" in dataset and len(dataset["val"]) == 0:
            del dataset["val"]
            emit_cb("LOG", tr("⚠️ 排除超長樣本後驗證集為空，本次停用驗證與最佳 checkpoint 選擇。"))
        has_val = "val" in dataset

        for split_name, stats in token_length_report.items():
            emit_cb("LOG", tr(
                "📏 {split} Token 長度：N={count}, P99={p99}, Max={maximum}, "
                "超過 max_seq_length={limit}：{over} ({rate:.2%})"
            ).format(
                split=split_name,
                count=stats["sample_count"],
                p99=stats["p99"],
                maximum=stats["max"],
                limit=max_seq_len,
                over=stats["over_limit_count"],
                rate=stats["over_limit_rate"],
            ))

        training_record_path = os.path.join(out_dir, "training_config.json")
        checkpoint_settings = checkpoint_strategy_args(has_val)
        training_record = {
            "status": "preflight_passed",
            "model_id": model_id,
            "dataset_dir": dataset_dir,
            "resume_from_checkpoint": resume_checkpoint or None,
            "resume_global_step": resume_info["global_step"] if resume_info else 0,
            "token_length_preflight": token_length_report,
            "excluded_overlength_samples": excluded_overlength_samples,
            "settings": {
                "epochs": payload.get("epochs", 3),
                "per_device_train_batch_size": payload.get("batch_size", 2),
                "gradient_accumulation_steps": payload.get("grad_accum", 4),
                "learning_rate": payload.get("learning_rate", 2e-4),
                "max_seq_length": max_seq_len,
                "precision": str(compute_dtype).replace("torch.", ""),
                "quantization": quant_mode or "None",
                "optimizer": optimizer_name,
                "lora_r": payload.get("lora_r", 16),
                "lora_alpha": payload.get("lora_alpha", 32),
                "lora_dropout": payload.get("lora_dropout", 0.05),
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.03,
                "max_grad_norm": 0.3,
                "eval_strategy": checkpoint_settings.get("eval_strategy", "no"),
                "eval_steps": checkpoint_settings.get("eval_steps"),
                "save_strategy": checkpoint_settings["save_strategy"],
                "save_steps": checkpoint_settings["save_steps"],
                "load_best_model_at_end": has_val,
                "metric_for_best_model": "eval_loss" if has_val else None,
            },
        }
        os.makedirs(out_dir, exist_ok=True)
        _write_training_record(training_record_path, training_record)

        model_load_kwargs = {
            "quantization_config": bnb_config,
            "device_map": ({"": 0} if torch.cuda.device_count() == 1 else "auto") if has_gpu else "cpu",
            "trust_remote_code": True,
        }
        # Transformers 4.57+ renamed torch_dtype to dtype. Use the current
        # argument there so a model config declaring BF16 cannot override FP16.
        dtype_arg = "dtype" if Version(transformers_version) >= Version("4.57.0") else "torch_dtype"
        model_load_kwargs[dtype_arg] = compute_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_load_kwargs)
        
        use_grad_chk = bool(payload.get("gradient_checkpointing", True))
        grad_chk_kwargs = {"use_reentrant": False}
        if bnb_config is not None:
            prep_kwargs = {"use_gradient_checkpointing": use_grad_chk}
            if use_grad_chk and "gradient_checkpointing_kwargs" in inspect.signature(prepare_model_for_kbit_training).parameters:
                prep_kwargs["gradient_checkpointing_kwargs"] = grad_chk_kwargs
            model = prepare_model_for_kbit_training(model, **prep_kwargs)
        elif use_grad_chk:
            model.enable_input_require_grads()

        if use_grad_chk:
            model.config.use_cache = False
            if "gradient_checkpointing_kwargs" in inspect.signature(model.gradient_checkpointing_enable).parameters:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=grad_chk_kwargs)
            else:
                model.gradient_checkpointing_enable()
            emit_cb("LOG", tr("⚙️ 梯度檢查點 (Gradient Checkpointing) 已啟用，VRAM 安全性提升。"))

        # 2. 動態建構 LoRA 拓撲
        peft_config = LoraConfig(
            r=payload.get("lora_r", 16),
            lora_alpha=payload.get("lora_alpha", 32),
            lora_dropout=payload.get("lora_dropout", 0.05),
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, peft_config)

        # 3. 自訂即時通訊與中斷攔截 Callback
        class QtProgressCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs is None: return
                if "loss" not in logs:
                    if "eval_loss" in logs:
                        emit_cb("LOG", tr("📊 驗證集評估 Loss: {loss}").format(loss=round(logs["eval_loss"], 4)))
                    return
                loss = logs["loss"]
                lr = logs.get("learning_rate", 0.0)
                
                vram_used = 0.0
                vram_total = 16.0
                if torch.cuda.is_available():
                    vram_used = torch.cuda.memory_allocated() / (1024**3)
                    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    
                emit_cb("TRAIN_STEP", {
                    "step": state.global_step,
                    "total_steps": state.max_steps,
                    "epoch": round(state.epoch or 0, 2),
                    "loss": round(loss, 4),
                    "lr": lr,
                    "vram_used": round(vram_used, 2),
                    "vram_total": round(vram_total, 2)
                })

            def on_step_end(self, args, state, control, **kwargs):
                if cancel_event.is_set():
                    control.should_training_stop = True

        # 4. 動態訓練參數與套件版本相容適配
        ta_params = inspect.signature(TrainingArguments).parameters
        sft_params = inspect.signature(SFTTrainer).parameters
        num_workers = int(payload.get("dataloader_workers", 0 if os.name == "nt" else 4))
        if os.name == "nt" and num_workers > 0:
            num_workers = 0
            emit_cb("LOG", tr("⚠️ Windows 環境下啟用多執行緒 DataLoader 容易觸發處理程序複製死結，已自動強制鎖定為 0。"))
        elif hip_version and num_workers > 0:
            num_workers = 0
            emit_cb("LOG", tr("⚠️ ROCm 模式將 DataLoader 子程序數強制設為 0，避免 HIP/GPU 資源在 Worker 結束後殘留。"))

        emit_cb("LOG", tr(
            "訓練參數摘要：Epochs={epochs}, Batch Size={batch_size}, Grad Accum={grad_accum}, "
            "Max Seq Len={max_seq_len}, Precision={precision}, Quantization={quantization}, "
            "Learning Rate={learning_rate}, DataLoader Workers={workers}"
        ).format(
            epochs=payload.get("epochs", 3),
            batch_size=payload.get("batch_size", 2),
            grad_accum=payload.get("grad_accum", 4),
            max_seq_len=payload.get("max_seq_len", 1024),
            precision=str(compute_dtype).replace("torch.", ""),
            quantization=quant_mode or "None",
            learning_rate=payload.get("learning_rate", 2e-4),
            workers=num_workers,
        ))

        args_kwargs = {
            "output_dir": out_dir,
            "per_device_train_batch_size": payload.get("batch_size", 2),
            "gradient_accumulation_steps": payload.get("grad_accum", 4),
            "learning_rate": payload.get("learning_rate", 2e-4),
            "num_train_epochs": payload.get("epochs", 3),
            "optim": optimizer_name,
            "dataloader_num_workers": num_workers,
            "logging_steps": 1,
            "fp16": (compute_dtype == torch.float16),
            "bf16": (compute_dtype == torch.bfloat16),
            "max_grad_norm": 0.3,
            "lr_scheduler_type": "cosine",
            "report_to": "none",
            "gradient_checkpointing": use_grad_chk,
        }
        eval_strategy_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
        args_kwargs.update(checkpoint_strategy_args("val" in dataset, eval_strategy_key))

        if "warmup_ratio" in ta_params:
            args_kwargs["warmup_ratio"] = 0.03
        elif "warmup_steps" in ta_params:
            args_kwargs["warmup_steps"] = 0.03

        if "save_total_limit" in ta_params:
            args_kwargs["save_total_limit"] = 2
        if use_grad_chk and "gradient_checkpointing_kwargs" in ta_params:
            args_kwargs["gradient_checkpointing_kwargs"] = grad_chk_kwargs

        sft_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sft_params.values())
        use_sft_config = ("max_seq_length" not in sft_params) and (not sft_has_var_kw)

        if use_sft_config:
            from trl import SFTConfig
            sft_cfg_params = inspect.signature(SFTConfig).parameters
            if "max_length" in sft_cfg_params:
                args_kwargs["max_length"] = max_seq_len
            elif "max_seq_length" in sft_cfg_params:
                args_kwargs["max_seq_length"] = max_seq_len
            if "eval_strategy" in sft_cfg_params and "evaluation_strategy" in args_kwargs:
                args_kwargs["eval_strategy"] = args_kwargs.pop("evaluation_strategy")
            if "warmup_ratio" not in sft_cfg_params and "warmup_ratio" in args_kwargs:
                args_kwargs["warmup_steps"] = args_kwargs.pop("warmup_ratio")
            if "gradient_checkpointing_kwargs" not in sft_cfg_params:
                args_kwargs.pop("gradient_checkpointing_kwargs", None)

            if "completion_only_loss" in sft_cfg_params:
                if "messages" in dataset["train"].column_names:
                    def _is_valid_conv(example):
                        msgs = example.get("messages")
                        return (
                            isinstance(msgs, list)
                            and len(msgs) >= 2
                            and isinstance(msgs[-1], dict)
                            and msgs[-1].get("role") == "assistant"
                        )

                    def _to_prompt_completion(example):
                        msgs = example["messages"]
                        return {"prompt": msgs[:-1], "completion": [msgs[-1]]}

                    for split_name in list(dataset.keys()):
                        filtered_ds = dataset[split_name].filter(_is_valid_conv)
                        if len(filtered_ds) == 0:
                            if split_name == "train":
                                emit_cb("ERROR", tr("訓練集過濾後沒有任何有效對話樣本，無法開始微調！"))
                                sys.exit(1)
                            del dataset[split_name]
                            continue
                        dataset[split_name] = filtered_ds.map(_to_prompt_completion, remove_columns=["messages"])

                    if "val" not in dataset:
                        for eval_key in ("eval_strategy", "evaluation_strategy"):
                            if eval_key in args_kwargs:
                                args_kwargs[eval_key] = "no"
                        args_kwargs["load_best_model_at_end"] = False
                        args_kwargs.pop("eval_steps", None)
                        args_kwargs.pop("metric_for_best_model", None)
                        args_kwargs.pop("greater_is_better", None)

                if "prompt" in dataset["train"].column_names and "completion" in dataset["train"].column_names:
                    args_kwargs["completion_only_loss"] = True
                    emit_cb("LOG", tr("⚙️ 已啟用 Prompt Loss Masking（僅針對章節答案計算訓練損失）。"))
            else:
                emit_cb("LOG", tr("⚠️ 警告：目前 trl 版本不支援 SFTConfig.completion_only_loss，將針對完整對話計算損失，建議執行 pip install -U trl 升級。"))

            training_args = SFTConfig(**args_kwargs)
        else:
            training_args = TrainingArguments(**args_kwargs)

        training_record["settings"]["training_arguments"] = {
            key: str(value) if not isinstance(value, (str, int, float, bool, type(None), dict, list)) else value
            for key, value in args_kwargs.items()
        }
        training_record["settings"].update({
            "eval_strategy": args_kwargs.get("eval_strategy", args_kwargs.get("evaluation_strategy", "no")),
            "eval_steps": args_kwargs.get("eval_steps"),
            "save_strategy": args_kwargs.get("save_strategy"),
            "save_steps": args_kwargs.get("save_steps"),
            "load_best_model_at_end": args_kwargs.get("load_best_model_at_end", False),
            "metric_for_best_model": args_kwargs.get("metric_for_best_model"),
        })
        training_record["settings"]["completion_only_loss"] = bool(
            args_kwargs.get("completion_only_loss", False)
        )
        training_record["status"] = "running"
        _write_training_record(training_record_path, training_record)
        emit_cb("LOG", tr(
            "⚙️ Checkpoint 策略：eval/save 每 1000 steps；最佳模型依 eval_loss 選擇。"
            if training_args.load_best_model_at_end
            else "⚙️ Checkpoint 策略：每 1000 steps 儲存；目前沒有有效驗證集，無法選最佳模型。"
        ))

        trainer_kwargs = {
            "model": model,
            "train_dataset": dataset["train"],
            "eval_dataset": dataset.get("val", None),
            "args": training_args,
            "callbacks": [QtProgressCallback()],
        }
        if "processing_class" in sft_params:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer

        if not use_sft_config:
            trainer_kwargs["max_seq_length"] = max_seq_len

        if hip_version and compute_dtype == torch.float16 and "compute_loss_func" in sft_params:
            def _rocm_fp16_causal_loss(outputs, labels, num_items_in_batch=None):
                # TRL's fused LM-head backward can leave BF16 gradients in LoRA
                # parameters on ROCm. Use the regular causal-LM logits for the
                # loss; Accelerate's autocast wrapper returns FP32 logits.
                logits = outputs.logits[..., :-1, :].contiguous()
                shifted_labels = labels[..., 1:].contiguous().to(logits.device)
                loss_sum = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)).float(),
                    shifted_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                denominator = num_items_in_batch
                if denominator is None:
                    denominator = (shifted_labels != -100).sum()
                if not torch.is_tensor(denominator):
                    denominator = torch.tensor(denominator, device=loss_sum.device)
                return loss_sum / denominator.to(device=loss_sum.device, dtype=loss_sum.dtype).clamp(min=1)

            trainer_kwargs["compute_loss_func"] = _rocm_fp16_causal_loss
            emit_cb("LOG", tr("⚙️ ROCm FP16 使用標準 causal-LM loss，避免 fused LM head 的 BF16 反向梯度。"))

        trainer = SFTTrainer(**trainer_kwargs)

        # TRL casts quantized LoRA adapters to BF16 inside SFTTrainer.__init__.
        # Keep ROCm FP16 adapter parameters/gradients in FP32 so GradScaler
        # never receives BF16 gradients from this cast.
        converted_bf16_adapters = 0
        if hip_version and compute_dtype == torch.float16:
            for parameter in trainer.model.parameters():
                if parameter.requires_grad and parameter.dtype == torch.bfloat16:
                    parameter.data = parameter.data.to(torch.float32)
                    converted_bf16_adapters += 1
        if hip_version and compute_dtype == torch.float16:
            scaler = trainer.accelerator.scaler
            if scaler is not None:
                # The ROCm kernels used by this stack can overflow with the
                # CUDA GradScaler default of 65536 on BF16-derived gradients.
                trainer.accelerator.scaler = torch.amp.GradScaler(
                    "cuda", init_scale=1024.0, growth_interval=200
                )
                if getattr(trainer, "optimizer", None) is not None and hasattr(trainer.optimizer, "scaler"):
                    trainer.optimizer.scaler = trainer.accelerator.scaler
                emit_cb("LOG", tr("⚙️ ROCm FP16 GradScaler 初始 scale 已調低為 1024。"))

        trainable_dtypes = {}
        remaining_bf16_trainables = 0
        for parameter in trainer.model.parameters():
            if parameter.requires_grad:
                dtype_name = str(parameter.dtype).replace("torch.", "")
                trainable_dtypes[dtype_name] = trainable_dtypes.get(dtype_name, 0) + parameter.numel()
                if parameter.dtype == torch.bfloat16:
                    remaining_bf16_trainables += 1
        emit_cb("LOG", tr("可訓練參數 dtype：{dtypes}；ROCm FP16 模式 BF16 adapters→FP32：{count} 個張量").format(
            dtypes=trainable_dtypes,
            count=converted_bf16_adapters,
        ))
        if hip_version and compute_dtype == torch.float16 and remaining_bf16_trainables:
            raise RuntimeError(tr("ROCm FP16 訓練仍有 {count} 個 BF16 可訓練參數，已在開始訓練前停止。").format(
                count=remaining_bf16_trainables
            ))

        emit_cb("LOG", tr("AMP 設定：fp16={fp16}, bf16={bf16}, mixed_precision={mixed_precision}").format(
            fp16=training_args.fp16,
            bf16=training_args.bf16,
            mixed_precision=training_args.mixed_precision,
        ))

        abort_if_cancelled()
        emit_cb("LOG", tr("🚀 模型準備就緒，開始進行微調訓練..."))
        trainer.train(resume_from_checkpoint=resume_checkpoint or None)
        training_record["best_model_checkpoint"] = trainer.state.best_model_checkpoint
        training_record["best_eval_loss"] = trainer.state.best_metric
        if trainer.state.best_model_checkpoint:
            emit_cb("LOG", tr(
                "🏆 最佳 checkpoint：{path}；best eval_loss={loss}"
            ).format(
                path=trainer.state.best_model_checkpoint,
                loss=trainer.state.best_metric,
            ))

        # 6. 事務性共用保存輔助函式與退場
        def atomic_save_model(target_dir):
            tmp_dir = f"{target_dir}_tmp"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            os.makedirs(tmp_dir, exist_ok=True)
            trainer.save_model(tmp_dir)
            shutil.rmtree(target_dir, ignore_errors=True)
            os.replace(tmp_dir, target_dir)

        if cancel_event.is_set():
            interrupted_path = os.path.join(out_dir, "interrupted_checkpoint")
            atomic_save_model(interrupted_path)
            training_record["status"] = "interrupted"
            training_record["saved_model"] = interrupted_path
            _write_training_record(training_record_path, training_record)
            emit_cb("STOPPED", tr("訓練已由使用者安全中斷。進度權重已保存至：\n{path}").format(path=interrupted_path))
            sys.exit(0)
        else:
            final_path = os.path.join(out_dir, "final_model")
            atomic_save_model(final_path)
            training_record["status"] = "completed"
            training_record["saved_model"] = final_path
            _write_training_record(training_record_path, training_record)
            emit_cb("DONE", tr("🎉 微調訓練順利完成！模型已匯出至：\n{path}").format(path=final_path))

    except Exception as e:
        import traceback
        if training_record is not None and training_record_path:
            training_record["status"] = "failed"
            training_record["error"] = str(e)
            try:
                _write_training_record(training_record_path, training_record)
            except OSError:
                pass
        emit_cb("ERROR", tr("訓練過程中發生崩潰：{err}\n{tb}").format(err=str(e), tb=traceback.format_exc()))
        sys.exit(1)
