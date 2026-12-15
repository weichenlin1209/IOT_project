"""
Isolated backend worker for SLM Fine-Tuning.
Loads heavy ML dependencies ONLY when executed in the background subprocess.
"""

import json
import math
import os
import re
import inspect
import shutil
import sys
import time
from . import core_utils
from .i18n import tr

_TRAIN_RUN_DIR_RE = re.compile(r"^(\d{8}_\d{6})_train(?:_.*)?$")


def token_length_distribution(lengths, max_seq_len):
    """Summarize token lengths using nearest-rank P99 and truncation counts."""
    clean_lengths = []
    for value in lengths:
        if value is None or isinstance(value, bool):
            continue
        try:
            length = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if length >= 0:
            clean_lengths.append(length)

    clean_lengths.sort()
    sample_count = len(clean_lengths)
    over_limit_count = sum(length > max_seq_len for length in clean_lengths)
    p99_index = max(0, math.ceil(sample_count * 0.99) - 1) if sample_count else None
    return {
        "sample_count": sample_count,
        "p99": clean_lengths[p99_index] if p99_index is not None else 0,
        "max": clean_lengths[-1] if clean_lengths else 0,
        "over_limit_count": over_limit_count,
        "over_limit_rate": over_limit_count / sample_count if sample_count else 0.0,
    }


def _encoded_token_count(encoded):
    """Count input tokens from either a token sequence or BatchEncoding."""
    input_ids = encoded.get("input_ids") if hasattr(encoded, "get") else encoded
    if input_ids is None:
        return 0

    shape = getattr(input_ids, "shape", None)
    if shape:
        return int(shape[-1])

    if isinstance(input_ids, (list, tuple)) and input_ids:
        first = input_ids[0]
        if isinstance(first, (list, tuple)):
            return len(first)
    try:
        return len(input_ids)
    except TypeError:
        return 0


def inspect_dataset_token_lengths(dataset, tokenizer, max_seq_len):
    """Measure chat-template token lengths per split without mutating samples."""
    report = {}
    for split_name, split_data in dataset.items():
        lengths = []
        over_limit_indices = []
        for sample_index, sample in enumerate(split_data, 1):
            messages = sample.get("messages") if isinstance(sample, dict) else None
            if not isinstance(messages, list):
                lengths.append(0)
            else:
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
                lengths.append(_encoded_token_count(encoded))
            if lengths[-1] > max_seq_len:
                # Keep indices one-based for readable diagnostics and reports.
                over_limit_indices.append(sample_index)

        split_report = token_length_distribution(lengths, max_seq_len)
        split_report["over_limit_indices"] = over_limit_indices
        report[split_name] = split_report
    return report


def exclude_overlength_examples(dataset, report):
    """Remove reported one-based sample indices from each mutable dataset split."""
    excluded = {}
    for split_name, split_report in report.items():
        if split_name not in dataset:
            split_report.pop("over_limit_indices", None)
            continue

        split_data = dataset[split_name]
        raw_indices = split_report.pop("over_limit_indices", [])
        excluded_indices = sorted({
            int(index)
            for index in raw_indices
            if isinstance(index, int)
            and not isinstance(index, bool)
            and 1 <= index <= len(split_data)
        })
        excluded_zero_based = {index - 1 for index in excluded_indices}
        kept_indices = [
            index for index in range(len(split_data))
            if index not in excluded_zero_based
        ]

        if hasattr(split_data, "select"):
            dataset[split_name] = split_data.select(kept_indices)
        else:
            dataset[split_name] = [split_data[index] for index in kept_indices]
        excluded[split_name] = {
            "count": len(excluded_indices),
            "indices": excluded_indices,
        }
    return excluded


def checkpoint_strategy_args(has_validation, eval_strategy_key="eval_strategy"):
    """Build aligned step-based save/eval arguments across Transformers versions."""
    enabled = bool(has_validation)
    args = {
        eval_strategy_key: "steps" if enabled else "no",
        "save_strategy": "steps",
        "save_steps": 1000,
        "load_best_model_at_end": enabled,
    }
    if enabled:
        args.update({
            "eval_steps": 1000,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        })
    return args


def validate_resume_checkpoint(checkpoint_path):
    """Validate that a LoRA checkpoint contains all state required to resume."""
    path = os.path.abspath(os.fspath(checkpoint_path))
    if not os.path.isdir(path):
        raise ValueError(f"Checkpoint directory not found: {path}")

    required_files = (
        "trainer_state.json",
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
    )
    for filename in required_files:
        if not os.path.isfile(os.path.join(path, filename)):
            raise ValueError(f"Incomplete checkpoint; missing {filename}: {path}")

    try:
        with open(os.path.join(path, "trainer_state.json"), "r", encoding="utf-8") as state_file:
            trainer_state = json.load(state_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid trainer_state.json: {path}") from error

    if not isinstance(trainer_state, dict):
        raise ValueError(f"Invalid trainer_state.json: {path}")
    try:
        global_step = int(trainer_state["global_step"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"trainer_state.json has no valid global_step: {path}") from error
    if global_step < 0:
        raise ValueError(f"trainer_state.json has an invalid global_step: {path}")

    return {"path": path, "global_step": global_step}


def find_latest_resume_checkpoint(output_dir):
    """Return the highest-step complete checkpoint, ignoring incomplete folders."""
    root = os.fspath(output_dir)
    if not os.path.isdir(root):
        return None

    candidates = []
    for entry in os.listdir(root):
        match = re.fullmatch(r"checkpoint-(\d+)", entry)
        if match:
            candidates.append((int(match.group(1)), os.path.join(root, entry)))

    for _step, checkpoint_path in sorted(candidates, reverse=True):
        try:
            return validate_resume_checkpoint(checkpoint_path)
        except ValueError:
            continue
    return None


def archive_training_cycle(out_dir, source_dir, checkpoint_type="final_model", keep_latest=10, cycle_dir=""):
    """封存單次訓練的階段性結果與對應參數至 training_history/，並僅保留最新 keep_latest 輪。"""
    history_root = os.path.join(core_utils.clean_path(out_dir), "training_history")
    created_here = not bool(cycle_dir)
    target_cycle_dir = cycle_dir
    if created_here:
        dummy_run_id, target_cycle_dir = core_utils.prepare_timestamped_dir(
            history_root, "train", label=checkpoint_type
        )
    else:
        os.makedirs(target_cycle_dir, exist_ok=True)

    copied_any = False
    try:
        for fname in ("trainer_state.json", "training_params.json", "adapter_config.json"):
            src_file = os.path.join(source_dir, fname)
            if os.path.isfile(src_file):
                core_utils.safe_copy_file(src_file, os.path.join(target_cycle_dir, fname))
                copied_any = True
        if not copied_any:
            if created_here:
                shutil.rmtree(target_cycle_dir, ignore_errors=True)
            return cycle_dir
        core_utils.prune_timestamped_dirs(history_root, _TRAIN_RUN_DIR_RE, keep_latest=keep_latest)
        return target_cycle_dir
    except BaseException:
        if created_here:
            shutil.rmtree(target_cycle_dir, ignore_errors=True)
        raise


def _build_training_params(payload, model_id, dataset_dir, quant_mode, compute_dtype, optimizer_name, use_grad_chk, max_seq_len, has_val, checkpoint_type):
    dataset_summary = {}
    summary_path = os.path.join(os.path.dirname(os.path.normpath(dataset_dir)), "dataset_summary.json")
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as sf:
                loaded_sum = json.load(sf)
            if isinstance(loaded_sum, dict):
                dataset_summary = loaded_sum
        except Exception:
            pass

    return {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint_type": checkpoint_type,
        "model_id": model_id,
        "dataset_dir": dataset_dir,
        "quantization": quant_mode,
        "precision": str(compute_dtype).replace("torch.", ""),
        "optimizer": optimizer_name,
        "gradient_checkpointing": use_grad_chk,
        "learning_rate": payload.get("learning_rate", 2e-4),
        "epochs": payload.get("epochs", 3),
        "batch_size": payload.get("batch_size", 2),
        "grad_accum": payload.get("grad_accum", 4),
        "max_seq_len": max_seq_len,
        "lora_r": payload.get("lora_r", 16),
        "lora_alpha": payload.get("lora_alpha", 32),
        "lora_dropout": payload.get("lora_dropout", 0.05),
        "has_val": bool(has_val),
        "dataset_summary": dataset_summary,
    }


def task_training_worker(payload, emit_cb, cancel_event):
    """🚀 工作站四：動態建構 SLM 微調管線 (完全隔離之背景子處理程序)"""
    if not isinstance(payload, dict):
        emit_cb("ERROR", tr("無效的訓練參數配置！"))
        sys.exit(1)

    try:
        emit_cb("PROGRESS", {"step": 0, "total": 0, "msg": tr("正在初始化深度學習環境...")})
        emit_cb("LOG", tr("正在初始化深度學習環境 (這可能需要數秒鐘)..."))
        import torch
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
    has_cuda = torch.cuda.is_available()
    optimizer_name = payload.get("optimizer", "paged_adamw_8bit")
    if not has_cuda:
        if "4-bit" in quant_mode or "8-bit" in quant_mode or optimizer_name == "paged_adamw_8bit":
            emit_cb("ERROR", tr("未偵測到可用之 CUDA GPU，無法執行 4-bit/8-bit 量化或 8-bit 優化器訓練。\n請確認已安裝 CUDA 版 PyTorch，或改用 None 全精度搭配 adamw_torch。"))
            sys.exit(1)
        emit_cb("LOG", tr("⚠️ 未偵測到 CUDA GPU，自動降級為 CPU float32 訓練（速度極慢，僅建議測試流程）。"))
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
        abort_if_cancelled()
        emit_cb("PROGRESS", {"step": 0, "total": 0, "msg": tr("正在下載/載入基礎模型與 Tokenizer...")})
        emit_cb("LOG", tr("正在載入 Tokenizer 與基礎模型權重：{model} ...").format(model=model_id))
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        core_utils.resolve_pad_token(tokenizer)

        if not getattr(tokenizer, "chat_template", None):
            emit_cb("ERROR", tr("選用的模型缺少對話範本 (chat_template)，請改用 Instruct 版本模型。"))
            sys.exit(1)
        tokenizer.padding_side = "right"
            
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map=({"": 0} if torch.cuda.device_count() == 1 else "auto") if has_cuda else "cpu",
            trust_remote_code=True
        )
        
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
        
        # 3. 載入資料集
        emit_cb("PROGRESS", {"step": 0, "total": 0, "msg": tr("正在載入與前處理訓練資料集...")})
        emit_cb("LOG", tr("正在載入與映射資料集..."))
        has_val = _has_nonempty_line(val_file)
        data_files = {"train": train_file}
        if has_val:
            data_files["val"] = val_file
        else:
            emit_cb("LOG", tr("⚠️ 偵測到 val.jsonl 為空（可能僅有單部影片），本次訓練將略過驗證集評估。"))
        dataset = load_dataset("json", data_files=data_files)

        max_seq_len = payload.get("max_seq_len", 1024)
        active_cycle_dir = ""
        base_training_params = {}
        
        # 4. 自訂即時通訊與中斷攔截 Callback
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
                    
                epoch_val = round(state.epoch or 0, 2)
                loss_val = round(loss, 4)
                emit_cb("TRAIN_STEP", {
                    "step": state.global_step,
                    "total_steps": state.max_steps,
                    "epoch": epoch_val,
                    "loss": loss_val,
                    "lr": lr,
                    "vram_used": round(vram_used, 2),
                    "vram_total": round(vram_total, 2)
                })
                emit_cb("PROGRESS", {
                    "step": state.global_step,
                    "total": state.max_steps,
                    "msg": tr("訓練中 Ep {ep} | Loss {loss}").format(ep=epoch_val, loss=loss_val),
                })

            def on_step_end(self, args, state, control, **kwargs):
                if cancel_event.is_set():
                    control.should_training_stop = True

            def on_save(self, args, state, control, **kwargs):
                nonlocal active_cycle_dir
                ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
                if not os.path.isdir(ckpt_dir):
                    return
                state_file = os.path.join(ckpt_dir, "trainer_state.json")
                if not os.path.isfile(state_file):
                    state.save_to_json(state_file)
                staged_params = {
                    **base_training_params,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "checkpoint_type": "epoch_checkpoint",
                    "global_step": int(state.global_step),
                    "epoch": round(float(state.epoch or 0.0), 2),
                }
                core_utils.safe_write_bytes(
                    os.path.join(ckpt_dir, "training_params.json"),
                    json.dumps(staged_params, ensure_ascii=False, indent=2).encode("utf-8"),
                )
                active_cycle_dir = archive_training_cycle(
                    out_dir, ckpt_dir, checkpoint_type="cycle",
                    keep_latest=10, cycle_dir=active_cycle_dir,
                )

        # 5. 動態訓練參數與套件版本相容適配
        ta_params = inspect.signature(TrainingArguments).parameters
        sft_params = inspect.signature(SFTTrainer).parameters
        eval_strategy_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

        num_workers = int(payload.get("dataloader_workers", 0 if os.name == "nt" else 4))
        if os.name == "nt" and num_workers > 0:
            num_workers = 0
            emit_cb("LOG", tr("⚠️ Windows 環境下啟用多執行緒 DataLoader 容易觸發處理程序複製死結，已自動強制鎖定為 0。"))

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

                if "prompt" in dataset["train"].column_names and "completion" in dataset["train"].column_names:
                    args_kwargs["completion_only_loss"] = True
                    emit_cb("LOG", tr("⚙️ 已啟用 Prompt Loss Masking（僅針對章節答案計算訓練損失）。"))
            else:
                emit_cb("LOG", tr("⚠️ 警告：目前 trl 版本不支援 SFTConfig.completion_only_loss，將針對完整對話計算損失，建議執行 pip install -U trl 升級。"))

            training_args = SFTConfig(**args_kwargs)
        else:
            training_args = TrainingArguments(**args_kwargs)

        base_training_params = _build_training_params(
            payload, model_id, dataset_dir, quant_mode, compute_dtype,
            optimizer_name, use_grad_chk, max_seq_len, ("val" in dataset), "epoch_checkpoint",
        )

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

        trainer = SFTTrainer(**trainer_kwargs)

        abort_if_cancelled()
        emit_cb("PROGRESS", {"step": 0, "total": 0, "msg": tr("模型準備就緒，開始微調訓練...")})
        emit_cb("LOG", tr("🚀 模型準備就緒，開始進行微調訓練..."))
        trainer.train()

        # 6. 事務性共用保存輔助函式與退場
        def atomic_save_model(target_dir, checkpoint_type):
            nonlocal active_cycle_dir
            tmp_dir = f"{target_dir}_tmp"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            os.makedirs(tmp_dir, exist_ok=True)
            trainer.save_model(tmp_dir)
            trainer.state.save_to_json(os.path.join(tmp_dir, "trainer_state.json"))

            training_params = {
                **base_training_params,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "checkpoint_type": checkpoint_type,
                "has_val": ("val" in dataset),
            }
            core_utils.safe_write_bytes(
                os.path.join(tmp_dir, "training_params.json"),
                json.dumps(training_params, ensure_ascii=False, indent=2).encode("utf-8"),
            )

            shutil.rmtree(target_dir, ignore_errors=True)
            os.replace(tmp_dir, target_dir)
            active_cycle_dir = archive_training_cycle(
                out_dir, target_dir, checkpoint_type=checkpoint_type,
                keep_latest=10, cycle_dir=active_cycle_dir,
            )

        if cancel_event.is_set():
            interrupted_path = os.path.join(out_dir, "interrupted_checkpoint")
            atomic_save_model(interrupted_path, "interrupted_checkpoint")
            emit_cb("STOPPED", tr("訓練已由使用者安全中斷。進度權重已保存至：\n{path}").format(path=interrupted_path))
            sys.exit(0)
        else:
            final_path = os.path.join(out_dir, "final_model")
            atomic_save_model(final_path, "final_model")
            emit_cb("DONE", tr("🎉 微調訓練順利完成！模型已匯出至：\n{path}").format(path=final_path))

    except Exception as e:
        import traceback
        emit_cb("ERROR", tr("訓練過程中發生崩潰：{err}\n{tb}").format(err=str(e), tb=traceback.format_exc()))
        sys.exit(1)
