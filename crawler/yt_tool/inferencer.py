"""
Isolated backend worker for real SLM chapter inference.
Loads heavy ML dependencies ONLY when executed in the background subprocess with use_mock=False.
"""

import gc
import json
import os
import sys
import time
from traceback import format_exc

from . import core_utils
from .i18n import tr


def _resolve_model_directory(model_path):
    """智慧解析權重路徑：支援 direct Adapter / Checkpoints 根目錄 / 完整 HF 模型 / Hub ID"""
    model_path = core_utils.clean_model_ref(model_path)
    if not model_path:
        return "", False
    if core_utils.is_hub_repo_id(model_path) and not os.path.exists(model_path):
        return model_path, False

    if not os.path.exists(model_path):
        return "", False

    if os.path.isfile(os.path.join(model_path, "adapter_config.json")):
        return model_path, True
    if os.path.isfile(os.path.join(model_path, "config.json")):
        return model_path, False

    for sub_name in ("final_model", "interrupted_checkpoint"):
        candidate = os.path.join(model_path, sub_name)
        if os.path.isfile(os.path.join(candidate, "adapter_config.json")):
            return candidate, True
        if os.path.isfile(os.path.join(candidate, "config.json")):
            return candidate, False

    return "", False


def load_inference_session(
    model_path,
    base_model_override="",
    quantization="4-bit (QLoRA - 最省 VRAM)",
    precision="bfloat16",
    log_cb=None,
):
    """載入一次推論模型與 Tokenizer，供 Tab 5 與批次評測共用 (DRY)。"""
    resolved_dir, is_adapter = _resolve_model_directory(model_path)
    if not resolved_dir:
        raise RuntimeError(
            tr("找不到有效的模型目錄或 Hugging Face ID：{path}").format(path=model_path)
        )

    base_model_id = core_utils.clean_model_ref(base_model_override)
    adapter_cfg = {}
    if is_adapter:
        adapter_cfg_path = os.path.join(resolved_dir, "adapter_config.json")
        try:
            with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                loaded_cfg = json.load(f)
            if isinstance(loaded_cfg, dict):
                adapter_cfg = loaded_cfg
        except Exception as err:
            if not base_model_id:
                raise RuntimeError(
                    tr("讀取 adapter_config.json 失敗：{err}").format(err=str(err))
                ) from err
        if not base_model_id:
            base_model_id = core_utils.clean_model_ref(adapter_cfg.get("base_model_name_or_path", ""))

    training_params = {}
    if os.path.isdir(resolved_dir):
        tp_path = os.path.join(resolved_dir, "training_params.json")
        if os.path.isfile(tp_path):
            try:
                with open(tp_path, "r", encoding="utf-8") as f:
                    loaded_tp = json.load(f)
                if isinstance(loaded_tp, dict):
                    training_params = loaded_tp
            except Exception:
                pass

    if is_adapter and not base_model_id:
        raise RuntimeError(tr("Adapter 缺少 base_model_name_or_path，請手動填寫基礎模型覆寫路徑。"))

    base_target = base_model_id if is_adapter else resolved_dir
    if not core_utils.is_hub_repo_id(base_target) and not os.path.exists(base_target):
        raise RuntimeError(tr("找不到基礎模型路徑：{path}").format(path=base_target))

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            tr("缺少推論相依套件 (torch / transformers)：{err}").format(err=str(err))
        ) from err

    quant_mode = str(quantization or "")
    has_cuda = torch.cuda.is_available()
    bnb_config = None

    if not has_cuda:
        if "4-bit" in quant_mode or "8-bit" in quant_mode:
            raise RuntimeError(
                tr("未偵測到可用之 CUDA GPU，無法以 4-bit/8-bit 量化推論；若需 CPU 測試請改用「None (16-bit 全精度)」。")
            )
        compute_dtype = torch.float32
        device_map = "cpu"
        if log_cb:
            log_cb(tr("⚠️ 未偵測到 CUDA GPU，改用 CPU float32 推論。"))
    else:
        compute_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
        if compute_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            compute_dtype = torch.float16
            if log_cb:
                log_cb(tr("⚠️ 顯示卡不支援 bfloat16，自動降級為 float16。"))
        device_map = {"": 0} if torch.cuda.device_count() == 1 else "auto"

        if "4-bit" in quant_mode or "8-bit" in quant_mode:
            from transformers import BitsAndBytesConfig

            if "4-bit" in quant_mode:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            else:
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    tok_source = (
        resolved_dir
        if (is_adapter and os.path.isfile(os.path.join(resolved_dir, "tokenizer_config.json")))
        else base_target
    )
    if log_cb:
        log_cb(tr("正在載入推論模型與 Tokenizer：{target}").format(target=base_target))

    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    core_utils.resolve_pad_token(tokenizer)
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError(tr("選用的模型缺少對話範本 (chat_template)，請改用 Instruct 版本模型。"))

    model = AutoModelForCausalLM.from_pretrained(
        base_target,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    if is_adapter:
        try:
            from peft import PeftModel
        except ImportError as err:
            raise RuntimeError(tr("缺少 peft 套件，無法載入 LoRA Adapter：{err}").format(err=str(err))) from err
        if log_cb:
            log_cb(tr("正在掛載 LoRA Adapter：{path}").format(path=resolved_dir))
        model = PeftModel.from_pretrained(model, resolved_dir)

    model.eval()

    eos_ids = []
    for candidate in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(candidate, (list, tuple)):
            for item in candidate:
                if isinstance(item, int) and item not in eos_ids:
                    eos_ids.append(item)
        elif isinstance(candidate, int) and candidate not in eos_ids:
            eos_ids.append(candidate)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "torch": torch,
        "eos_ids": eos_ids or None,
        "resolved_dir": resolved_dir,
        "base_target": base_target,
        "is_adapter": is_adapter,
        "adapter_config": adapter_cfg,
        "training_params": training_params,
    }


def infer_subtitles(
    session,
    subtitles,
    window_size=60,
    stride=15,
    min_interval=10,
    cancel_event=None,
    progress_cb=None,
):
    """對已解析字幕執行滑動視窗推論並聚類成 YouTube 章節。"""
    model = session["model"]
    tokenizer = session["tokenizer"]
    torch_mod = session["torch"]
    eos_ids = session.get("eos_ids")
    model_device = getattr(model, "device", None) or next(model.parameters()).device

    chunks = core_utils.slice_subtitles_for_inference(subtitles, window_size, stride)
    total_chunks = len(chunks)
    all_predicted_chapters = []
    raw_windows = []
    cancelled = False
    t_start = time.perf_counter()

    for idx, chunk in enumerate(chunks):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        if progress_cb:
            progress_cb(idx + 1, total_chunks)

        messages = [
            {"role": "system", "content": core_utils.CHAPTER_SYSTEM_PROMPT},
            {"role": "user", "content": chunk["user_prompt"]},
        ]
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if isinstance(encoded, dict) or hasattr(encoded, "keys"):
            inputs = {k: v.to(model_device) if hasattr(v, "to") else v for k, v in encoded.items()}
        else:
            input_ids = encoded.to(model_device)
            inputs = {"input_ids": input_ids, "attention_mask": torch_mod.ones_like(input_ids)}

        input_len = inputs["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": 256,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if eos_ids is not None:
            gen_kwargs["eos_token_id"] = eos_ids

        with torch_mod.inference_mode():
            outputs = model.generate(**inputs, **gen_kwargs)

        gen_ids = outputs[0][input_len:]
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        raw_windows.append({"local_count": chunk["local_count"], "raw_output": decoded})

        mapped_chaps = core_utils.map_predictions_to_timestamps(
            decoded,
            subtitles,
            chunk["window_offset"],
            local_count=chunk["local_count"],
        )
        all_predicted_chapters.extend(mapped_chaps)

    elapsed = time.perf_counter() - t_start
    if cancelled:
        return {
            "text": "",
            "clusters": [],
            "raw_windows": raw_windows,
            "elapsed_sec": elapsed,
            "cancelled": True,
        }

    final_text, final_clusters = core_utils.sanitize_and_cluster_chapters(all_predicted_chapters, min_interval)
    return {
        "text": final_text,
        "clusters": final_clusters,
        "raw_windows": raw_windows,
        "elapsed_sec": elapsed,
        "cancelled": False,
    }


def close_inference_session(session):
    """釋放模型資源與 CUDA 快取。"""
    if not isinstance(session, dict):
        return
    torch_mod = session.get("torch")
    session.pop("model", None)
    session.pop("tokenizer", None)
    gc.collect()
    if torch_mod is not None and torch_mod.cuda.is_available():
        try:
            torch_mod.cuda.empty_cache()
        except Exception:
            pass


def task_real_inference_worker(payload, emit_cb, cancel_event):
    """Tab 5 背景子程序推論入口：直接複用共用推論核心。"""
    if not isinstance(payload, dict):
        emit_cb("ERROR", tr("無效的推論參數配置！"))
        sys.exit(1)

    raw_text = str(payload.get("raw_text", "") or "")
    if not raw_text.strip():
        emit_cb("ERROR", tr("未提供任何字幕文字！"))
        sys.exit(1)

    emit_cb("LOG", tr("正在解析原始字幕文字..."))
    subtitles = core_utils.parse_raw_subtitles_text(raw_text)
    if not subtitles:
        emit_cb("ERROR", tr("無法從輸入中解析出任何有效字幕或時間戳記！"))
        sys.exit(1)

    session = None
    try:
        if cancel_event is not None and cancel_event.is_set():
            emit_cb("STOPPED", tr("推論作業已由使用者安全中斷。"))
            sys.exit(0)

        session = load_inference_session(
            model_path=payload.get("model_path", ""),
            base_model_override=payload.get("base_model_override", ""),
            quantization=payload.get("quantization", "4-bit (QLoRA - 最省 VRAM)"),
            precision=payload.get("precision", "bfloat16"),
            log_cb=lambda msg: emit_cb("LOG", msg),
        )
        res = infer_subtitles(
            session=session,
            subtitles=subtitles,
            window_size=int(payload.get("window_size", 60)),
            stride=int(payload.get("stride", 15)),
            min_interval=int(payload.get("min_interval", 10)),
            cancel_event=cancel_event,
            progress_cb=lambda curr, total: emit_cb(
                "PROGRESS",
                {"step": curr, "total": total, "msg": tr("推論中：視窗 {curr}/{total}").format(curr=curr, total=total)},
            ),
        )
        if res["cancelled"]:
            emit_cb("STOPPED", tr("推論作業已由使用者安全中斷。"))
            sys.exit(0)

        emit_cb("INFERENCE_RESULT", {"text": res["text"], "count": len(res["clusters"])})
        emit_cb("DONE", tr("推論完成，共產出 {count} 個章節。").format(count=len(res["clusters"])))
    except Exception as err:
        emit_cb("LOG", f"[Exception Traceback]\n{format_exc()}")
        emit_cb("ERROR", str(err))
        sys.exit(1)
    finally:
        close_inference_session(session)
