"""
Isolated backend worker for real SLM chapter inference.
Loads heavy ML dependencies ONLY when executed in the background subprocess with use_mock=False.
"""

import gc
import json
import os
import sys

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


def task_real_inference_worker(payload, emit_cb, cancel_event):
    """🚀 工作站五：真實 SLM 模型推論與字幕章節還原管線"""
    if not isinstance(payload, dict):
        emit_cb("ERROR", tr("無效的推論參數配置！"))
        sys.exit(1)

    raw_text = payload.get("raw_text", "")
    model_path = str(payload.get("model_path", "")).strip(' "\'')
    base_override = core_utils.clean_model_ref(payload.get("base_model_override", ""))
    quant_mode = payload.get("quantization", "4-bit (QLoRA - 最省 VRAM)")
    precision_mode = payload.get("precision", "bfloat16")
    window_size = payload.get("window_size", 60)
    stride = payload.get("stride", 15)
    min_interval = payload.get("min_interval", 10)

    if not raw_text.strip():
        emit_cb("ERROR", tr("未提供任何字幕文字！"))
        sys.exit(1)
    if not model_path:
        emit_cb("ERROR", tr("未指定微調權重目錄！"))
        sys.exit(1)

    # 先驗證並解析字幕，避免花時間載入大模型後才發現字幕無效
    emit_cb("LOG", tr("正在解析原始字幕文字..."))
    subtitles = core_utils.parse_raw_subtitles_text(raw_text)
    if not subtitles:
        emit_cb("ERROR", tr("無法從輸入中解析出任何有效字幕或時間戳記！"))
        sys.exit(1)

    resolved_dir, is_adapter = _resolve_model_directory(model_path)
    if not resolved_dir:
        emit_cb("ERROR", tr("在指定目錄下找不到有效的 LoRA 權重 (adapter_config.json) 或 HF 模型 (config.json)：\n{path}").format(path=model_path))
        sys.exit(1)

    base_model_id = base_override if (is_adapter and base_override) else resolved_dir
    if is_adapter and not base_override:
        try:
            with open(os.path.join(resolved_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
                adapter_cfg = json.load(f)
            base_model_id = str(adapter_cfg.get("base_model_name_or_path", "")).strip()
        except Exception as e:
            emit_cb("ERROR", tr("讀取 adapter_config.json 失敗：{err}").format(err=str(e)))
            sys.exit(1)

        if not base_model_id:
            emit_cb("ERROR", tr("adapter_config.json 內缺少基礎模型路徑，請於介面填寫「基礎模型覆寫」。"))
            sys.exit(1)

    if is_adapter and not core_utils.is_hub_repo_id(base_model_id) and not os.path.exists(base_model_id):
        emit_cb("ERROR", tr("找不到基礎模型本機路徑，請於介面填寫有效的「基礎模型覆寫」：\n{path}").format(path=base_model_id))
        sys.exit(1)

    try:
        emit_cb("LOG", tr("正在初始化推論運算環境..."))
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if is_adapter:
            from peft import PeftModel
        BitsAndBytesConfig = None
        if ("4-bit" in quant_mode or "8-bit" in quant_mode) and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
    except ImportError as e:
        emit_cb("ERROR", tr("缺少推論相依函式庫！\n請執行：pip install torch transformers peft accelerate bitsandbytes\n詳細錯誤：{err}").format(err=str(e)))
        sys.exit(1)

    model = None
    tokenizer = None
    try:
        has_gpu = torch.cuda.is_available()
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
            compute_dtype = torch.bfloat16 if precision_mode == "bfloat16" else torch.float16
            if compute_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                compute_dtype = torch.float16
                emit_cb("LOG", tr("⚠️ 目前的顯示卡不支援硬體 bfloat16，推論已自動降級為 float16。"))
            device_map = {"": 0} if torch.cuda.device_count() == 1 else "auto"
        else:
            if os.name != "nt" and os.path.exists("/dev/kfd") and not hip_version:
                emit_cb("LOG", tr("⚠️ 偵測到 AMD GPU 裝置節點，但目前 PyTorch 不含 ROCm/HIP 支援；請以 ROCm 專用安裝設定重裝 PyTorch。"))
            emit_cb("LOG", tr("⚠️ 未偵測到 GPU 加速器，將自動降級使用 CPU float32 推論（速度較慢）。"))
            compute_dtype = torch.float32
            device_map = "cpu"

        bnb_config = None
        if has_gpu and BitsAndBytesConfig is not None:
            if "4-bit" in quant_mode:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype
                )
            elif "8-bit" in quant_mode:
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)

        if cancel_event.is_set():
            emit_cb("STOPPED", tr("推論作業已由使用者安全中斷。"))
            sys.exit(0)
        emit_cb("PROGRESS", {"step": 0, "total": 0, "msg": tr("正在載入模型權重：{name}").format(name=os.path.basename(resolved_dir) or resolved_dir)})
        tok_source = resolved_dir if os.path.isfile(os.path.join(resolved_dir, "tokenizer_config.json")) else base_model_id
        tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
        core_utils.resolve_pad_token(tokenizer)

        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map=device_map,
            trust_remote_code=True
        )
        if is_adapter:
            model = PeftModel.from_pretrained(model, resolved_dir)
        model.eval()

        chunks = core_utils.slice_subtitles_for_inference(subtitles, window_size, stride)
        total_chunks = len(chunks)
        all_predicted_chapters = []

        for idx, chunk in enumerate(chunks):
            if cancel_event.is_set():
                break

            emit_cb("PROGRESS", {"step": idx + 1, "total": total_chunks, "msg": tr("模型推論中：視窗 {curr}/{total}").format(curr=idx + 1, total=total_chunks)})
            messages = [
                {"role": "system", "content": core_utils.CHAPTER_SYSTEM_PROMPT},
                {"role": "user", "content": chunk["user_prompt"]}
            ]

            if getattr(tokenizer, "chat_template", None):
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
            else:
                prompt_text = f"{core_utils.CHAPTER_SYSTEM_PROMPT}\n\n{chunk['user_prompt']}\n"
                inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

            eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids
                )

            gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
            model_output = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            mapped_chaps = core_utils.map_predictions_to_timestamps(
                model_output, subtitles, chunk["window_offset"], local_count=chunk["local_count"]
            )
            all_predicted_chapters.extend(mapped_chaps)

        if cancel_event.is_set():
            emit_cb("STOPPED", tr("推論作業已由使用者安全中斷。"))
            sys.exit(0)

        emit_cb("LOG", tr("執行 YouTube 規範防禦與重疊聚類..."))
        final_text, final_clusters = core_utils.sanitize_and_cluster_chapters(all_predicted_chapters, min_interval)

        emit_cb("INFERENCE_RESULT", {"text": final_text, "count": len(final_clusters)})
        emit_cb("DONE", tr("推論完成，共產出 {count} 個章節。").format(count=len(final_clusters)))

    except Exception as e:
        import traceback
        emit_cb("ERROR", tr("推論過程中發生錯誤：{err}\n{tb}").format(err=str(e), tb=traceback.format_exc()))
        sys.exit(1)
    finally:
        model = None
        tokenizer = None
        gc.collect()
        try:
            if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
                sys.modules["torch"].cuda.empty_cache()
        except Exception:
            pass
