# YouTube 語意資料採集與 SLM 訓練工具

桌面應用程式提供 YouTube 影片採集、字幕整理、訓練資料建構、LoRA 微調、章節推論與 evaluation。本文面向開發者，說明本機啟動、資料流程、worker 架構與測試方式。

## Quick Start

### Windows

需求：Python 3.10 以上，在專案根目錄執行：

```bat
crawler\setup_env.bat
crawler\run.bat
```

`setup_env.bat` 建立根目錄的 `venv/` 並安裝套件；`run.bat` 啟動 `main.py`。目前 Windows 安裝腳本使用一般套件需求／CUDA wheel 設定，不提供 Windows ROCm 後端。

### Linux：AMD Radeon RX 9060 XT（gfx1200）

需求：主機已安裝相容的 ROCm 10.2 驅動，且目前使用者可存取 `/dev/kfd`。環境腳本安裝 Python 套件，不會安裝系統層級驅動。在專案根目錄執行：

```bash
./crawler/setup_env.sh --rocm
source venv/bin/activate
python main.py
```

此路徑使用 ROCm 10.2 專用 PyTorch，對應 `crawler/requirements-rocm-gfx1200.txt`。請勿在這個環境改用 CUDA 版 PyTorch。

### Linux：NVIDIA 或 CPU

```bash
# NVIDIA CUDA
./crawler/setup_env.sh --cuda

# CPU-only
./crawler/setup_env.sh --cpu

source venv/bin/activate
python main.py
```

Linux 安裝腳本也支援自動偵測後端：`./crawler/setup_env.sh`。GPU 訓練會透過 PyTorch 的 `torch.cuda` API 偵測 CUDA／ROCm。CPU 訓練須選擇不量化模式與 `adamw_torch`；4-bit／8-bit 量化和 `paged_adamw_8bit` 需要 GPU。

## 開發環境與專案結構

```text
IOT/
├── main.py                         # 桌面應用程式入口
├── crawler/
│   ├── application.py              # GUI 組裝、子程序任務派發、採集與資料集 worker
│   ├── evaluate.py                 # evaluation／stats／plot／summarize CLI 與 worker 入口
│   ├── yt_tool/
│   │   ├── core_utils.py           # 字幕解析、資料切塊、章節映射與共用工具
│   │   ├── trainer.py              # SFT／LoRA 訓練 worker
│   │   ├── inferencer.py           # 模型載入與章節推論
│   │   ├── eval/                   # 評估指標、資料統計、報表與圖表
│   │   └── ui/tabs/                # GUI 各功能頁面
│   ├── tests/                      # unittest 測試
│   ├── data/                       # 執行期設定、佇列、資料集與模型
│   ├── setup_env.sh                # Linux ROCm／CUDA／CPU 環境建立
│   ├── setup_env.bat               # Windows 環境建立
│   └── requirements*.txt           # 共用與硬體後端套件需求
└── venv/                           # 專案 Python 虛擬環境
```

`crawler/data/` 是執行期資料目錄並由 Git 忽略；不要將設定、Cookie、模型權重或採集資料提交至版本庫。Worker 子程序由 `crawler.application` 派發，不應直接執行舊版 `ChapterSlm.py`。

## 訓練資料流程

桌面應用的訓練資料流程分成三個階段：

1. **採集**：Crawler worker 從 `current_queue.json` 讀取影片，依時長、直播狀態、章節數與字幕語言等條件篩選。合格影片的章節與字幕寫入 `crawler/data/YTDownload/Datasets_Raw/`，狀態寫入 `crawl_history.json`。
2. **切塊**：資料集頁面的「步驟一」掃描 Raw JSON，以 `window_size`、`stride`、正負樣本比例及 noise filter 呼叫 `slice_video_to_chunks()`。每部影片輸出 `video_chunks/<video_id>.jsonl`，狀態登記於 `dataset_state.json`（例如 `STAGED` 或 `EMPTY`）。已有有效切塊的影片會略過。
3. **編譯**：資料集頁面的「步驟二」依影片 ID 洗牌並切分 Train／Validation，輸出到 `active_session/train.jsonl` 與 `active_session/val.jsonl`，並產生 `dataset_summary.json`。全量模式使用 `STAGED` 與 `TRAINED` 影片；增量模式混入部分舊影片做經驗回放。切分以影片為單位，避免同一影片同時進入 Train 和 Validation；只有一部影片時全部用於 Train，Validation 留空。

主要資料路徑：

```text
crawler/data/YTDownload/Datasets_Raw/<channel>/<title>_<video_id>.json
crawler/data/YTDownload/Datasets_Processed/dataset_state.json
crawler/data/YTDownload/Datasets_Processed/video_chunks/<video_id>.jsonl
crawler/data/YTDownload/Datasets_Processed/active_session/{train,val}.jsonl
crawler/data/YTDownload/Datasets_Processed/dataset_summary.json
```

**實作注意：**目前編譯 worker 會在產生 Train／Validation JSONL 時，將 Train split 的影片狀態更新為 `TRAINED`；此狀態更新發生於模型訓練開始之前。

## 模型訓練流程

訓練頁面將設定打包為 `TRAINING_TASK`，由 `crawler.application` 送到 `task_training_worker()`：

1. 驗證模型、輸出目錄與 `active_session` 的 JSONL；Train 必須非空，Validation 可以是空檔。
2. 偵測 GPU 與精度。ROCm/HIP PyTorch 也透過 `torch.cuda` 介面回報 GPU；支援 BF16 時優先用 BF16，否則降為 FP16。CPU 僅支援未量化搭配 `adamw_torch`。
3. 載入 tokenizer 與 base model，確認有 `chat_template`；套用 4-bit／8-bit 量化（若選用）、LoRA（`all-linear`）及可選的 gradient checkpointing。
4. 使用版本相容的 `SFTConfig`／`TrainingArguments` 與 `SFTTrainer`。若 TRL 支援 `completion_only_loss`，會轉換 `messages` 為 prompt/completion，並只對 completion 計算 loss。
5. 依 epoch 執行 evaluation／checkpoint。訓練 callback 回報 loss、learning rate、VRAM 和進度；訓練期間優雅取消時保存 `interrupted_checkpoint`。模型／資料載入期間取消則停止載入，不會產生新的權重。
6. 完成後原子化輸出 `final_model/`，並將 `trainer_state.json`、`training_params.json`、adapter 設定封存到 `training_history/`（保留最近 10 輪）。

訓練頁面的主要設定包含 base model、本機輸出路徑、量化與精度、optimizer、learning rate、epochs、batch size、gradient accumulation、最大序列長度及 LoRA Rank／Alpha／Dropout。

## Evaluation、推論與報表

- **語意分段與推論終端**：讀取有時間碼的 SRT／WebVTT／字幕 TXT，依視窗切分後載入 LoRA 或 Hub 模型推論；模型輸出映射回字幕時間，再整理為 YouTube 章節格式。
- **事後評測與視覺化**：GUI evaluation 頁面支援測試集、訓練資料重疊排除、baseline 對照及資料／訓練圖表。命令列也可從專案根目錄執行：

  ```bash
  ./venv/bin/python -m crawler.evaluate eval \
    --test crawler/data/Datasets_Raw_TEST \
    --model "latest=mods_model/final_model" \
    --train-state crawler/data/YTDownload/Datasets_Processed/dataset_state.json \
    --skip-leaked
  ```

  輸出預設寫入 `crawler/data/eval_reports/`，包含逐筆預測、`eval_report.json`、`eval_summary.csv`、案例研究與圖表。
- **evaluation 子命令**：`stats` 產生資料／訓練摘要，`plot` 重繪既有預測，`summarize` 彙整歷次評估與訓練結果。執行 `./venv/bin/python -m crawler.evaluate --help` 檢視 CLI 參數。

## 背景工作與除錯

`application.py` 會將採集、切塊、編譯、訓練、推論與 evaluation 路由到背景子程序。子程序透過 NDJSON 傳回 `PROGRESS`、`LOG`、`DONE`、`ERROR` 與 `STOPPED` 事件；長時間工作使用合作式取消訊號。錯誤日誌中的 traceback 應與事件內容一起保留，方便定位故障階段。

環境設定檔位於 `crawler/data/yt_tool_config.json`。主要狀態檔包括 `current_queue.json`、`crawl_history.json`、`channel_history.json` 與 `dataset_state.json`。首次啟動會建立執行期目錄；舊版 `YTDownload` 路徑會由設定遷移邏輯處理。

## 開發與測試

測試位於 `crawler/tests/`，測試程式直接匯入 `yt_tool`，因此請從 `crawler/` 目錄執行。

Linux：

```bash
cd crawler
../venv/bin/python -m unittest discover -s tests -v
```

Windows PowerShell：

```powershell
cd crawler
..\venv\Scripts\python.exe -m unittest discover -s tests -v
```

UI 相關開發需安裝 PySide6；模型／訓練 worker 的完整測試需對應 PyTorch、Transformers、PEFT、TRL、Datasets、Accelerate 與 bitsandbytes 後端。一般單元測試使用 mock，不需要重新下載基礎模型。

## 套件與硬體後端

- `requirements.txt`：桌面介面、採集、模型訓練／推論與 evaluation 的共用依賴。
- `requirements-rocm-gfx1200.txt`：AMD RX 9060 XT／gfx1200，ROCm 10.2 PyTorch。
- `requirements-cuda.txt`：NVIDIA CUDA 12.8 PyTorch。
- `setup_env.sh`：先安裝選定的 PyTorch 後端，再安裝共用依賴，避免將 ROCm 環境覆蓋成 CUDA wheel。
- `setup_env.bat`：Windows 虛擬環境與套件安裝；`run.bat` 啟動桌面程式。

專案根目錄的 `web/` 是獨立的 FastAPI／llama.cpp 服務，請參閱 `web/README.md`；它不屬於此桌面應用程式的 Python worker 流程。
