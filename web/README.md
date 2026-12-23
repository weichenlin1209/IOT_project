# YouTube 章節推論 Web 服務

獨立的字幕上傳與 YouTube 章節產生服務，部署於 x86_64 主機，使用 ROCm 10.2 與 llama.cpp HIP 後端。

## 快速開始：本機 Docker 測試

### 前置條件

- 64-bit Linux x86_64 主機，AMD GPU／主機驅動支援 ROCm 10.2 與 gfx1200。
- Docker Engine 與 Docker Compose Plugin；目前帳號可存取 Docker daemon。

Compose 會在本機建置 ROCm 10.2 llama.cpp HIP 推論服務和 FastAPI Web 服務。首次建置會下載約 8.8 GiB 的 ROCm 開發映像並編譯 llama.cpp，請預留磁碟空間與建置時間。

### 建置與啟動

從專案根目錄執行：

```bash
cd web
(cd models && sha256sum -c SHA256SUMS)
docker compose config
docker compose up -d --build
```

Web 只綁定 `127.0.0.1:8000`；推論服務只在 Compose 內部網路提供。打開 `http://127.0.0.1:8000`，上傳字幕檔或切換到「貼上字幕文字」，提供含時間碼的 SRT／WebVTT 內容，再確認進度與 YouTube 章節結果。

檢查服務健康狀態：

```bash
curl -fsS http://127.0.0.1:8000/health
docker compose ps
```

### 常用操作

```bash
# 查看服務日誌
docker compose logs -f web llama

# 停止服務，但保留映像與模型
docker compose down

# 再次啟動既有服務
docker compose up -d
```

修改 `.env` 中的模型檔名或推論服務參數後，讓 Compose 重新建立 llama 服務：

```bash
docker compose up -d --force-recreate llama
```

修改 Web 程式或前端檔案後，重新建置並建立 Web 容器：

```bash
docker compose up -d --build --force-recreate web
```

## 開發者指南

### 專案結構

```text
web/
├── app/
│   ├── app.py              # FastAPI 頁面與 HTTP API
│   ├── inference.py        # 字幕解析、滑動視窗、章節整理
│   ├── jobs.py             # 單工作佇列、進度事件與取消
│   ├── llama_client.py     # llama.cpp OpenAI-compatible API client
│   ├── templates/index.html
│   └── static/             # CSS、JavaScript、測試字幕
├── models/                 # 唯讀掛載的 GGUF 模型（Git 忽略）
├── scripts/convert_model.py
├── tests/
├── compose.yaml
├── Dockerfile.web
└── Dockerfile.llama
```

`app/inference.py` 是從桌面版推論邏輯複製並改寫的純 Python 模組；它不依賴 PySide6。Compose 以 HTTP 呼叫 llama.cpp，推論工作依字幕行數切成視窗，逐視窗回報進度，再把章節時間碼和標題合併。

### 本機測試

單元與 API 測試使用假模型 client，不會載入 GPU 模型：

```bash
cd web
../venv/bin/python -m unittest discover -s tests -v
../venv/bin/python -m compileall -q app tests scripts
```

測試涵蓋 SRT/WebVTT 解析、滑動視窗、時間碼映射、章節合併、檔案上傳與貼上文字、SSE 工作狀態及結果下載。完整 GPU 端到端測試則需啟動 Compose 服務並提交實際字幕內容。

### HTTP API

| 方法與路徑 | 用途 |
|---|---|
| `GET /` | Web 上傳與結果頁面 |
| `GET /health` | 檢查 Web 和 llama.cpp 健康狀態 |
| `POST /api/inference` | 以 `file` 或 `subtitle_text` 擇一輸入字幕，並建立推論工作；另可帶 `window_size`、`stride`、`min_interval` |
| `GET /api/jobs/{job_id}` | 查詢工作狀態 |
| `GET /api/jobs/{job_id}/events` | 以 Server-Sent Events 接收開始、進度、完成、失敗或取消事件 |
| `POST /api/jobs/{job_id}/cancel` | 中止推論工作 |
| `GET /api/jobs/{job_id}/result.txt` | 下載 YouTube 說明欄格式章節 |
| `GET /api/jobs/{job_id}/result.json` | 下載結構化章節結果 |

Web 服務同一時間只接受一個推論工作；上傳字幕不保存為歷史檔案，工作結束後會清除記憶體內的字幕內容。

### 前端與靜態檔案

- 頁面模板：`app/templates/index.html`
- 樣式：`app/static/app.css`
- 瀏覽器端檔案／貼上切換、SSE 與下載流程：`app/static/app.js`
- 測試字幕：`app/static/test.txt`，可透過 `http://127.0.0.1:8000/static/test.txt` 直接取用

文字貼上欄接受含時間碼的 SRT／WebVTT 文字；沒有時間碼時無法映射成 YouTube 章節。頁面上的「載入測試字幕」會讀取 `app/static/test.txt`，網址為 `http://127.0.0.1:8000/static/test.txt`。這是靜態公開資源，不要放入私密資料。

容器映像會在建置時複製整個 `app/` 目錄，前端或後端程式修改後需重建 `web` 服務。

## 模型管理

目前模型為 `model_120_30` LoRA Adapter 合併 Llama 3.2 3B 後轉成的 GGUF Q4_K_M，約 1.9 GiB。模型由 `web/models/` 唯讀掛載，不包進 Docker image，也不會自動下載；GGUF 檔案由 Git 忽略。SHA-256 位於 `models/SHA256SUMS`。

Compose 讀取的模型與服務參數放在 `web/.env`：

```dotenv
MODEL_FILE=<your-model-name>
LLAMA_CTX_SIZE=8192
LLAMA_THREADS=6
LLAMA_CPP_REF=master
```

`LLAMA_CTX_SIZE` 是模型上下文長度；調大會增加記憶體用量。網頁上的視窗大小是字幕行數，兩者不同。網頁推論設定預設為視窗 60 行、重疊 15 行、章節最小間隔 10 秒，每次上傳可各自調整。

### 重新轉換 LoRA 模型

模型轉換需要基礎模型、Adapter、`torch`、`transformers`、`peft`，以及 llama.cpp 的 `convert_hf_to_gguf.py` 和 `llama-quantize`。目前轉換器預設使用專案的 Llama 3.2 3B 與 `model_120_30`；其他來源可用參數指定：

```bash
./venv/bin/python web/scripts/convert_model.py \
  --base-model /path/to/base-model \
  --adapter /path/to/adapter \
  --llama-cpp /path/to/llama.cpp \
  --output web/models/my-model-q4.gguf \
  --quantization Q4_K_M
```

將新檔放入 `web/models/`，更新 `MODEL_FILE` 後重新建立 llama 容器。轉換會產生大型 F16 中間模型，請預留磁碟空間；也要保留並遵守基礎模型的授權文件。
