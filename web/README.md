# YouTube 章節推論 Web 服務

獨立的字幕上傳與 YouTube 章節產生服務，部署目標為目前的 x86_64 主機與 AMD Radeon RX 9060 XT（gfx1200），使用 ROCm 10.2 和 llama.cpp HIP 後端。Web 程式不匯入 PySide6，也不依賴桌面應用程式；必要的字幕解析、提示詞、滑動視窗與章節整理程式已複製到 `app/inference.py`。

## 模型

目前桌面設定使用 `model_120_30` LoRA Adapter，基礎模型為 Llama 3.2 3B。Pi 上使用 CPU 推論，因此部署模型採 **GGUF Q4_K_M**。預設模型檔名：

```text
web/models/chapter-q4_k_m.gguf
```

GGUF 是由基礎模型與 LoRA Adapter 合併、量化後的獨立模型。Compose 會將 `web/models/` 唯讀掛載至 llama.cpp 容器；權重不包進 Docker image，也不會透過程式自動下載。此目錄中的 `.gguf` 由 Git 忽略，部署時請保留在 `web/models/`。

本次產生的 Q4_K_M 檔案約 1.9 GiB，SHA-256 記錄在 `web/models/SHA256SUMS`。

### 在目前工作站準備模型

需要可讀取專案本機模型的工作站，以及 Python 環境中的 `torch`、`transformers`、`peft`。轉換會載入 3B 基礎模型並產生中間 F16 GGUF，請預留足夠的磁碟空間與記憶體。建議在 GPU 工作站轉換，不要在 Pi 上執行。

先取得 llama.cpp，安裝 GGUF 轉換工具需求並建置量化程式：

```bash
git clone https://github.com/ggml-org/llama.cpp.git
python -m pip install gguf sentencepiece 'protobuf>=4.21,<5'
cmake -S llama.cpp -B llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON
cmake --build llama.cpp/build --target llama-quantize -j2
```

在專案根目錄執行轉換器（使用專案既有的 PyTorch／Transformers／PEFT 環境；不要用 llama.cpp 的 converter requirements 覆蓋 ROCm/CUDA 版 PyTorch）：

```bash
./venv/bin/python web/scripts/convert_model.py --llama-cpp ./llama.cpp
```

產物會寫入 `web/models/chapter-q4_k_m.gguf`。其他量化等級可用 `--quantization Q3_K_M` 或 `--quantization Q5_K_M`；第一版建議維持 Q4_K_M，再於 Pi 上驗證速度和結果品質。

腳本會複製基礎模型的 `LICENSE.txt` 和 `USE_POLICY.md` 至模型目錄。轉換或移轉 Llama 權重時，須遵守隨模型提供的授權條款。不要在未確認授權條款前將包含權重的映像公開發布。

## 本機 Docker 部署與 Cloudflare Tunnel

Compose 會建立兩個服務：ROCm 10.2 的 llama.cpp HIP 推論服務，以及 FastAPI Web 服務。GPU 容器僅映射 `/dev/kfd` 和 `/dev/dri`，推論層數設為 99；模型維持唯讀掛載。首次建置會下載約 8.8 GiB 的 ROCm 開發映像並編譯 llama.cpp，需保留數 GB 的磁碟與記憶體空間。

本機埠只綁 `127.0.0.1:8000`，符合既有 host `cloudflared` 的來源設定。**不需再啟動第二個 cloudflared 容器**。請確認 Cloudflare Tunnel 的 published application route 指向 `http://localhost:8000`，並建議在 `yt-slm.windson.cc` 上設定 Cloudflare Access，只允許你的登入帳號。

在專案根目錄執行：

```bash
cd web
sha256sum -c models/SHA256SUMS
docker compose config
docker compose up -d --build
```

服務啟動後，可先在本機檢查：

```bash
curl -fsS http://127.0.0.1:8000/health
```

再透過既有 Tunnel 開啟 `https://yt-slm.windson.cc`。`llama` 服務不發布主機埠，Web 只綁 loopback，外部請求由 Cloudflare Tunnel 轉入。

若需調整 context 或 CPU 工作緒，可修改 `web/.env`；預設為 Q4_K_M、8,192 token context、6 個 CPU 工作緒、一次一個推論工作：

```dotenv
MODEL_FILE=chapter-q4_k_m.gguf
LLAMA_CTX_SIZE=8192
LLAMA_THREADS=6
LLAMA_CPP_REF=master
```

Tunnel 由主機上的既有 `cloudflared` 程序負責連線；其 token 與設定不需複製到本服務。若目前尚未設定 Cloudflare Access，Web 應用本身沒有登入頁，請先在 Cloudflare Dashboard 將 `yt-slm.windson.cc` 設為受保護的 Self-hosted application。

字幕上傳上限為 10 MiB，支援 `.srt`、`.vtt` 和含時間碼的 `.txt`。Web 服務只允許一個推論工作同時執行，並提供進度、中止、YouTube 格式 TXT 與 JSON 下載。上傳字幕不會保存為歷史檔案；multipart 暫存由 Web 框架在請求結束後清理，工作完成後也會清除記憶體內的字幕內容。

查看狀態與日誌：

```bash
docker compose ps
docker compose logs -f web llama
```

停止服務：

```bash
docker compose down
```

## 本機測試

不需要載入模型即可執行字幕解析與工作管理器測試：

```bash
cd web
../venv/bin/python -m unittest discover -s tests -v
```

Web 啟動依賴可用 `llama.cpp` server 測試：

```bash
python -m pip install -r requirements.txt
LLAMA_API_URL=http://127.0.0.1:8081/v1/chat/completions \
  uvicorn app.app:app --host 127.0.0.1 --port 8000
```
