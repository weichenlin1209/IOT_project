# YouTube 語意資料採集工具

YouTube 來源解析、字幕採集、資料集建構與語意推論工具。

## 專案結構

- `../main.py`: 唯一的應用程式啟動入口
- `application.py`: GUI、Worker 與功能分頁的組裝流程
- `yt_tool/`: 核心工具、設定、儲存、Worker 與 UI 元件
- `yt_tool/ui/tabs/`: 各功能分頁
- `data/`: 執行期資料，包含設定、佇列、歷史紀錄、Cookie、暫存檔與 Dataset
- `bg.jpg`: 預設背景圖片
- `requirements.txt`: Python 套件清單
- `run.bat`: Windows 啟動腳本
- `setup_env.bat`: Windows 環境建置腳本

`data/` 已加入 Git 忽略規則，不應提交到版本庫。程式會在第一次啟動時自動建立必要的資料夾。

## 安裝

### Windows

在專案根目錄執行：

```bat
crawler\setup_env.bat
```

### Linux

在 Linux 上，安裝腳本會依 GPU 裝置自動選擇 ROCm、CUDA 或 CPU。AMD ROCm 會使用 RX 9060 XT 對應的 `gfx1200` wheel；可用 `--rocm`、`--cuda` 或 `--cpu` 指定後端。可透過 `VENV_DIR` 選擇虛擬環境路徑。

```bash
bash crawler/setup_env.sh
```

AMD ROCm 或獨立環境範例：

```bash
VENV_DIR="$HOME/.venvs/iot-rocm" bash crawler/setup_env.sh --rocm
source "$HOME/.venvs/iot-rocm/bin/activate"
```

RX 9060 XT 的 ROCm 10.2 wheels 已列入安裝設定。Ubuntu 25.10 目前不在 AMD 官方支援作業系統清單中，安裝腳本會警告但仍嘗試安裝；若 GPU 驗證失敗，需檢查主機的 AMD kernel driver 與 ROCm 相容性。

### macOS

```bash
bash crawler/setup_env.sh
```

Apple Silicon 會使用 PyTorch MPS；其他 Mac 會使用 CPU 後端。

## 啟動

在專案根目錄執行：

```bash
source venv/bin/activate
python main.py
```

Windows 也可以直接雙擊：

```text
crawler/run.bat
```

Worker 子程序由 `crawler.application` 以 Python module 方式啟動，不應直接執行舊的 `ChapterSlm.py`。

## 測試

測試位於 `crawler/tests/`，請從 `crawler/` 目錄執行：

```bash
source ../venv/bin/activate
python -m unittest discover -s tests -v
```

測試涵蓋核心工具、設定檔遷移、資料路徑與 JSON 儲存。

## 執行期資料

主要資料位置如下：

```text
crawler/data/yt_tool_config.json
crawler/data/current_queue.json
crawler/data/crawl_history.json
crawler/data/channel_history.json
crawler/data/YTDownload/
crawler/data/YT_Tool_Essential/
```

若設定檔仍包含舊的 `YTDownload` 路徑，程式啟動時會自動將其遷移至 `crawler/data/YTDownload/`。
