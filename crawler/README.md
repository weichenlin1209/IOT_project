# YouTube 語意資料採集工具

爬蟲軟體的程式、設定、資源與啟動腳本集中於此資料夾。

- `yt_tool/`: 共用核心、設定、Worker 與 UI 元件
- `application.py`: 功能模組組裝與現有應用程式流程
- `yt_tool_config.json`: UI 與工作目錄設定
- `bg.jpg`: 預設背景圖片
- `requirements.txt`: Python 套件
- `run.bat` / `setup_env.bat`: Windows 啟動與環境建置

從專案根目錄執行 `python main.py` 或雙擊 `crawler/run.bat` 啟動。
爬取輸出目錄依設定值保存；佇列與歷史紀錄保存在本資料夾。
