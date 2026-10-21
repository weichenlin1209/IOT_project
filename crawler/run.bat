@echo off
chcp 65001 >nul
cd /d "%~dp0\.."

echo 正在啟動 YT 語意資料採集終端...
:: 啟動虛擬環境
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"

:: 執行主程式
python main.py

pause
