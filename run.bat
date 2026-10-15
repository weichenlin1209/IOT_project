@echo off
chcp 65001 >nul

echo 正在啟動 YT 語意資料採集終端...
:: 啟動虛擬環境
call venv\Scripts\activate

:: 執行主程式
python ChapterSlm.py

pause