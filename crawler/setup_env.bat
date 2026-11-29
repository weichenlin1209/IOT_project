@echo off
:: 設定編碼為 UTF-8，防止終端機中文亂碼
chcp 65001 >nul
color 0A
cd /d "%~dp0\.."

echo ========================================================
echo   YT 語意資料採集終端 - 環境建置腳本
echo ========================================================
echo.

echo [1/4] 檢查 Python 狀態...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    color 0C
    echo [錯誤] 找不到 Python！請確認是否已安裝 Python 3.10 或以上版本，並在安裝時勾選了「Add Python to PATH」。
    pause
    exit /b
)

echo [2/4] 建立虛擬環境 (venv)...
if not exist "venv" (
    python -m venv venv
    echo 虛擬環境建立完成。
) else (
    echo 虛擬環境已存在，將直接使用。
)

echo [3/4] 啟動虛擬環境並更新 pip...
call venv\Scripts\activate
python -m pip install --upgrade pip

echo [4/4] 安裝 NVIDIA CUDA 訓練套件與應用程式相依套件...
pip install -r crawler\requirements-cuda.txt
if %errorlevel% neq 0 exit /b %errorlevel%
pip install -r crawler\requirements.txt
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo ========================================================
echo ✅ 環境建置順利完成！
echo 您現在可以雙擊 crawler\run.bat 來啟動工具了。
echo ========================================================
pause
