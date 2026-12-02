@echo off
setlocal
cd /d "%~dp0"
python -c "import PySide6,cv2,PIL,rembg,onnxruntime" 2>nul
if errorlevel 1 (
  echo 正在安装依赖...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo 依赖安装失败，请手动运行: python -m pip install -r requirements.txt
    pause
    exit /b 1
  )
)
pythonw -m app.main %*
if errorlevel 1 (
  echo 窗口启动失败，改用控制台运行以便查看错误
  python -m app.main %*
  pause
)
