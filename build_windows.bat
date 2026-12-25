@echo off
chcp 65001 >nul
REM Локальная сборка установщика Stagewright на Windows.
REM Требуется: Python 3.11-3.13 (https://python.org) и Inno Setup 6 (https://jrsoftware.org/isinfo.php)
setlocal
set VERSION=1.0.7

python -m venv .venv || goto :err
call .venv\Scripts\activate.bat || goto :err
python -m pip install --upgrade pip || goto :err
pip install -r requirements.txt pyinstaller pytest || goto :err

python -m pytest tests -q || goto :err
pyinstaller --noconfirm --clean phasepilot_engine.spec || goto :err
pyinstaller --noconfirm --clean phasepilot.spec || goto :err
xcopy /E /I /Y /Q dist\StagewrightEngine dist\Stagewright\engine >nul || goto :err

set ISCC="%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist %ISCC% set ISCC="%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not exist %ISCC% (
  echo Inno Setup 6 не найден. Установите его и запустите скрипт снова.
  goto :err
)
%ISCC% /DAppVersion=%VERSION% installer\stagewright.iss || goto :err

echo.
echo Готово: installer_output\Stagewright-Setup-%VERSION%.exe
exit /b 0
:err
echo Сборка завершилась с ошибкой.
exit /b 1
