@echo off
cd /d "%~dp0"
py -3.11 -m pip install --upgrade pip
py -3.11 -m pip install -r requirements.txt
echo.
echo Instalacao concluida. Execute Iniciar_OpenPatMatch.bat
pause
