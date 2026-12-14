@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.11 app.py
) else (
    python app.py
)
if errorlevel 1 (
    echo.
    echo Nao foi possivel iniciar o OpenPatMatch.
    echo Verifique se o Python 3.11 e as dependencias estao instalados.
    pause
)
