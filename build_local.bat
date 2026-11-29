@echo off
REM Compilar en tu PC con Windows (opcional). Requiere Python 3.11+
python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --onefile --windowed --name RestauradorFotos --collect-all customtkinter --collect-submodules keyring main.py
echo.
echo Listo: dist\RestauradorFotos.exe
pause
