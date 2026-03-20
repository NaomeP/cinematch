@echo off
echo Installing dependencies...
py -m pip install -r requirements.txt
echo Starting CineMatch...
start http://127.0.0.1:5000
py app.py
pause
