@echo off
REM Daily live update for both markets. Schedule with Windows Task Scheduler (see instructions).
cd /d "D:\folder from D\Coding\Python\Data Clinic"
call venv\Scripts\activate.bat
python live.py --target IN --backend ensemble_light --once >> live\run_log.txt 2>&1
python live.py --target US --backend ensemble_light --once >> live\run_log.txt 2>&1
