@echo off
call venv\scripts\activate
python run.py --execution-provider cuda --execution-threads 60 --max-memory 60
pause