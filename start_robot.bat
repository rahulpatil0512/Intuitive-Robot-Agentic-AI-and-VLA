@echo off
rem Intuitive Robot - double-click to start the app window.
rem   start_robot.bat               the robot (asks for the safety checklist in the window)
rem   start_robot.bat --sim         without arm and camera (a pretend table)
rem Any option of "python main.py app --help" works here too.
title Intuitive Robot
cd /d "%~dp0"
set "CONDA=%USERPROFILE%\miniconda3"
if not exist "%CONDA%\Scripts\activate.bat" set "CONDA=%ProgramData%\miniconda3"
call "%CONDA%\Scripts\activate.bat" robot_v2
if errorlevel 1 (
  echo Could not activate the conda env robot_v2. See README.md, "Install".
  pause
  exit /b 1
)
python -u main.py app %*
if errorlevel 1 pause
