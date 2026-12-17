@echo off
REM Double-click to start LeadSeg (Windows). Uses Node if installed, otherwise Python 3.
cd /d "%~dp0"
where node >nul 2>nul && (node serve.mjs %* & goto :done)
REM "py -3" first: a plain "python" may be the Microsoft Store placeholder, which only opens the Store
py -3 --version >nul 2>nul && (py -3 serve.py %* & goto :done)
python -c "import sys; sys.exit(sys.version_info[0] != 3)" >nul 2>nul && (python serve.py %* & goto :done)
echo LeadSeg needs Node.js (https://nodejs.org) or Python 3 to run its local server.
echo Install one of them, then double-click this file again.
:done
pause
