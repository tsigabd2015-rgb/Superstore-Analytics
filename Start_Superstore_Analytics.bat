@echo off
setlocal EnableExtensions

rem The project root is the folder that contains this script.
set "ROOT=%~dp0"
cd /d "%ROOT%" || goto :bad_root

title Superstore Analytics

echo Superstore Analytics
echo.
echo Project folder:
echo   %ROOT%
echo.

set "PY=%ROOT%.venv\Scripts\python.exe"
if exist "%PY%" goto :have_python

echo The virtual environment was not found.
echo.
echo Expected:
echo   %PY%
echo.
echo Python 3.14 or newer must already be installed. This script does not install Python or packages.
echo From the project folder, create the environment and install the dashboard packages:
echo.
echo   py -3.14 -m venv .venv
echo   .\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
echo.
echo If py -3.14 is not available, use an installed Python that meets the project requirement:
echo Python 3.14 or newer. Then double-click Start_Superstore_Analytics.bat again.
echo.
pause
exit /b 1

:have_python
if exist "%ROOT%requirements-dashboard.txt" goto :have_requirements

echo requirements-dashboard.txt was not found in the project folder.
echo.
echo Expected:
echo   %ROOT%requirements-dashboard.txt
echo.
echo That file lists the dashboard packages. This script does not install packages.
echo.
pause
exit /b 1

:have_requirements
"%PY%" -c "import streamlit" 1>nul
if not errorlevel 1 goto :have_streamlit

echo.
echo Streamlit is not available in this virtual environment.
echo.
echo Install the dashboard packages, then start the script again:
echo.
echo   .\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
echo.
echo This script does not install packages.
echo.
pause
exit /b 1

:have_streamlit
rem Port check: bind 8501 via check_port_8501.py. If bind fails, the port
rem is occupied. Do not use connect_ex: on Windows it can return
rem WSAEWOULDBLOCK (10035), which is inconclusive and must not mean "free".
if not exist "%ROOT%check_port_8501.py" goto :port_check_failed
"%PY%" "%ROOT%check_port_8501.py"
if errorlevel 2 goto :port_check_failed
if errorlevel 1 goto :announce
goto :port_busy

:port_check_failed
echo Could not check whether port 8501 is free.
echo This script will not start the dashboard.
echo.
pause
exit /b 1

:port_busy
echo Port 8501 is already in use.
echo Another program is using http://localhost:8501
echo.
echo This script will not close that program.
echo This script will not start a second dashboard on another port.
echo.
echo Free port 8501 and double-click Start_Superstore_Analytics.bat again.
echo Or start Streamlit yourself on a port you choose:
echo.
echo   .\.venv\Scripts\python.exe -m streamlit run dashboard\app.py --server.port 8502
echo.
echo Then open http://localhost:8502
echo.
pause
exit /b 1

:announce
echo Local dashboard URL:
echo   http://localhost:8501
echo.
echo The sample dataset is optional. If it is missing, the dashboard still opens
echo and offers Upload retailer data. No other dataset is loaded in its place.
echo.
echo Leave this window open. It shows the application log.
echo Press Ctrl+C to stop the dashboard.
echo If Windows then asks "Terminate batch job (Y/N)?", press Y.
echo.

"%PY%" -m streamlit run "%ROOT%dashboard\app.py"
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
    echo The dashboard has stopped.
) else (
    echo The dashboard has stopped. Streamlit exited with code %RC%.
)
echo You can close this window.
pause
exit /b %RC%

:bad_root
echo Could not open the project folder:
echo   %ROOT%
pause
exit /b 1
