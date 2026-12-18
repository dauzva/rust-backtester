@echo off
rem Runs every strategy on every market and opens the report. Settings: settings.ini
rem Options can be added, for example:  run.bat --strategy mon_fri --from 2017-01-01
"%~dp0backtest.exe" run --open yes %*
echo.
pause
