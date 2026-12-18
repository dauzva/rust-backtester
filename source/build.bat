@echo off
rem Rebuilds backtest.exe from this source folder. Needs Rust (https://rustup.rs), no internet after that.
cd /d "%~dp0"
cargo build --release || goto failed
copy /y target\release\backtest.exe ..\backtest.exe || goto failed
echo backtest.exe is up to date.
pause
exit /b 0
:failed
echo BUILD FAILED, see above. The old backtest.exe is unchanged.
pause
exit /b 1
