@echo off
setlocal
if not exist "%~dp0..\.venv\Scripts\maturin.exe" (
    echo Install project dependencies with -e ".[directml,dev]" first.
    exit /b 1
)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -no_logo -arch=x64
if errorlevel 1 exit /b 1
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
set "VIRTUAL_ENV=%~dp0..\.venv"
pushd "%~dp0..\native\liteparse\packages\python"
"%~dp0..\.venv\Scripts\maturin.exe" develop --release --no-default-features --features ocria-directml
set "BUILD_EXIT=%ERRORLEVEL%"
popd
endlocal & exit /b %BUILD_EXIT%
