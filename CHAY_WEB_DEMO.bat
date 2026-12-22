@echo off
title He Thong Goi Y Phim Thich Nghi T02 - Do Duc Thinh
chcp 65001 > nul
echo ======================================================================
echo    HE THONG GOI Y PHIM THICH NGHI T02 (PROTOTYPE-AUGMENTED CF)
echo    Sinh vien thuc hien: Do Duc Thinh - MSSV: 10123307
echo ======================================================================
echo.
echo Dang khoi dong Web Demo, vui long cho trong giay lat...
echo.

cd /d "%~dp0T02_DoDucThinh"
setlocal
set "TEMP=%CD%\.venv\tmp"
set "TMP=%TEMP%"
set "P3_DATASET=ml-100k"
".venv\python310\python.exe" -B -X utf8 app_demo.py
endlocal

pause

