@echo off
setlocal
if not defined MATH_PROJECT_PYTHON set "MATH_PROJECT_PYTHON=python"

"%MATH_PROJECT_PYTHON%" "%~dp0bayes.py" --features power-discomfort
if errorlevel 1 exit /b %errorlevel%

"%MATH_PROJECT_PYTHON%" "%~dp0bayes.py" --features trend
if errorlevel 1 exit /b %errorlevel%

"%MATH_PROJECT_PYTHON%" "%~dp0bayes.py" --features discomfort
exit /b %errorlevel%
