@echo off
REM Compila el informe LaTeX (dos pasadas para referencias y tabla de contenido).
cd /d "%~dp0"
pdflatex -interaction=nonstopmode -halt-on-error main.tex
if errorlevel 1 goto :error
pdflatex -interaction=nonstopmode -halt-on-error main.tex
if errorlevel 1 goto :error
echo.
echo Informe compilado: main.pdf
goto :eof

:error
echo.
echo La compilacion fallo. Revisa main.log.
exit /b 1
