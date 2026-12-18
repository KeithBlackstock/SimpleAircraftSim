@echo off
rem Builds a flight page (HTML) and a GIF from a Pilot-3 blackbox CSV.
rem Double-click to choose a log, or drop a CSV onto this file.
rem Both are saved next to the log: NAME_page.html and NAME.gif.
setlocal disabledelayedexpansion
set "HERE=%~dp0"
set "LOG=%~f1"
if not "%~1"=="" goto build
for /f "usebackq delims=" %%F in (`powershell -NoProfile -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object Windows.Forms.OpenFileDialog; $d.Title = 'Choose a flight log'; $d.Filter = 'Flight logs (*.csv)|*.csv'; if (Test-Path -LiteralPath ($env:HERE + 'logs')) { $d.InitialDirectory = $env:HERE + 'logs' }; $o = New-Object Windows.Forms.Form -Property @{TopMost = $true}; if ($d.ShowDialog($o) -eq 'OK') { $d.FileName }"`) do set "LOG=%%F"
if not defined LOG exit /b

:build
for %%F in ("%LOG%") do set "OUT=%%~dpnF"
python "%HERE%pilot3_flight_page.py" "%LOG%" -o "%OUT%_page.html" || goto failed
start "" "%OUT%_page.html"
echo Rendering the GIF: allow 6 to 10 seconds per second of flight. Leave this window open...
python "%HERE%pilot3_flight_gif.py" "%LOG%" "%HERE%animation_aircraft.obj" -o "%OUT%.gif" || goto failed
start "" "%OUT%.gif"
exit /b

:failed
echo.
echo Something went wrong, see the message above.
pause
exit /b 1
