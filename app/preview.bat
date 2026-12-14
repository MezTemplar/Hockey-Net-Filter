@echo off
rem Streams a video file as NDI source "NETIN" (1080p60). Usage: preview.bat <video> [start seconds]
set SS=%2
if "%SS%"=="" set SS=0
"C:\Program Files\ffmpeg\bin\ffmpeg.exe" -hide_banner -loglevel error -ss %SS% -i %1 -an -vf scale=1920:1080,fps=60 -pix_fmt uyvy422 -f rawvideo - | "%~dp0build\ndi_test.exe" pipe NETIN 60 uyvy
