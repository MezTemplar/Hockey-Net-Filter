#Requires -Version 7.4
<#
.SYNOPSIS
Streams a video file as the NDI source "NETIN" (1080p60, UYVY).
.EXAMPLE
.\app\preview.ps1 "C:\Videos\game.avi" 300 -Timestamp
.PARAMETER Start
Start position in seconds.
.PARAMETER Timestamp
Burns "<file name>  HH:MM:SS:FF" (video position, FF = frame within the second) into the top centre of every frame.
#>
param(
    [Parameter(Mandatory, Position = 0)][string]$Video,
    [Parameter(Position = 1)][double]$Start = 0,
    [switch]$Timestamp
)
$ErrorActionPreference = 'Stop'
$ffmpeg = 'C:\Program Files\ffmpeg\bin\ffmpeg.exe'
$ndi    = Join-Path $PSScriptRoot 'build\ndi_test.exe'
$label  = [IO.Path]::GetFileNameWithoutExtension($Video)
$startS = $Start.ToString([Globalization.CultureInfo]::InvariantCulture)
$extra  = @(if ($Timestamp) { '--timestamp' })

# PowerShell 7.4+ passes the raw bytes between native commands unchanged.
& $ffmpeg -hide_banner -loglevel error -ss $startS -i $Video -an -vf 'scale=1920:1080,fps=60' -pix_fmt uyvy422 -f rawvideo - |
    & $ndi pipe NETIN 60 uyvy --start $startS --label $label @extra
