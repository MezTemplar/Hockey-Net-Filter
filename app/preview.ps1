#Requires -Version 7.0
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

$env:PV_FFMPEG = $ffmpeg
$env:PV_NDI = $ndi
$env:PV_VIDEO = $Video
$env:PV_START = $startS
$env:PV_LABEL = $label
$env:PV_EXTRA = ($extra -join ' ')
$cmdLine = '""%PV_FFMPEG%" -hide_banner -loglevel error -ss %PV_START% -i "%PV_VIDEO%" -an -vf "scale=1920:1080,fps=60" -pix_fmt uyvy422 -f rawvideo - | "%PV_NDI%" pipe NETIN 60 uyvy --start %PV_START% --label "%PV_LABEL%" %PV_EXTRA%"'
$exitCode = 0
try {
    cmd /d /s /c $cmdLine
    $exitCode = $LASTEXITCODE
} finally {
    Remove-Item Env:PV_FFMPEG, Env:PV_NDI, Env:PV_VIDEO, Env:PV_START, Env:PV_LABEL, Env:PV_EXTRA -ErrorAction SilentlyContinue
}
if ($exitCode -ne 0) { exit $exitCode }
