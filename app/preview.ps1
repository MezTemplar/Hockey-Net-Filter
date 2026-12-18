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
.PARAMETER NoAudio
Disables sending the video's audio as NDI audio.
#>
param(
    [Parameter(Mandatory, Position = 0)][string]$Video,
    [Parameter(Position = 1)][double]$Start = 0,
    [switch]$Timestamp,
    [switch]$NoAudio
)
$ErrorActionPreference = 'Stop'
$ffmpeg = 'C:\Program Files\ffmpeg\bin\ffmpeg.exe'
$ffprobe = 'C:\Program Files\ffmpeg\bin\ffprobe.exe'
$ndi    = Join-Path $PSScriptRoot 'build\ndi_test.exe'
$label  = [IO.Path]::GetFileNameWithoutExtension($Video)
$startS = $Start.ToString([Globalization.CultureInfo]::InvariantCulture)
$extra  = @(if ($Timestamp) { '--timestamp' })
$hasAudio = $false
if (-not $NoAudio) {
    $audioInfo = & $ffprobe -v error -select_streams a:0 -show_entries stream=codec_type -of csv=p=0 -- $Video
    $hasAudio = -not [string]::IsNullOrWhiteSpace(($audioInfo -join ''))
    if (-not $hasAudio) { Write-Host 'No audio stream found; previewing video only.' }
}

$env:PV_FFMPEG = $ffmpeg
$env:PV_NDI = $ndi
$env:PV_VIDEO = $Video
$env:PV_START = $startS
$env:PV_LABEL = $label
$env:PV_EXTRA = ($extra -join ' ')
$env:PV_VIDEOMAP = ''
$env:PV_AUDIOOUT = ''
$cmdLine = '""%PV_FFMPEG%" -hide_banner -loglevel error -ss %PV_START% -i "%PV_VIDEO%" -an -vf "scale=1920:1080,fps=60" -pix_fmt uyvy422 -f rawvideo - | "%PV_NDI%" pipe NETIN 60 uyvy --start %PV_START% --label "%PV_LABEL%" %PV_EXTRA%"'
if ($hasAudio) {
    $env:PV_VIDEOMAP = '-map 0:v:0'
    $env:PV_AUDIOOUT = ' -vn -map 0:a:0 -f f32le -ar 48000 -ac 2 \\.\pipe\NETIN_audio'
    $env:PV_EXTRA = (@($extra) + '--audio NETIN_audio') -join ' '
    $cmdLine = $cmdLine.Replace('""%PV_FFMPEG%', '"(ping -n 3 127.0.0.1 >nul & "%PV_FFMPEG%').Replace(' -hide_banner', ' -y -hide_banner').Replace(' -an -vf', ' %PV_VIDEOMAP% -an -vf').Replace(' -f rawvideo - |', ' -f rawvideo -%PV_AUDIOOUT% ) |')
}
$exitCode = 0
try {
    cmd /d /s /c $cmdLine
    $exitCode = $LASTEXITCODE
} finally {
    Remove-Item Env:PV_FFMPEG, Env:PV_NDI, Env:PV_VIDEO, Env:PV_START, Env:PV_LABEL, Env:PV_EXTRA, Env:PV_VIDEOMAP, Env:PV_AUDIOOUT -ErrorAction SilentlyContinue
}
if ($exitCode -ne 0) { exit $exitCode }
