# Builds netfilter.exe and ndi_test.exe into app\build (Release, Ninja, CUDA).
$ErrorActionPreference = 'Stop'
$vs     = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools'
$cuda   = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'
$cmake  = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"

# Import the MSVC x64 environment into this PowerShell session.
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
}
$env:PATH = "$cmake\CMake\bin;$cmake\Ninja;$cuda\bin;$env:PATH"

Push-Location $PSScriptRoot
try {
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_COMPILER=$($cuda.Replace([char]92, '/'))/bin/nvcc.exe"
    if ($LASTEXITCODE) { throw 'cmake configure failed' }
    cmake --build build
    if ($LASTEXITCODE) { throw 'cmake build failed' }
}
finally { Pop-Location }
