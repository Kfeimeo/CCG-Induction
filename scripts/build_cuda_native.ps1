param(
    [string]$JdkHome = $(if ($env:JAVA_HOME -and (Test-Path "$env:JAVA_HOME\include\jni.h")) { $env:JAVA_HOME } elseif (Test-Path "C:\Program Files\Java\jdk-17.0.2\include\jni.h") { "C:\Program Files\Java\jdk-17.0.2" } elseif (Test-Path "C:\Program Files\Java\jdk-25.0.4.1\include\jni.h") { "C:\Program Files\Java\jdk-25.0.4.1" } else { "" }),
    [string]$CudaArch = "86",
    [string]$VcvarsPath = "E:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
)

$ErrorActionPreference = "Stop"

if (-not $JdkHome -or -not (Test-Path "$JdkHome\include\jni.h")) {
    throw "Valid JDK with include\jni.h not found. Pass -JdkHome <path> or set JAVA_HOME."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$NativeDir = Join-Path $RepoRoot "src\main\native"
$OutDir = Join-Path $RepoRoot "target\native"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$JniInc = Join-Path $JdkHome "include"
$JniWinInc = Join-Path $JniInc "win32"
$CudaCu = Join-Path $NativeDir "cuda_io.cu"
$JniCpp = Join-Path $NativeDir "jni_cuda_io.cpp"
$OutDll = Join-Path $OutDir "ccg_cuda_io.dll"

$BuildCmd = "`"$VcvarsPath`" && nvcc -O3 -std=c++17 --allow-unsupported-compiler -shared " +
    "-gencode arch=compute_$CudaArch,code=sm_$CudaArch " +
    "-gencode arch=compute_$CudaArch,code=compute_$CudaArch " +
    "-Xcompiler `"/MD /EHsc /wd4819`" " +
    "-I`"$NativeDir`" -I`"$JniInc`" -I`"$JniWinInc`" " +
    "`"$CudaCu`" `"$JniCpp`" -o `"$OutDll`""

Write-Host "Building $OutDll ..."
cmd.exe /c $BuildCmd
if ($LASTEXITCODE -ne 0) {
    throw "CUDA native build failed with exit code $LASTEXITCODE"
}
Write-Host "Successfully built: $OutDll"
