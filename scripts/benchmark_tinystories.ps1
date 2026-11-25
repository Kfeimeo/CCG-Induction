param(
    [string]$JavaExe = $(if (Test-Path "C:\Program Files\Java\jre1.8.0_513\bin\java.exe") { "C:\Program Files\Java\jre1.8.0_513\bin\java.exe" } else { "java" }),
    [string]$ConfigPath = "config/Config.TinyStories.properties",
    [int]$ThreadCount = 8,
    [switch]$SkipCpu
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot
try {
    $JarPath = "target/CCGInduction-1.0-jar-with-dependencies.jar"
    if (-not (Test-Path $JarPath)) {
        throw "JAR not found at $JarPath. Run mvn package first."
    }

    function Run-Scenario([string]$Name, [string]$Backend, [string]$OutDir) {
        if (Test-Path $OutDir) {
            Remove-Item -Recurse -Force $OutDir
        }
        Write-Host "`n=== Running TinyStories [$Name] (ioBackend=$Backend, threadCount=$ThreadCount) ==="
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        if ($Backend -eq "cuda") {
            & $JavaExe "-Djava.library.path=target/native" -jar $JarPath $ConfigPath "ioBackend=cuda" "threadCount=$ThreadCount" "folder=$OutDir"
        } else {
            & $JavaExe -jar $JarPath $ConfigPath "ioBackend=cpu" "threadCount=$ThreadCount" "folder=$OutDir"
        }
        $exitCode = $LASTEXITCODE
        $sw.Stop()
        if ($exitCode -ne 0) {
            throw "Run [$Name] failed with exit code $exitCode"
        }
        Write-Host ("=== Finished [$Name] in {0:N3} s ===" -f $sw.Elapsed.TotalSeconds)
    }

    if (-not $SkipCpu) {
        Run-Scenario "CPU-Baseline" "cpu" "target/bench_ts_cpu"
    }
    Run-Scenario "CUDA-FirstRun" "cuda" "target/bench_ts_cuda_first"
    Run-Scenario "CUDA-Warmed" "cuda" "target/bench_ts_cuda_warm"
} finally {
    Pop-Location
}
