param(
    [string]$Compiler = "C:\Program Files\CodeBlocks\MinGW\bin\g++.exe",
    [string]$OutDir = "build/prefetch",
    [int]$Repeat = 20,
    [int]$Warmup = 2,
    [int[]]$Grids = @(60, 80, 100, 120, 160),
    [int[]]$Threads = @(1, 6, 12),
    [string]$Csv = "",
    [switch]$SkipBuild,
    [switch]$IncludeSerial
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $compilerDir = Split-Path -Parent $Compiler
    if ($compilerDir) {
        $env:PATH = $compilerDir + ";" + $env:PATH
    }
    $env:OMP_DYNAMIC = "FALSE"

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    if (-not $Csv) {
        $Csv = Join-Path $OutDir "prefetch-results.csv"
    }

    $common = @(
        "-std=c++17", "-O3", "-DNDEBUG", "-march=native", "-fopenmp", "-Iinclude"
    )
    $serialCommon = @(
        "-std=c++17", "-O3", "-DNDEBUG", "-march=native", "-Iinclude"
    )
    $sources = @(
        "benchmark/bench_phases.cpp",
        "src/matrix.cpp",
        "src/amd.cpp",
        "src/md.cpp",
        "src/permute.cpp",
        "src/symbolic.cpp",
        "src/numeric.cpp"
    )

    $variants = @(
        @{ Name = "base"; Defs = @("-DPRS_ENABLE_PREFETCH=0") },
        @{ Name = "pf-s01-d4"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=4",
            "-DPRS_PREFETCH_SITES=0x01", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s01-d8"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=8",
            "-DPRS_PREFETCH_SITES=0x01", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s01-d16"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=16",
            "-DPRS_PREFETCH_SITES=0x01", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s01-d32"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=32",
            "-DPRS_PREFETCH_SITES=0x01", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s01-d8-read"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=8",
            "-DPRS_PREFETCH_SITES=0x01", "-DPRS_PREFETCH_WRITE_HINT=0") },
        @{ Name = "pf-s03-d8"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=8",
            "-DPRS_PREFETCH_SITES=0x03", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s03-d16"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=16",
            "-DPRS_PREFETCH_SITES=0x03", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s07-d8"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=8",
            "-DPRS_PREFETCH_SITES=0x07", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s0F-d8"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=8",
            "-DPRS_PREFETCH_SITES=0x0F", "-DPRS_PREFETCH_WRITE_HINT=1") },
        @{ Name = "pf-s1F-d8"; Defs = @(
            "-DPRS_ENABLE_PREFETCH=1", "-DPRS_PREFETCH_DISTANCE=8",
            "-DPRS_PREFETCH_SITES=0x1F", "-DPRS_PREFETCH_WRITE_HINT=1") }
    )

    if (-not $SkipBuild) {
        foreach ($variant in $variants) {
            Write-Host "Building $($variant.Name)"
            & $Compiler @common @($variant.Defs) @sources -o (Join-Path $OutDir ("bench-" + $variant.Name + ".exe"))
            if ($LASTEXITCODE -ne 0) {
                throw "build failed: $($variant.Name)"
            }
        }
        if ($IncludeSerial) {
            Write-Host "Building serial (OpenMP disabled)"
            & $Compiler @serialCommon "-DPRS_ENABLE_PREFETCH=0" @sources -o (Join-Path $OutDir "bench-serial.exe")
            if ($LASTEXITCODE -ne 0) {
                throw "build failed: serial"
            }
        }
    }

    Remove-Item $Csv -ErrorAction SilentlyContinue

    $runVariants = @()
    if ($IncludeSerial) {
        $runVariants += @{ Name = "serial"; Defs = @() }
    }
    $runVariants += $variants

    foreach ($grid in $Grids) {
        foreach ($thread in $Threads) {
            foreach ($variant in $runVariants) {
                if ($variant.Name -eq "serial" -and $thread -ne 1) {
                    continue
                }
                $exe = Join-Path $OutDir ("bench-" + $variant.Name + ".exe")
                Write-Host ("Running {0}, grid={1}, threads={2}" -f $variant.Name, $grid, $thread)
                & $exe --grid $grid --repeat $Repeat --warmup $Warmup --threads $thread `
                    --label $variant.Name --mode numeric --csv $Csv | Out-Null
                if ($LASTEXITCODE -ne 0) {
                    throw "run failed: $($variant.Name), grid=$grid, threads=$thread"
                }
            }
        }
    }

    Write-Host "Results: $Csv"
} finally {
    Pop-Location
}
