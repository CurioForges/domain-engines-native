[CmdletBinding()]
param(
    [string]$CMake = 'cmake',
    [string]$Ninja = 'ninja',
    [switch]$Cuda,
    [string]$CudaArchitectures,
    [switch]$Vulkan,
    [ValidateSet('llama', 'whisper', 'iree')]
    [string[]]$Engine = @('llama', 'whisper', 'iree')
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = Split-Path $PSScriptRoot -Parent
$upstream = Join-Path $repo 'target/upstream'
$profile = if ($Cuda -or $Vulkan) { 'accelerated' } else { 'cpu' }
$build = Join-Path $repo "target/native/$profile"

foreach ($backend in $Engine) {
    $source = Join-Path $upstream $backend
    $out = Join-Path $build $backend
    $config = @('-G', 'Ninja', "-DCMAKE_MAKE_PROGRAM=$Ninja", '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_TRY_COMPILE_CONFIGURATION=Release')
    if ($backend -eq 'iree') {
        $vulkanDriver = if ($Vulkan) { 'ON' } else { 'OFF' }
        $runtime = @('-DIREE_BUILD_COMPILER=OFF', '-DIREE_BUILD_TESTS=OFF', '-DIREE_BUILD_SAMPLES=OFF',
            '-DIREE_BUILD_BENCHMARKS=OFF', '-DIREE_HAL_DRIVER_DEFAULTS=OFF',
            '-DIREE_HAL_DRIVER_LOCAL_SYNC=ON', '-DIREE_HAL_DRIVER_LOCAL_TASK=ON', "-DIREE_HAL_DRIVER_VULKAN=$vulkanDriver")
        & $CMake -S $source -B $out @config @runtime
        & $CMake --build $out --target iree_runtime_unified --parallel 8
    } else {
        $enableCuda = if ($Cuda) { 'ON' } else { 'OFF' }
        $gpuOptions = @("-DGGML_CUDA=$enableCuda")
        if ($CudaArchitectures) { $gpuOptions += "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures" }
        & $CMake -S "$PSScriptRoot/ggml" -B $out @config "-DUPSTREAM_SOURCE=$source" "-DENGINE=$backend" @gpuOptions
        & $CMake --build $out --target $backend --parallel 8
    }
}

Write-Output "ATELIER_NATIVE_BUILD=$build"
