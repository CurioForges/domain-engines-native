# Build the pinned audio.cpp C ABI, with the minimal native session-initialization patch.
# Run in an x64 Visual Studio Developer PowerShell with CUDA on PATH.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$CudaRoot,
    [string]$CMake = 'cmake',
    [string]$Ninja = 'ninja',
    [string]$CudaArchitectures = '89',
    [int]$Jobs = 8
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$patch = Join-Path $PSScriptRoot 'speaker-encoder-prepare.patch'
$pin = '488cdc6f4b2e16ce01f000c5d93e717e70c0ff76'
$head = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $pin) { throw "Expected audio.cpp $pin" }
# Only the exact tracked patch may be present; no other source modifications.
$changed = @(& git -C $sourcePath status --porcelain --untracked-files=no)
if ($LASTEXITCODE -ne 0) { throw 'Cannot verify pinned source' }
if ($changed.Count -eq 0) {
    & git -C $sourcePath apply --check $patch
    if ($LASTEXITCODE -ne 0) { throw 'Patch does not match pinned source' }
    & git -C $sourcePath apply $patch
    if ($LASTEXITCODE -ne 0) { throw 'Cannot apply native source patch' }
} elseif ($changed.Count -eq 1 -and $changed[0] -eq ' M src/community_models/speaker_encoders/session.cpp') {
    & git -C $sourcePath apply --reverse --check $patch
    if ($LASTEXITCODE -ne 0) { throw 'Existing change is not the pinned patch' }
    # Check exact diff, not just whether the patch happens to be reversible.
    $actual = @(& git -C $sourcePath diff --no-color)
    $expected = @(Get-Content -LiteralPath $patch)
    if (($actual -join "`n") -cne ($expected -join "`n")) { throw 'Unexpected source modifications' }
} else { throw 'Use an isolated clean upstream checkout' }
# Keep the full original native model composite and the dynamic CPU/CUDA
# backend model used by the upstream Windows distribution.
& $CMake -S $sourcePath -B $Build -G Ninja "-DCMAKE_MAKE_PROGRAM=$Ninja" `
    '-DCMAKE_BUILD_TYPE=Release' '-DENGINE_ENABLE_CUDA=ON' '-DENGINE_ENABLE_OPENMP=OFF' `
    '-DGGML_OPENMP=OFF' '-DENGINE_ENABLE_CUDA_GRAPHS=ON' '-DENGINE_ENABLE_VULKAN=OFF' `
    '-DENGINE_ENABLE_METAL=OFF' '-DENGINE_ENABLE_LLAMAFILE=ON' '-DENGINE_ENABLE_NATIVE_CPU=ON' `
    '-DENGINE_BUILD_TESTS=OFF' '-DENGINE_ENABLE_CPU_ALL_VARIANTS=ON' `
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures" '-DAUDIOCPP_VERSION=v0.9.9-atelier-prepare' `
    '-DAUDIOCPP_DEPLOYMENT_BUILD=ON' '-DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF' `
    '-DAUDIOCPP_BUILD_C_API=ON' '-DAUDIOCPP_MODEL_SET=full' "-DCUDAToolkit_ROOT=$CudaRoot"
if ($LASTEXITCODE -ne 0) { throw 'Native configure failed' }
& $CMake --build $Build --config Release --parallel $Jobs --target audiocpp
if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
# Output bin is a candidate only. Use it with the matching CUDA toolkit runtime
# DLLs and its own ggml DLLs. Never mix ggml libraries from a different build.
