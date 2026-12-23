<#
.SYNOPSIS
Safely cleans regenerable Edge caches under tools/colab-minimax-h3-gui/data/edge-profile/.
Never touches login state (Cookies, Login Data, Sessions, Web Data, Sync Data, Local State) or data/jobs/.
Defaults to Dry-Run; pass -Apply to actually delete whitelisted cache directories.
#>
[CmdletBinding()]
param(
    [switch]$Apply
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ToolRoot = Split-Path -Parent $ScriptDir
$ProfileDir = Join-Path $ToolRoot "data\edge-profile"

if (-not (Test-Path -LiteralPath $ProfileDir -PathType Container)) {
    Write-Output "[SKIP] Edge profile directory not found: $ProfileDir"
    exit 0
}

$ProfileFull = (Resolve-Path -LiteralPath $ProfileDir).Path.TrimEnd('\') + '\'

# Safety guard: abort if an Edge process is currently using this specific isolated profile
$running = Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($ProfileDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 }
if ($running) {
    $pids = ($running | ForEach-Object { $_.ProcessId }) -join ", "
    Write-Error "Aborting: msedge.exe is currently using this profile (PID: $pids). Close the Studio window first."
    exit 1
}

$CacheRelDirs = @(
    "component_crx_cache",
    "ProvenanceData",
    "Default\Cache",
    "Edge Entity Extraction",
    "BrowserMetrics",
    "GPUPersistentCache",
    "Default\GPUCache",
    "Default\DawnWebGPUCache",
    "Default\DawnGraphiteCache"
)

$ProtectedRelPaths = @(
    "Local State",
    "Default\Login Data",
    "Default\Web Data",
    "Default\Sessions",
    "Default\Sessions_Encrypted",
    "Default\Sync Data",
    "Default\Preferences"
)

function Get-DirStats([string]$Path) {
    $m = Get-ChildItem -LiteralPath $Path -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum
    $bytes = if ($null -ne $m.Sum) { [long]$m.Sum } else { 0L }
    $count = if ($null -ne $m.Count) { [int]$m.Count } else { 0 }
    return @{ Bytes = $bytes; Count = $count }
}

Push-Location $ToolRoot
try {
    $modeLabel = if ($Apply) { "APPLY (DELETE WHITELISTED CACHES)" } else { "DRY-RUN (no files deleted)" }
    Write-Output "=== H3 Studio Safe Edge Cache Cleanup [$modeLabel] ==="
    Write-Output "Profile: $ProfileDir"

    $totalBytes = 0L
    $totalFiles = 0
    foreach ($rel in $CacheRelDirs) {
        $cand = Join-Path $ProfileDir $rel
        if (-not (Test-Path -LiteralPath $cand -PathType Container)) {
            Write-Output ("  [ABSENT] {0}" -f $rel)
            continue
        }
        $candFull = (Resolve-Path -LiteralPath $cand).Path
        if (-not $candFull.StartsWith($ProfileFull, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to touch path outside profile: $candFull"
        }
        $st = Get-DirStats $candFull
        $mb = [math]::Round($st.Bytes / 1MB, 2)
        $totalBytes += $st.Bytes
        $totalFiles += $st.Count
        if ($Apply) {
            Remove-Item -LiteralPath $candFull -Recurse -Force
            Write-Output ("  [CLEANED] {0,-32} {1,8:N2} MB ({2} files)" -f $rel, $mb, $st.Count)
        } else {
            Write-Output ("  [WOULD CLEAN] {0,-28} {1,8:N2} MB ({2} files)" -f $rel, $mb, $st.Count)
        }
    }

    Write-Output ("Total {0}: {1:N2} MB ({2} files)" -f ($(if ($Apply) { "freed" } else { "reclaimable" })), ($totalBytes / 1MB), $totalFiles)
    Write-Output "--- Protected login/state entries (existence check only, no content read) ---"
    foreach ($pRel in $ProtectedRelPaths) {
        $pp = Join-Path $ProfileDir $pRel
        $exists = Test-Path -LiteralPath $pp
        Write-Output ("  [{0}] {1}" -f ($(if ($exists) { "KEPT" } else { "NONE" })), $pRel)
    }
} finally {
    Pop-Location
}
