# ==========================================
# 一键打外发便携压缩包（不含任何个人账号 Token / 本地视频任务 / .venv）
# 运行完成后生成 tools/colab-minimax-h3-gui/dist/Colab-MiniMax-H3-Studio-Portable.zip
# ==========================================
param(
    [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$BridgeRoot = Join-Path $WorkspaceRoot "tools\colab-bridge"
$DistDir = Join-Path $ScriptDir "dist"
$StageDir = Join-Path $DistDir "stage\Colab-MiniMax-H3-Studio"

if (-not $OutZip) {
    $OutZip = Join-Path $DistDir "Colab-MiniMax-H3-Studio-Portable.zip"
}

Push-Location $ScriptDir
try {
    if (Test-Path (Join-Path $DistDir "stage")) {
        Remove-Item (Join-Path $DistDir "stage") -Recurse -Force
    }
    New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

    foreach ($file in @("README.md", "requirements.txt", "install.ps1", "create-shortcut.ps1", "run-gui.vbs", "run.ps1", "stop.ps1")) {
        if (Test-Path (Join-Path $ScriptDir $file)) {
            Copy-Item (Join-Path $ScriptDir $file) -Destination (Join-Path $StageDir $file) -Force
        }
    }

    New-Item -ItemType Directory -Path (Join-Path $StageDir "config") -Force | Out-Null
    $ExampleCfg = Join-Path $ScriptDir "config\config.example.json"
    if (Test-Path $ExampleCfg) {
        Copy-Item $ExampleCfg -Destination (Join-Path $StageDir "config\config.example.json") -Force
    }

    New-Item -ItemType Directory -Path (Join-Path $StageDir "src") -Force | Out-Null
    Copy-Item (Join-Path $ScriptDir "src\*") -Destination (Join-Path $StageDir "src") -Recurse -Force
    Get-ChildItem -Path $StageDir -Filter "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force

    # 内置零个人数据的 colab-bridge 纯源码骨架（他人电脑无工作区也可安装绑号）
    if (Test-Path (Join-Path $BridgeRoot "src")) {
        $VendorSrc = Join-Path $StageDir "vendor\colab-bridge\src"
        $VendorCfg = Join-Path $StageDir "vendor\colab-bridge\config"
        New-Item -ItemType Directory -Path $VendorSrc -Force | Out-Null
        New-Item -ItemType Directory -Path $VendorCfg -Force | Out-Null
        Copy-Item (Join-Path $BridgeRoot "src\*.py") -Destination $VendorSrc -Force
        if (Test-Path (Join-Path $BridgeRoot "config\config.example.json")) {
            Copy-Item (Join-Path $BridgeRoot "config\config.example.json") -Destination (Join-Path $VendorCfg "config.example.json") -Force
        }
    }

    if (Test-Path $OutZip) { Remove-Item $OutZip -Force }
    Compress-Archive -Path "$StageDir\*" -DestinationPath $OutZip -CompressionLevel Optimal
    Remove-Item (Join-Path $DistDir "stage") -Recurse -Force
    Write-Host "[+] 已生成干净便携外发包: $OutZip" -ForegroundColor Green
} finally {
    Pop-Location
}
