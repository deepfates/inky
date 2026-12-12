# Start Inky on Windows. Usage: .\start.ps1 [--network]
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Port = if ($env:PORT) { $env:PORT } else { "8765" }
$BindHost = if ($env:HOST) { $env:HOST } else { "127.0.0.1" }

foreach ($arg in $args) {
  if ($arg -in @("--network", "--lan", "-Network")) {
    $BindHost = "0.0.0.0"
  }
}

Write-Host "Starting Inky on http://${BindHost}:${Port} ..."
if ($BindHost -eq "0.0.0.0") {
  $lan = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.PrefixOrigin -in @("Dhcp", "Manual") -and $_.IPAddress -notlike "169.254.*" } |
    Select-Object -First 1 -ExpandProperty IPAddress
  if ($lan) {
    Write-Host "  LAN / iPad / iPhone: http://${lan}:${Port}"
  }
  if (Get-Command tailscale -ErrorAction SilentlyContinue) {
    $ts = tailscale ip -4 2>$null | Select-Object -First 1
    if ($ts) {
      Write-Host "  Tailscale:           http://${ts}:${Port}"
    }
  }
}

Set-Location (Join-Path $RootDir "backend")
& .\.venv\Scripts\uvicorn.exe server:app --host $BindHost --port $Port
