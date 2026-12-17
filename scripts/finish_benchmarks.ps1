# Run after benchmark_routing.py and profile_spark.py have completed on Windows.
param(
    [Parameter(Mandatory)][string]$LinuxPython,
    [string]$LinuxUser = 'dacn'
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location (Split-Path $PSScriptRoot)
$base = 'data/processed'
$graph = Get-ChildItem "$base/routing_benchmark/*/run.json" | Sort-Object FullName | Select-Object -Last 1
$profile = Get-ChildItem "$base/spark_diagnostics/*/run.json" | Sort-Object FullName | Select-Object -Last 1
$meta = Get-Content $graph.FullName -Raw | ConvertFrom-Json
$win = Get-Content $profile.FullName -Raw | ConvertFrom-Json
$services = 'data/validation/hcmgis/v1/services_v1.parquet'
if ($win.run -ne $graph.Directory.Name -or $meta.sites -ne 1887 -or
    $meta.services_sha256 -ne (Get-FileHash $services).Hash -or
    $win.checks -ne 'PASS' -or $meta.checks -ne 'PASS') { throw 'Check Windows references' }
wsl.exe -u $LinuxUser -- $LinuxPython -u scripts/compare_wsl.py
wsl.exe -u $LinuxUser -- $LinuxPython -u scripts/scale_linux.py
.venv/Scripts/python.exe -X utf8 scripts/check_routing_inputs.py --data "$base/accessibility" --services $services --out "$base/pedestrian_routing/input_audit_v1.json"
.venv/Scripts/python.exe -X utf8 scripts/chapter05.py --services $services
$vertex = Get-ChildItem "$base/pedestrian_routing/*/run.json" | Sort-Object FullName | Select-Object -Last 1
.venv/Scripts/python.exe -X utf8 scripts/audit_network.py --run $vertex.DirectoryName
.spark-env/Scripts/python.exe -X utf8 scripts/compare_snapping.py --run $vertex.DirectoryName
$snap = Get-ChildItem "$base/snapping_comparison/*/checks.json" | Sort-Object FullName | Select-Object -Last 1
.venv/Scripts/python.exe -X utf8 scripts/endpoint_effects.py $snap.DirectoryName
Write-Output 'ALL RUNS COMPLETE'
