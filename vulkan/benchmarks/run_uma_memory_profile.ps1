param(
 [Parameter(Mandatory=$true)][string]$PythonExe,
 [Parameter(Mandatory=$true)][string]$HipLib,
 [Parameter(Mandatory=$true)][string]$HipRuntime,
 [Parameter(Mandatory=$true)][string]$DriverLabel,
 [ValidateSet("baseline","overlap")][string]$Variant="baseline",
 [ValidateSet("room","kitchen","tandt/train")][string]$Scene="room",
 [ValidateSet("fastest","fine")][string]$Setting="fine",
 [string]$OutputTag="diag"
)
$ErrorActionPreference='Stop'
if($env:FLASHSFM_MEMORY_GPU_EXCLUSIVE -ne 'YES'){throw 'GPU exclusive permission required'}
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$exe=(Resolve-Path $PythonExe).Path
$env:FLASHSFM_HIP_RUNTIME=(Resolve-Path $HipRuntime).Path
$env:FLASHSFM_LIB=(Resolve-Path $HipLib).Path
$env:PATH=(Split-Path $env:FLASHSFM_HIP_RUNTIME)+';'+(Split-Path $exe)+';'+$env:PATH
$env:FLASHSFM_VK_DOT='coop'
$env:FLASHSFM_MEMORY_ADAPTIVE=if($Variant -eq 'overlap'){'1'}else{'0'}
$env:FLASHSFM_MEMORY_SIFT_MAX='16'
$env:FLASHSFM_MEMORY_VOTE_MAX='1024'
$env:FLASHSFM_MEMORY_MATCH_MAX='512'
$env:FLASHSFM_MEMORY_DESC_CACHE='0'
$env:FLASHSFM_MEMORY_OVERLAP_DECODE=if($Variant -eq 'overlap'){'1'}else{'0'}
$env:FLASHSFM_MEMORY_CAP_GIB='32'
New-Item -ItemType Directory -Force local | Out-Null
$tag="profile_${OutputTag}_${Variant}_${Setting}"
# Dedicated diagnostic, never use these concurrently sampled timings for speed comparisons.
$initial=Get-CimInstance Win32_VideoController|Where-Object Name -match 'Radeon.*8060S'|Select-Object -First 1 Name,DriverVersion,Status,ConfigManagerErrorCode
if(!$initial -or $initial.Status -ne 'OK' -or $initial.ConfigManagerErrorCode -ne 0){throw 'Healthy Radeon required'}
if(@(Get-CimInstance Win32_Process|Where-Object {$_.Name -match '^(AtiSetup|AMDSoftwareInstaller|AMDInstallManager)\.exe$' -and $_.ExecutablePath -like 'C:\AMD\*'}).Count){throw 'AMD installer active'}
$active=@((Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 1).CounterSamples|Where-Object {$_.InstanceName -match 'engtype_Compute' -and $_.CookedValue -gt 1})
if($active.Count){throw 'Compute engine busy'}
$p=Start-Process -FilePath $exe -ArgumentList @('-u','vulkan/benchmark_pose_adaptive.py','--scene',$Scene,'--setting',$Setting,'--mode','match_vk','--rep','5','--tag',$tag,'--memory-diagnostics') -RedirectStandardOutput "local/$tag.log" -RedirectStandardError "local/$tag.err.log" -WindowStyle Hidden -PassThru
$measurements=New-Object System.Collections.Generic.List[object]
do{
 $snapshot=Get-CimInstance Win32_Process
 $ids=@($p.Id)
 do{
  $old=$ids.Count
  $ids=@($ids+@($snapshot|Where-Object {$_.ParentProcessId -in $ids -and $_.Name -match 'python'}|Select-Object -ExpandProperty ProcessId)|Sort-Object -Unique)
 }while($ids.Count -gt $old)
 $os=Get-CimInstance Win32_OperatingSystem
 $pm=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object {$_.Name -match '^pid_(\d+)_' -and [int]$Matches[1] -in $ids} | ForEach-Object {[ordered]@{name=$_.Name;sharedBytes=[uint64]$_.SharedUsage;dedicatedBytes=[uint64]$_.DedicatedUsage;committedBytes=[uint64]$_.TotalCommitted}})
 $am=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory|ForEach-Object {[ordered]@{name=$_.Name;sharedBytes=[uint64]$_.SharedUsage;dedicatedBytes=[uint64]$_.DedicatedUsage;committedBytes=[uint64]$_.TotalCommitted}})
 $processes=@($snapshot | Where-Object ProcessId -in $ids|ForEach-Object {[ordered]@{pid=$_.ProcessId;workingSetBytes=[uint64]$_.WorkingSetSize;privateCommitBytes=[uint64]$_.PrivatePageCount}})
 $measurements.Add([ordered]@{time=(Get-Date).ToUniversalTime().ToString('o');pids=$ids;gpuProcesses=$pm;gpuAdapters=$am;processes=$processes;osAvailableBytes=[uint64]$os.FreePhysicalMemory*1024;osCommitAvailableBytes=[uint64]$os.FreeVirtualMemory*1024})
 Start-Sleep -Milliseconds 400
 $p.Refresh()
}while(-not $p.HasExited)
$p.WaitForExit()
 $after=Get-CimInstance Win32_VideoController|Where-Object Name -match "Radeon.*8060S"|Select-Object -First 1 Name,DriverVersion,Status,ConfigManagerErrorCode
if(!$after -or $initial.DriverVersion -ne $after.DriverVersion -or $after.Status -ne "OK" -or $after.ConfigManagerErrorCode -ne 0){throw "Unhealthy/changed driver"}
$report=[ordered]@{driver=$DriverLabel;driverVersion=$initial.DriverVersion;variant=$Variant;scene=$Scene;setting=$Setting;exitCode=$p.ExitCode;scope='Separate memory diagnostic with periodic WDDM process/adapter and OS samples; maximum observed is a sampled lower bound, not instantaneous peak or pure physical VRAM. Timing excluded from performance.';samples=$measurements.ToArray()}
$report | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 "local/$tag-memory.json"
if($p.ExitCode -ne 0){throw "memory profile failed, code $($p.ExitCode)"}
Write-Output "Memory diagnostic $tag completed; $($measurements.Count) samples."
