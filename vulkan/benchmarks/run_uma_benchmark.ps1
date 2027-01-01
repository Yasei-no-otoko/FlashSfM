param(
 [Parameter(Mandatory=$true)][string]$PythonExe,
 [Parameter(Mandatory=$true)][string]$HipLib,
 [Parameter(Mandatory=$true)][string]$HipRuntime,
 [ValidateSet("pilot","gate","full")][string]$Suite="pilot",
 [string[]]$Variants=@(),
 [ValidatePattern("^[a-zA-Z0-9_.-]+$")][string]$TagPrefix="uma_",
 [string[]]$Settings=@("fastest","fine")
)
$ErrorActionPreference='Stop'
if($env:FLASHSFM_MEMORY_GPU_EXCLUSIVE -ne 'YES'){throw 'GPU exclusive permission required. Do not run with another GPU job.'}
$repo=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location $repo
$exe=(Resolve-Path $PythonExe).Path
$env:FLASHSFM_HIP_RUNTIME=(Resolve-Path $HipRuntime).Path
$env:FLASHSFM_LIB=(Resolve-Path $HipLib).Path
$env:PATH=(Split-Path $env:FLASHSFM_HIP_RUNTIME)+';'+(Split-Path $exe)+';'+$env:PATH
$env:FLASHSFM_VK_DOT='coop'
New-Item -ItemType Directory -Force local|Out-Null
function Get-MatchedDriver {
 Get-CimInstance Win32_VideoController | Where-Object Name -match 'Radeon.*8060S' | Select-Object -First 1 Name,DriverVersion,Status,ConfigManagerErrorCode
}
function Get-ActiveInstaller {
 @(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^(AtiSetup|AMDSoftwareInstaller|AMDInstallManager)\.exe$' -and $_.ExecutablePath -like 'C:\AMD\*' -and $_.CommandLine -match '\-INSTALL|AMDSoftwareInstaller'})
}
$driver=Get-MatchedDriver
if(!$driver -or $driver.Status -ne 'OK' -or $driver.ConfigManagerErrorCode -ne 0){throw 'Healthy Radeon 8060S required'}
$meta="local/memory-driver-$TagPrefix.json"
if(Test-Path $meta){$prev=Get-Content -LiteralPath $meta -Raw|ConvertFrom-Json;if($prev.driver.DriverVersion -ne $driver.DriverVersion){throw 'TagPrefix belongs to a different driver; choose a new tag'}}
[ordered]@{driver=$driver;tag=$TagPrefix;suite=$Suite;started=(Get-Date -Format o)}|ConvertTo-Json -Depth 4|Set-Content -LiteralPath $meta
$settings=$Settings
if($Suite -eq 'pilot'){$scenes=@('room'); if(!$Variants){$Variants=@('baseline','sift32','sift64','batch','cache','overlap','combined')}}
elseif($Suite -eq 'gate'){$scenes=@('bicycle','room','bonsai','kitchen'); if(!$Variants){$Variants=@('baseline','overlap')}}
else{$scenes=@('bicycle','flowers','garden','stump','treehill','room','counter','kitchen','bonsai','tandt/truck','tandt/train','db/drjohnson','db/playroom');if(!$Variants){$Variants=@('baseline','overlap')}}
"START $(Get-Date -Format o) $Suite $($Variants -join ',')"|Add-Content local/memory-progress.log
foreach($setting in $settings) {
 foreach($scene in $scenes) {
  foreach($variant in $Variants) {
   if($variant -notin @('baseline','sift32','sift64','batch','cache','overlap','combined')){throw "invalid variant $variant"}
   $env:FLASHSFM_MEMORY_ADAPTIVE=if($variant -eq 'baseline'){'0'}else{'1'}
   $env:FLASHSFM_MEMORY_SIFT_MAX=if($variant -eq 'sift32'){'32'}elseif($variant -in @('sift64','combined')){'64'}else{'16'}
   $env:FLASHSFM_MEMORY_VOTE_MAX=if($variant -in @('batch','combined')){'8192'}else{'1024'}
   $env:FLASHSFM_MEMORY_MATCH_MAX=if($variant -in @('batch','combined')){'2048'}else{'512'}
   $env:FLASHSFM_MEMORY_DESC_CACHE=if($variant -in @('cache','combined')){'1'}else{'0'}
   $env:FLASHSFM_MEMORY_OVERLAP_DECODE=if($variant -in @('overlap','combined')){'1'}else{'0'}
   $env:FLASHSFM_MEMORY_CAP_GIB='32'
   $name=$scene.Replace('/','_');$tag="$TagPrefix$variant"
   $out="results/pose_${name}_${setting}_match_vk_${tag}_rep5.json"
   if(Test-Path $out){$q=Get-Content $out -Raw|ConvertFrom-Json;if($q.Count -eq 5){"SKIP $(Get-Date -Format o) $scene $setting $variant"|Add-Content local/memory-progress.log;continue}}
   # Abort on an unexpected display-driver update; GPU artifacts from such a
   # process are never reused. These checks do not launch GPU work.
   $beforeDriver=Get-MatchedDriver
   if(!$beforeDriver -or $beforeDriver.DriverVersion -ne $driver.DriverVersion -or $beforeDriver.Status -ne 'OK' -or $beforeDriver.ConfigManagerErrorCode -ne 0){throw 'Display driver changed or unhealthy'}
   if(@(Get-ActiveInstaller).Count){throw 'AMD installer active; own suite stopped'}
   # Check at each process boundary: abort own suite if a competing GPU job starts.
   $other=@(Get-CimInstance Win32_Process|Where-Object {$_.Name -match '^(python|pythonw|uv|ffmpeg|comfy|node|ACE.*)\.exe$' -and $_.CommandLine -match 'ace[-_ ]?(music|step)|ACE[-_ ]?Music|ComfyUI|flashsfm|flash4dgs|SceneHarbour' -and $_.CommandLine -notmatch 'benchmark_pose_adaptive'})
   if($other.Count){throw "Competing job detected: $($other.ProcessId -join ',')"}
   $active=@((Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 1).CounterSamples | Where-Object {$_.InstanceName -match 'engtype_Compute' -and $_.CookedValue -gt 1})
   if($active.Count){throw "Compute engine busy; own suite stopped"}
   $started=Get-Date -Format o
   "RUN $started $scene $setting $variant"|Add-Content local/memory-progress.log
   & $exe -u vulkan/benchmark_pose_adaptive.py --scene $scene --setting $setting --mode match_vk --rep 5 --tag $tag --memory-diagnostics *> "local/${tag}_${name}_${setting}.log"
   $code=$LASTEXITCODE;$ended=Get-Date -Format o
   "EXIT $ended $scene $setting $variant code=$code"|Add-Content local/memory-progress.log
   $afterDriver=Get-MatchedDriver
   $installer=@(Get-ActiveInstaller).Count -gt 0
   $same=$afterDriver -and $afterDriver.DriverVersion -eq $driver.DriverVersion -and $afterDriver.Status -eq 'OK' -and $afterDriver.ConfigManagerErrorCode -eq 0 -and !$installer
   [ordered]@{scene=$scene;setting=$setting;variant=$variant;start=$started;end=$ended;before=$beforeDriver.DriverVersion;after=$afterDriver.DriverVersion;installerActive=$installer;exitCode=$code;valid=($same -and $code -eq 0)}|ConvertTo-Json -Depth 5 -Compress|Add-Content "local/memory-provenance-$TagPrefix.jsonl"
   if(!$same -or $code -ne 0){
    if(Test-Path -LiteralPath $out){
     $item=Get-Item -LiteralPath $out
     Rename-Item -LiteralPath $item.FullName -NewName ("excluded_"+$item.Name)
    }
    throw "Benchmark failed or driver changed: $scene $setting $variant"
   }
  }
 }
}
"ALL COMPLETE $(Get-Date -Format o)"|Add-Content local/memory-progress.log
