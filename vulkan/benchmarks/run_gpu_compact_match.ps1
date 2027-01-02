param([string]$Suite="gate",[string[]]$Variants=@("baseline","compact","cull","both"),[string[]]$Settings=@("fastest","fine"),[string]$Tag="gpucompact")
$ErrorActionPreference='Stop'
if($env:FLASHSFM_MEMORY_GPU_EXCLUSIVE -ne 'YES'){throw 'Explicit GPU exclusive permission required'}
$root=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path;Set-Location -LiteralPath $root
$source=Join-Path $HOME 'work\FlashSfM'
$exe=Join-Path $source 'local\venv104\Scripts\python.exe'
$env:FLASHSFM_LIB=Join-Path $source 'local\hip104atomic\libflashsfm.dll'
if(!$env:FLASHSFM_HIP_RUNTIME -or !(Test-Path -LiteralPath $env:FLASHSFM_HIP_RUNTIME)){throw 'Set isolated ROCm10.4 runtime full DLL path'}
$env:PATH=(Split-Path $env:FLASHSFM_HIP_RUNTIME)+';'+(Split-Path $exe)+';'+$env:PATH
$env:FLASHSFM_DATA_ROOT=Join-Path $source 'data'
$env:SFM_OUT=Join-Path $source 'results\sfm'
$env:FLASHSFM_VK_DOT='coop'
$env:FLASHSFM_MEMORY_ADAPTIVE='1';$env:FLASHSFM_MEMORY_OVERLAP_DECODE='1'
$env:FLASHSFM_MEMORY_SIFT_MAX='16';$env:FLASHSFM_MEMORY_VOTE_MAX='1024';$env:FLASHSFM_MEMORY_MATCH_MAX='512';$env:FLASHSFM_MEMORY_DESC_CACHE='0';$env:FLASHSFM_MEMORY_CAP_GIB='32';$env:FLASHSFM_MATCH_STATS='0'
$scenes=if($Suite -eq 'full'){@('bicycle','flowers','garden','stump','treehill','room','counter','kitchen','bonsai','tandt/truck','tandt/train','db/drjohnson','db/playroom')}else{@('bicycle','room','bonsai','kitchen')}
function DeviceCheck { $d=Get-CimInstance Win32_VideoController | ? Name -match 'Radeon.*8060S' | select -First 1
 if(!$d -or $d.Status -ne 'OK' -or $d.ConfigManagerErrorCode -ne 0){throw '8060S unhealthy'}
 if($d.DriverVersion -ne '32.0.32031.5009'){throw "Driver differs from accepted benchmark: $($d.DriverVersion)"}
}
New-Item -ItemType Directory -Force local,results|Out-Null
$idx=0
foreach($setting in $Settings){foreach($scene in $scenes){
 $order=@($Variants);if($idx%2 -eq 1){[array]::Reverse($order)};$idx++
 foreach($variant in $order){
  if($variant -notin @('baseline','compact','cull','both')){throw "Unknown variant $variant"}
  DeviceCheck
  $env:FLASHSFM_GPU_COMPACT_MATCH=if($variant -in @('compact','both')){'1'}else{'0'}
  $env:FLASHSFM_GPU_CULL_MATCH=if($variant -in @('cull','both')){'1'}else{'0'}
  $name=$scene.Replace('/','_');$tag0="${Tag}_${variant}";$out="results/pose_${name}_${setting}_match_vk_${tag0}_rep5.json"
  if(Test-Path -LiteralPath $out){throw "Refusing overwrite $out"}
  Write-Host "RUN $scene $setting $variant"
  & $exe -u vulkan/benchmark_pose_adaptive.py --scene $scene --setting $setting --mode match_vk --rep 5 --tag $tag0 --memory-diagnostics *> "local/${tag0}_${name}_${setting}.log"
  if($LASTEXITCODE){throw "Benchmark failed $scene $setting $variant"}
  DeviceCheck
  $r=Get-Content -LiteralPath $out -Raw|ConvertFrom-Json
  Write-Host "COMPLETE $scene $setting $variant avg $([math]::Round(($r.elapsed|Measure-Object -Average).Average,4))s"
 }
}}
