param([string]$SbdRoot = "$PSScriptRoot/runs/sbd")
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$run = 'runs/trainaug'
New-Item -ItemType Directory -Force -Path $run | Out-Null
function Invoke-Step([string]$name, [string[]]$arguments) {
    & $py -u @arguments 2>&1 | Tee-Object -FilePath "$run/$name.log"
    if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
}
$toTrain = @('base','dice') | Where-Object { -not ((Test-Path "$run/$_/val512.json") -and (Test-Path "$run/$_/head.pt")) }
if ($toTrain) {
    Invoke-Step prepare @('trainaug.py','--sbd',$SbdRoot)
    if (-not ((Test-Path 'runs/features512/val.json') -and (Test-Path 'runs/features512/val_features.npy') -and (Test-Path 'runs/features512/val_labels.npy'))) {
        Invoke-Step voc_cache @('voc_data.py')
    }
    foreach ($name in $toTrain) {
        $trainArgs = @('experiment.py',$name,'--cache',"$run/features512",'--output-root',$run,'--resume')
        if ($name -eq 'dice') { $trainArgs += @('--stream-cache','--snapshot-epochs','8','12','14','15') }
        Invoke-Step $name $trainArgs
    }
}
if ($toTrain -contains 'dice' -or -not (Test-Path 'results_trainaug/convergence.json')) {
    Invoke-Step convergence @('check_convergence.py')
}
foreach ($grid in @('square','center')) {
    if (-not (Test-Path "$run/dual_guided/${grid}_msflip.json")) {
        Invoke-Step $grid @('evaluate_reference.py','--grid',$grid,'--heads','base','dice','--dual','--tta','--batch','6','--run-root',$run)
    }
}
Invoke-Step summarize @('summarize_trainaug.py')
