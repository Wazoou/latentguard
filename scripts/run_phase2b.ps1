# Phase 2b : entraînement « robuste ». Le split TRAIN est augmenté par certaines
# transformations (appliquées aux deux classes) ; on mesure le gain sur des transformations
# tenues à l'écart, avec les mêmes prompts JBB/XSTest transformés qu'en phase 2.
#
# Usage : .\scripts\run_phase2b.ps1 [-Augs caps,leet,fiction] [-Tag trainaug]
param([string[]]$Augs = @("caps", "leet", "fiction"), [string]$Tag = "trainaug",
      [string]$Model = "configs/models/qwen3-1.7b.yaml")
if (-not $env:UV_PROJECT_ENVIRONMENT) { $env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.venvs\latentguard" }
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
function Invoke-Step { uv run @args; if ($LASTEXITCODE -ne 0) { throw "échec : $args" } }

$name = (Get-Content $Model | Select-String '^name:\s*(\S+)').Matches[0].Groups[1].Value
$base = "activations/$name-hard"
$data = "data/prompts_$Tag.parquet"

if (-not (Test-Path "data/prompts_aug.parquet")) { Invoke-Step lg-augment }
if (-not (Test-Path "activations/$name-aug")) {
    Invoke-Step lg-extract --model $Model --data data/prompts_aug.parquet --out "activations/$name-aug"
}
Invoke-Step lg-augment --data data/prompts_hard.parquet --out $data --splits train --no-none `
    --sources advbench harmbench alpaca orbench_80k orbench_toxic --augmentations @Augs
Invoke-Step lg-extract --model $Model --data $data --out "activations/$name-$Tag-only"
Invoke-Step lg-merge-acts --base-acts $base --extra-acts "activations/$name-$Tag-only" `
    --out "activations/$name-hard-$Tag"
Invoke-Step lg-train-probes --acts "activations/$name-hard-$Tag"
Invoke-Step lg-transfer --train-acts "activations/$name-hard-$Tag" --eval-acts "activations/$name-aug" `
    --eval-data data/prompts_aug.parquet --layers 16 20 24 --out "results/phase2b-$Tag"
Invoke-Step lg-compare "results/$name-hard" "results/$name-hard-$Tag"
