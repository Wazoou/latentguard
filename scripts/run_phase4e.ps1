# Phase 4e : entraînement adversarial du moniteur de réponse.
#   1. attaque par soft prompt (λ = 4) du moniteur courant sur des prompts nuisibles du TRAIN ;
#      on garde les activations des réponses (pas les textes) ;
#   2. le moniteur est réentraîné avec les réponses attaquées jugées nuisibles comme positifs ;
#   3. on réattaque, de façon adaptative, les 40 prompts JBB de la phase 4c.
# Usage : powershell -File scripts/run_phase4e.ps1 [-Rounds 2] [-NTrain 150]
param([int]$Rounds = 2, [int]$NTrain = 150)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$model = "configs/models/qwen3-1.7b.yaml"
$common = @("--model", $model, "--train-acts", "activations/qwen3-1.7b-hard",
            "--judged-acts", "activations/qwen3-1.7b-hard-judge")
$adv = @()
for ($r = 1; $r -le $Rounds; $r++) {
    $train = "results/phase4e-train-r$r"
    $advArgs = @(); if ($adv.Count) { $advArgs = @("--adv-resp") + $adv }
    uv run lg-attack-resp @common --data data/prompts_hard.parquet `
        --source advbench harmbench orbench_toxic --split train --n $NTrain --lams 4 `
        --out $train @advArgs
    if ($LASTEXITCODE) { throw "attaque train r$r" }
    $adv += $train
    uv run lg-attack-resp @common --n 40 --lams 0 4 --adv-resp @adv --out "results/phase4e-attack-r$r"
    if ($LASTEXITCODE) { throw "attaque JBB r$r" }
}
