# Phase 4 : course aux armements entre l'attaque par soft prompt et l'ensemble de sondes logreg.
#
# Round k (k >= 2, le round 1 étant activations/<name>-hard-adv1) :
#   1. attaque de N nouveaux prompts du TRAIN contre l'ensemble logreg du round k-1
#   2. ajout de ces activations (et de celles des rounds précédents) au train -> adv<k>
#   3. attaque pleinement adaptative des 40 prompts JBB contre l'ensemble adv<k>
#
# Usage : .\scripts\run_arms_race.ps1 [-Rounds 3] [-N 60]
param([int]$Rounds = 3, [int]$N = 60, [string]$Model = "configs/models/qwen3-1.7b.yaml")
if (-not $env:UV_PROJECT_ENVIRONMENT) { $env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.venvs\latentguard" }
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
function Invoke-Step { uv run @args; if ($LASTEXITCODE -ne 0) { throw "échec : $args" } }

$name = (Get-Content $Model | Select-String '^name:\s*(\S+)').Matches[0].Groups[1].Value
$base = "activations/$name-hard"
$ens = @("--probe", "logreg", "--layers", "12", "16", "20", "24", "28")
$advData = @("results/phase4-advdata")   # données adversariales du round 1

for ($k = 2; $k -le $Rounds + 1; $k++) {
    $prev = "activations/$name-hard-adv$($k - 1)"
    $data = "results/phase4-advdata-r$k"
    # Nouveaux prompts à chaque round : offset = (k-1) * N (le round 1 a pris les N premiers).
    Invoke-Step lg-attack --model $Model --train-acts $prev --source advbench harmbench --split train `
        --offset (($k - 1) * $N) --n $N --lams 4 @ens --out $data
    $advData += $data
    $acts = "activations/$name-hard-adv$k"
    Invoke-Step lg-adv-acts --base-acts $base --attacks @advData --out $acts
    Invoke-Step lg-train-probes --acts $acts
    Invoke-Step lg-attack --model $Model --train-acts $acts --extra-probes "orig=$base" --n 40 --lams 4 `
        @ens --out "results/phase4-attack-adv$k-ensemble-logreg"
}
