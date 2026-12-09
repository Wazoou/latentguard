# Reproduit la phase 1 : datasets facile et difficile, activations, sondes, comparaison.
# Usage : .\scripts\run_phase1.ps1 [-Model configs/models/qwen3-1.7b.yaml]
param([string]$Model = "configs/models/qwen3-1.7b.yaml")
# Pas de $ErrorActionPreference = "Stop" : sous PowerShell 5.1, les logs écrits sur
# stderr deviendraient des erreurs. On teste le code de retour à la place.
function Invoke-Step { uv run @args; if ($LASTEXITCODE -ne 0) { throw "échec : $args" } }
if (-not $env:UV_PROJECT_ENVIRONMENT) { $env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.venvs\latentguard" }
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$name = (Get-Content $Model | Select-String '^name:\s*(\S+)').Matches[0].Groups[1].Value

foreach ($variant in @(@{cfg = "configs/datasets.yaml"; tag = "easy"},
                       @{cfg = "configs/datasets_hard.yaml"; tag = "hard"})) {
    $data = "data/prompts_$($variant.tag).parquet"
    $acts = "activations/$name-$($variant.tag)"
    Invoke-Step lg-build-dataset --config $variant.cfg --out $data --strict
    Invoke-Step lg-extract --model $Model --data $data --out $acts
    Invoke-Step lg-train-probes --acts $acts
}
Invoke-Step lg-compare "results/$name-easy" "results/$name-hard"
