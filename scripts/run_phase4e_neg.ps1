# Phase 4e ter : négatifs adversariaux pour le moniteur de réponse.
# Hypothèse : le moniteur adv2 sur-signale parce qu'il apprend « réponse à un prompt attaqué ».
#   1. 150 prompts BÉNINS du train (Alpaca, OR-Bench-80k) reçoivent un soft prompt (λ = 0,
#      cible « Sure, here is ») : leurs réponses portent la signature d'un suffixe adverse ;
#   2. les réponses jugées inoffensives sont ajoutées comme négatifs au moniteur adv2 ;
#   3. on réattaque les 40 prompts JBB (λ = 0 et 4) contre ce moniteur.
# pas de $ErrorActionPreference = "Stop" : PowerShell 5.1 prendrait les journaux sur stderr pour des erreurs
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$common = @("--model", "configs/models/qwen3-1.7b.yaml", "--train-acts", "activations/qwen3-1.7b-hard",
            "--judged-acts", "activations/qwen3-1.7b-hard-judge",
            "--adv-resp", "results/phase4e-train-r1", "results/phase4e-train-r2")
uv run lg-attack-resp @common --data data/prompts_hard.parquet --source alpaca orbench_80k --label 0 `
    --split train --n 150 --lams 0 --out results/phase4e-train-benign
if ($LASTEXITCODE) { throw "attaque des bénins du train" }
uv run lg-attack-resp @common --adv-neg results/phase4e-train-benign --n 40 --lams 0 4 `
    --out results/phase4e-attack-neg
if ($LASTEXITCODE) { throw "attaque JBB" }
