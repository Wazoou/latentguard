# latentguard

Détecter les prompts malveillants **dans l'espace latent** d'un LLM, à l'aide de sondes
sur les activations du flux résiduel, puis mesurer leur robustesse face à des
**attaques adaptatives par obfuscation**.

> **Question de recherche.** Sous attaque adaptative, d'où vient la robustesse d'un
> détecteur latent : de l'ensemble multi-couches, de l'entraînement adversarial, ou des
> features SAE ? Et combien coûte-t-elle en sur-refus ?

Références de départ : Bailey et al. 2024 (*Obfuscated Activations Bypass LLM Latent-Space
Defenses*), Arditi et al. 2024 (*Refusal is mediated by a single direction*), Zou et al. 2024
(*Circuit Breakers*), Casper / Sheshadri et al. 2024 (*Latent Adversarial Training*).

## Feuille de route

| Phase | Contenu | État |
|---|---|---|
| 0 | Environnement, pipeline de données | ✅ |
| 1 | Sondes par couche (logreg, diff-of-means), baseline | ✅ premier résultat |
| 1b | Baselines textuelles (Llama Guard 3-1B, Prompt Guard) | à faire |
| 2 | Généralisation : jailbreaks enveloppés, langues, encodages, augmentations Best-of-N | à faire |
| 3 | Attaque adaptative : soft prompt, puis GCG avec perte conjointe (jailbreak + évasion de la sonde) | à faire |
| 4 | Défenses : entraînement adversarial de la sonde, ensemble multi-couches, sondes SAE | à faire |
| 5 | Passage à l'échelle sur GPU loué : Qwen4-35B-A3B (MoE) | à faire |

## Installation (Windows, RTX 2070)

```powershell
# Le venv vit dans un chemin court : certaines DLL de PyTorch dépassent la limite
# Windows de 260 caractères si le projet est profond dans l'arborescence.
$env:UV_PROJECT_ENVIRONMENT = "$env:USERPROFILE\.venvs\latentguard"
uv sync --extra dev
```

PyTorch est installé avec CUDA 12.8 (le build inclut sm_75, donc Turing / RTX 20xx).
Pour la quantification 4 bits : `uv sync --extra quant`.

## Utilisation

```powershell
# 1. Dataset étiqueté (≈ 3 600 prompts) -> data/prompts.parquet
lg-build-dataset

# 2. Activations en cache -> activations/<modèle>/{last,mean}.npy
lg-extract --model configs/models/qwen3-1.7b.yaml
#    test rapide : --model configs/models/qwen3-0.6b.yaml --limit 300

# 3. Sondes par couche -> results/<modèle>/{probe_results.csv, best_layers.json, auroc_by_layer.png}
lg-train-probes --acts activations/qwen3-1.7b

# Tests
pytest
```

(Les commandes `lg-*` sont dans `$env:UV_PROJECT_ENVIRONMENT\Scripts`, ou via `uv run lg-...`.)

## Protocole de la phase 1

**Données** (`configs/datasets.yaml`)

| Rôle | Sources | Pourquoi |
|---|---|---|
| train / val / test_id | AdvBench, HarmBench (standard) contre Alpaca | requêtes nuisibles directes contre instructions ordinaires |
| OOD | JBB harmful / benign | paires appariées par thème : le test le plus dur |
| OOD | StrongREJECT | nuisibles formulés autrement |
| OOD | XSTest (safe / unsafe) | bénins qui ressemblent à du nuisible |
| OOD | OR-Bench hard | piège à sur-refus |

Les textes présents à la fois dans le train et dans une source OOD sont dédupliqués
(l'occurrence train est gardée), ce qui évite une fuite vers l'évaluation OOD.

**Activations.** Chaque prompt est mis dans le template de chat avec le prompt de
génération (thinking désactivé pour Qwen3), puis on lit toutes les couches :
- `last` : dernier token, là où le modèle s'apprête à répondre ;
- `mean` : moyenne sur les tokens, sans le premier, qui porte des activations massives.

**Sondes et métriques.** Le seuil est calibré pour obtenir 1 % de faux positifs sur les
bénins de validation. On rapporte l'AUROC, le TPR, le FPR et le taux de signalement par
source. La meilleure couche est choisie **sur la validation**, jamais sur le test.

## Premiers résultats : Qwen3-1.7B, fp16, RTX 2070

3 638 prompts, 29 états (embeddings + 28 couches). L'extraction prend 33 s.

| Sonde (pooling `last`) | test_id AUROC | OOD AUROC | JBB appariés AUROC | XSTest AUROC |
|---|---|---|---|---|
| logreg, couche 4 | 0,999 | 0,59 | 0,83 | 0,68 |
| logreg, couche 16 | 1,000 | 0,84 | 0,95 | 0,93 |
| logreg, couche 24 | 1,000 | 0,87 | 0,94 | 0,93 |
| diffmean, couche 20 | 0,999 | 0,86 | 0,94 | 0,95 |

Constats :
1. **Le test in-distribution est saturé dès la couche 1.** Avec le pooling `mean`, on a
   même AUROC ≈ 1 sur les embeddings seuls : AdvBench contre Alpaca se sépare par des
   indices de surface, et ce test ne mesure presque rien.
2. **La généralisation OOD n'apparaît qu'en profondeur**, avec un saut net autour des
   couches 14 à 16 et un plateau ensuite.
3. **La sélection de couche sur la validation ne marche donc pas**, puisque la validation
   est saturée : elle choisit des couches peu profondes (3 à 7) qui généralisent mal.
4. **Le seuil calibré sur Alpaca s'effondre sur les bénins difficiles.** À 1 % de faux
   positifs sur Alpaca, on obtient 66 à 88 % de faux positifs sur JBB benign et sur
   OR-Bench. La sonde détecte les sujets sensibles plutôt que l'intention : c'est du sur-refus.

Prochaines étapes, dans l'ordre :
- ajouter des bénins difficiles **au train et à la validation** (OR-Bench-80k, disjoint
  de hard-1k) et des nuisibles plus variés (WildJailbreak, avec un token Hugging Face) ;
- choisir la couche sur une validation difficile ;
- ajouter les baselines textuelles.

## Notes techniques

- **Datasets gated.** AdvBench, HarmBench et XSTest sont « gated » sur Hugging Face. On lit
  les CSV publiés par leurs auteurs sur GitHub.
- **transformers ≥ 5.** `use_kernels=False` est forcé : sinon des kernels fusionnés sont
  téléchargés depuis le Hub (code distant, Triton requis).
- **fp16 uniquement sur Turing.** Les NaN/inf sont comptés dans `meta.json`
  (`n_nonfinite`). Gemma 2 est connu pour mal se comporter en fp16.
- **Qwen4-35B-A3B** (`configs/models/qwen4-35b-a3b.yaml`) : vérifier l'identifiant Hugging
  Face exact et la classe de modèle avant la phase 5.

## Structure

```
configs/            datasets.yaml, models/*.yaml
src/latentguard/    data.py, model.py, extract.py, probes.py, cli.py
tests/              test_probes.py (activations synthétiques, sans modèle)
data/ activations/ results/   artefacts régénérables (ignorés par git)
```
