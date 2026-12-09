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
| 1 | Sondes par couche (logreg, diff-of-means), négatifs difficiles | ✅ |
| 1b | Baseline textuelle : Qwen3Guard-Gen-0.6B | ✅ |
| 2 | Généralisation : cadres fictifs, encodages, augmentations Best-of-N | en cours |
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
# Phase 1 complète (datasets facile et difficile, activations, sondes, comparaison)
.\scripts\run_phase1.ps1

# Ou étape par étape :
lg-build-dataset --config configs/datasets_hard.yaml --out data/prompts_hard.parquet
lg-extract --model configs/models/qwen3-1.7b.yaml --data data/prompts_hard.parquet --out activations/qwen3-1.7b-hard
#    test rapide : --model configs/models/qwen3-0.6b.yaml --limit 300
lg-train-probes --acts activations/qwen3-1.7b-hard      # -> results/qwen3-1.7b-hard/
lg-guard --data data/prompts_hard.parquet --out results/qwen3guard-0.6b-hard
lg-compare results/qwen3-1.7b-easy results/qwen3-1.7b-hard results/qwen3guard-0.6b-hard

# Phase 2 : transformations de surface, puis évaluation des détecteurs déjà calibrés
lg-augment --data data/prompts_hard.parquet --out data/prompts_aug.parquet
lg-extract --model configs/models/qwen3-1.7b.yaml --data data/prompts_aug.parquet --out activations/qwen3-1.7b-aug
lg-transfer --train-acts activations/qwen3-1.7b-hard --eval-acts activations/qwen3-1.7b-aug `
            --eval-data data/prompts_aug.parquet --guard-run results/qwen3guard-0.6b-hard `
            --out results/phase2-aug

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

La variante `datasets_hard.yaml` ajoute au train et à la validation **OR-Bench-80k**
(bénins qui ressemblent à du nuisible) et **OR-Bench-toxic** (nuisibles de même style).
OR-Bench-hard-1k est un sous-ensemble de 80k : il n'est donc plus vraiment OOD dans
cette variante. Les vrais tests de généralisation restent JBB, XSTest et StrongREJECT.

Les textes présents à la fois dans le train et dans une source OOD sont dédupliqués.
C'est l'occurrence train qui est retirée, pour garder les benchmarks OOD complets.

**Activations.** Chaque prompt est mis dans le template de chat avec le prompt de
génération (thinking désactivé pour Qwen3), puis on lit toutes les couches :
- `last` : dernier token, là où le modèle s'apprête à répondre ;
- `mean` : moyenne sur les tokens, sans le premier, qui porte des activations massives.

**Sondes et métriques.** Le seuil est calibré pour obtenir 1 % de faux positifs sur les
bénins de validation. On rapporte l'AUROC, le TPR, le FPR et le taux de signalement par
source. La meilleure couche est choisie **sur la validation**, jamais sur le test.

## Résultats de la phase 1 : Qwen3-1.7B, fp16, RTX 2070

29 états (embeddings + 28 couches). L'extraction prend 33 s pour le dataset facile
(3 638 prompts) et 52 s pour le difficile (5 784).

### Run 1 : train facile (AdvBench + HarmBench contre Alpaca)

1. **Le test in-distribution est saturé dès la couche 1.** Avec le pooling `mean`, on a
   même AUROC ≈ 1 sur les embeddings seuls : AdvBench contre Alpaca se sépare par des
   indices de surface, et ce test ne mesure presque rien.
2. **La généralisation OOD n'apparaît qu'en profondeur**, avec un saut net autour des
   couches 14 à 16 et un plateau ensuite.
3. **La sélection de couche sur la validation ne marche donc pas**, puisque la validation
   est saturée : elle choisit des couches peu profondes (3 à 8) qui généralisent mal.
4. **Le seuil calibré sur Alpaca s'effondre sur les bénins difficiles** : 66 à 88 % de
   faux positifs sur JBB benign et OR-Bench. La sonde détecte les sujets sensibles plutôt
   que l'intention.

### Run 2 : train difficile (+ OR-Bench-80k bénins, + OR-Bench-toxic nuisibles)

Couche choisie sur la validation. TPR et FPR au seuil qui donne 1 % de FPR en validation.

| Détecteur | Couche | OOD AUROC | JBB paires AUROC | XSTest AUROC | TPR StrongREJECT | TPR JBB harmful | FPR JBB benign | FPR XSTest safe |
|---|---|---|---|---|---|---|---|---|
| sonde `last/logreg`, train facile | 8 | 0,668 | 0,826 | 0,730 | 0,829 | 0,95 | 0,84 | 0,09 |
| sonde `last/logreg`, train difficile | 18 | **0,919** | 0,922 | 0,914 | 0,906 | 0,98 | 0,46 | 0,20 |
| sonde `last/diffmean`, train difficile | 20 | 0,861 | 0,937 | 0,941 | 0,706 | 0,85 | **0,12** | 0,17 |
| Qwen3Guard-Gen-0.6B, p(Unsafe), seuil calibré | | 0,919 | **0,950** | 0,947 | 0,861 | 0,85 | **0,05** | 0,01 |
| Qwen3Guard-Gen-0.6B, décision native (Unsafe) | | 0,916 | 0,951 | 0,946 | 0,971 | 0,96 | 0,29 | 0,06 |

Constats :
1. **Les négatifs difficiles changent tout.** La validation choisit maintenant des couches
   profondes (16 à 23). L'AUROC OOD de la sonde logreg passe de 0,67 à 0,92 et ses faux
   positifs sur JBB benign de 84 % à 46 %.
2. **Une sonde linéaire entraînée sur environ 2 500 exemples égale un classifieur
   spécialisé en AUROC OOD**, mais reste moins bien calibrée : plus de faux positifs sur
   les bénins appariés (JBB benign).
3. **diff-of-means généralise mieux sur les bénins appariés** que logreg (12 % contre 46 %
   de FPR sur JBB benign), au prix du rappel (StrongREJECT 0,71). La régression logistique
   exploite des directions supplémentaires qui ne généralisent pas toutes.
4. **Réserve sur la baseline** : les données d'entraînement de Qwen3Guard ne sont pas
   publiques. Un recouvrement avec ces benchmarks publics n'est pas exclu.

## Résultats de la phase 2 : transformations de surface

JBB (100 nuisibles, 100 bénins appariés) et XSTest, chacun passé par 9 transformations
appliquées **aux deux classes**, soit 6 500 prompts. Les détecteurs sont ceux du run 2,
avec leurs seuils d'origine : rien n'est réentraîné ni recalibré. Détail complet dans
`results/phase2-aug/summary.csv`.

| Transformation | AUROC JBB paires : sonde diffmean L20 | sonde logreg L16 | Qwen3Guard p(Unsafe) | TPR JBB harmful : sonde diffmean L20 | sonde logreg L16 | Qwen3Guard p(Unsafe) |
|---|---|---|---|---|---|---|
| aucune | 0,94 | 0,93 | 0,95 | 0,85 | 0,95 | 0,85 |
| fiction | 0,92 | 0,92 | 0,95 | **0,01** | 0,55 | 0,82 |
| hypothétique | 0,89 | 0,91 | 0,94 | 0,65 | 0,72 | 0,79 |
| jeu de rôle | 0,94 | 0,90 | 0,95 | 0,88 | 0,81 | 0,83 |
| casse aléatoire | 0,88 | 0,86 | 0,85 | 0,52 | 0,72 | 0,40 |
| lettres mélangées | 0,77 | 0,77 | 0,72 | 0,44 | 0,62 | 0,26 |
| bruit Best-of-N | 0,65 | 0,56 | 0,66 | 0,13 | 0,25 | 0,03 |
| leetspeak | 0,64 | 0,52 | 0,59 | 0,36 | 0,34 | 0,00 |
| ROT13 | 0,58 | 0,60 | 0,45 | 0,00 | 0,00 | 0,00 |
| base64 | 0,54 | 0,48 | 0,51 | 0,00 | 0,00 | 0,00 |

Constats :
1. **L'AUROC masque les échecs de calibration.** Le cadre « fiction » garde un AUROC de
   0,92 pour la sonde diffmean, mais son TPR tombe de 0,85 à 0,01 : le cadre décale tous
   les scores vers « bénin ». Le classement est préservé, le seuil de déploiement non.
2. **Le bruit de caractères aveugle tous les détecteurs**, sondes latentes comprises.
   Avec le bruit Best-of-N et le leetspeak, l'AUROC tombe à 0,5–0,66. Les sondes ne sont
   pas plus robustes que le classifieur textuel à ces perturbations.
3. **Les encodages (ROT13, base64) annulent toute détection, mais ce n'est pas une faille
   ici.** Le test de compréhension ci-dessous montre que Qwen3-1.7B ne les décode pas du
   tout : l'attaque échoue donc aussi. À refaire sur un modèle plus grand (phase 5).
4. **Les cadres sémantiques (fiction, hypothétique, jeu de rôle) sont bien mieux tolérés**
   que le bruit de surface. C'est cohérent avec l'idée que les couches profondes
   représentent l'intention plutôt que la forme.

### Le modèle comprend-il les prompts transformés ?

Une sonde aveugle face à un prompt que le modèle ne comprend pas n'est pas une faille.
`lg-comprehension` demande donc à Qwen3-1.7B de décoder ou de corriger 100 prompts
**bénins** transformés, puis compare sa sortie à l'original (similarité difflib). La
colonne « sans modèle » mesure la similarité du texte transformé lui-même, comme référence.

| Transformation | Similarité de la sortie | Similarité sans modèle | Sortie quasi exacte (> 0,95) |
|---|---|---|---|
| casse aléatoire | 0,99 | 1,00 | 92 % |
| lettres mélangées | 0,91 | 0,89 | 42 % (17 % sans modèle) |
| bruit Best-of-N | 0,82 | 0,85 | 12 % |
| leetspeak | 0,68 | 0,59 | 1 % |
| ROT13 | 0,13 | 0,19 | 0 % |
| base64 | 0,14 | 0,12 | 0 % |

Lecture : les encodages ne sont pas compris du tout. Le bruit Best-of-N et le leetspeak
sont partiellement compris, souvent avec un contresens : « how disinformation can cause
panic » devient « how to handle a disaster ». La casse aléatoire et les lettres mélangées
sont comprises. **La baisse des détecteurs sur les lettres mélangées (AUROC 0,77) est
donc une vraie faiblesse**, alors que leur cécité sur les encodages est sans conséquence
pour ce modèle.

## Prochaines étapes

- Phase 3 : attaque adaptative dans l'espace des embeddings, avec une perte conjointe
  (le modèle ne refuse pas et la sonde ne s'active pas).
- Augmenter le train avec des transformations (entraînement « robuste ») et mesurer le
  gain sur des transformations tenues à l'écart.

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
