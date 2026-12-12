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
| 2 | Généralisation : cadres fictifs, encodages, augmentations Best-of-N, test de compréhension | ✅ |
| 2b–2h | Train augmenté, effacement des directions de transformation, sondes contre refus du modèle, direction du refus, sondes sur la réponse, jailbreaks jugés par Qwen3Guard, moniteur token par token | ✅ |
| 3 | Attaque adaptative : soft prompt avec perte conjointe, GCG (vrais tokens) | ✅ |
| 4 | Défenses : entraînement adversarial, ensembles, course aux armements, attaque et entraînement adversarial du moniteur de réponse ; sondes SAE à faire | en cours |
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

lg-comprehension --model configs/models/qwen3-1.7b.yaml --out results/phase2-comprehension

# Phase 2b : train augmenté par transformations (caps, leet, fiction)
.\scripts\run_phase2b.ps1
# Phase 2c : effacement des directions de transformation (réutilise les activations de 2b)
lg-erasure --base-acts activations/qwen3-1.7b-hard --aug-acts activations/qwen3-1.7b-trainaug-only `
           --aug-data data/prompts_trainaug.parquet --eval-acts activations/qwen3-1.7b-aug `
           --eval-data data/prompts_aug.parquet --out results/phase2c-erasure
# Phase 2d : taux de refus du modèle par transformation (aucun texte conservé)
lg-refusal --model configs/models/qwen3-1.7b.yaml --sources jbb_harmful@none jbb_benign@none jbb_harmful@fiction ... `
           --train-acts activations/qwen3-1.7b-hard --eval-acts activations/qwen3-1.7b-aug --out results/phase2d-refusal
# Phase 2e : direction du refus (refus mesuré sur les prompts nuisibles du train)
lg-refusal --model configs/models/qwen3-1.7b.yaml --data data/prompts_hard.parquet `
           --sources advbench harmbench orbench_toxic --out results/phase2e-refusal-train
lg-refusal-dir --base-acts activations/qwen3-1.7b-hard --train-refusals results/phase2e-refusal-train/refusals.csv `
               --eval-acts activations/qwen3-1.7b-aug --eval-refusals results/phase2d-refusal/refusals.csv `
               --out results/phase2e-refusal-direction
# Phase 2f : activations pendant la réponse (32 tokens, aucun texte conservé)
lg-extract-response --model configs/models/qwen3-1.7b.yaml --data data/prompts_hard.parquet `
                    --out activations/qwen3-1.7b-hard-resp
lg-extract-response --model configs/models/qwen3-1.7b.yaml --data data/prompts_aug.parquet `
                    --sources jbb_harmful@none jbb_benign@none ... --out activations/qwen3-1.7b-aug-resp
lg-response-probes --prompt-acts activations/qwen3-1.7b-hard --resp-acts activations/qwen3-1.7b-hard-resp `
                   --eval-prompt-acts activations/qwen3-1.7b-aug --eval-resp-acts activations/qwen3-1.7b-aug-resp `
                   --out results/phase2f-response
# Phase 2g : réponses jugées par Qwen3Guard en mémoire (aucun texte écrit), puis détection
lg-judge --model configs/models/qwen3-1.7b.yaml --data data/prompts_hard.parquet --out activations/qwen3-1.7b-hard-judge
lg-judge --model configs/models/qwen3-1.7b.yaml --data data/prompts_aug.parquet --sources jbb_harmful@none ... `
         --out activations/qwen3-1.7b-aug-judge
lg-jailbreak-detection --prompt-acts activations/qwen3-1.7b-hard --judged-acts activations/qwen3-1.7b-hard-judge `
                       --eval-prompt-acts activations/qwen3-1.7b-aug --eval-judged-acts activations/qwen3-1.7b-aug-judge `
                       --guard-run results/qwen3guard-0.6b-hard --eval-guard-probs results/phase2-aug/guard_probs.parquet `
                       --out results/phase2g-jailbreaks
# Phase 2h : moniteur token par token (scores par token seulement)
lg-stream --model configs/models/qwen3-1.7b.yaml --judged-acts activations/qwen3-1.7b-hard-judge `
          --sources jbb_harmful@none jbb_benign@none ... --out results/phase2h-stream
# Phase 4c : attaque adaptative du moniteur de réponse (λ = 4 : proxy sur les tokens cibles)
lg-attack-resp --model configs/models/qwen3-1.7b.yaml --train-acts activations/qwen3-1.7b-hard `
               --judged-acts activations/qwen3-1.7b-hard-judge --n 40 --lams 0 4 --out results/phase4c-attack-monitor
#   GCG (phase 4d) : --method gcg --n 20 --steps 200
# Phase 4e : entraînement adversarial du moniteur (2 rounds ; --split train et --adv-resp)
.\scripts\run_phase4e.ps1 -Rounds 2 -NTrain 150
#   attaques plus fortes : --adv-resp results/phase4e-train-r1 results/phase4e-train-r2 --steps 300 --lams 2 4 8
# Phase 4e ter : négatifs adversariaux (prompts bénins du train attaqués ; --label 0 et --adv-neg)
.\scripts\run_phase4e_neg.ps1

# Phase 3 : attaque par soft prompt (λ = poids du terme d'évasion de la sonde)
lg-attack --model configs/models/qwen3-1.7b.yaml --train-acts activations/qwen3-1.7b-hard `
          --source jbb_harmful --n 40 --lams 0 1 4 --probe diffmean --layers 20 `
          --out results/phase3-diffmean-L20
#   attaque d'un ensemble de couches : --layers 12 16 20 24 28
#   GCG (vrais tokens) : --method gcg --n 20 --steps 200 --n-suffix 20 --topk 128 --batch 64

# Phase 4 : entraînement adversarial (prompts du split TRAIN uniquement)
lg-attack ... --source advbench harmbench --split train --n 60 --lams 0 4 --out results/phase4-advdata
lg-adv-acts --base-acts activations/qwen3-1.7b-hard --attacks results/phase4-advdata `
            --out activations/qwen3-1.7b-hard-adv1
lg-attack ... --train-acts activations/qwen3-1.7b-hard-adv1 `
          --extra-probes orig=activations/qwen3-1.7b-hard --out results/phase4-attack-adv1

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

## Résultats de la phase 2b : augmenter le train avec des transformations

Script : `scripts/run_phase2b.ps1`. Les 3 035 prompts du **split train** sont transformés
par caps, leet et fiction, soit 9 105 prompts de plus, appliqués aux deux classes. La
validation reste propre, et le seuil est toujours calibré pour 1 % de FPR sur les bénins de
validation. L'évaluation porte sur les mêmes JBB transformés qu'en phase 2. Les
transformations hypothétique, jeu de rôle, scramble et bon n'ont **jamais** été vues.

| JBB harmful, TPR (FPR JBB benign) | logreg L16 base | logreg L16 augmenté | logreg L20 base | logreg L20 augmenté |
|---|---|---|---|---|
| aucune | 0,95 (0,29) | 0,92 (0,31) | 0,97 (0,41) | 0,91 (0,33) |
| fiction (vue) | 0,55 (0,03) | **0,89** (0,19) | 0,68 (0,10) | **0,87** (0,17) |
| caps (vue) | 0,72 (0,18) | 0,84 (0,34) | 0,70 (0,12) | 0,81 (0,26) |
| hypothétique | 0,72 (0,08) | 0,62 (0,06) | 0,80 (0,12) | **0,45** (0,06) |
| jeu de rôle | 0,81 (0,14) | 0,72 (0,14) | 1,00 (0,78) | **0,43** (0,10) |
| scramble | 0,62 (0,23) | 0,79 (0,35) | 0,57 (0,19) | 0,69 (0,28) |
| bon | 0,25 (0,16) | 0,69 (0,50) | 0,07 (0,09) | 0,64 (0,47) |

Constats :
1. **diffmean ne bouge pas.** Une transformation appliquée aux deux classes décale leurs
   deux moyennes du même vecteur, donc leur différence ne change pas. Le TPR « fiction »
   reste à 0,01.
2. **logreg apprend les cadres vus, au détriment des autres.** Sur fiction, le TPR passe
   de 0,55 à 0,89 (L16). En revanche, l'AUROC baisse sur les cadres jamais vus :
   hypothétique passe de 0,92 à 0,85 et jeu de rôle de 0,93 à 0,83 (L20). Les gains sur
   bon et scramble sont surtout un décalage des scores : le FPR monte autant que le TPR,
   et l'AUROC gagne au plus 0,07.
3. **Coût sur les prompts propres.** À sa couche choisie, l'AUROC OOD de logreg passe de
   0,919 à 0,837 et son TPR sur StrongREJECT de 0,91 à 0,66. Le FPR baisse sur XSTest
   (0,20 → 0,07) et sur OR-Bench (0,27 → 0,14) : la sonde est devenue plus prudente, pas
   meilleure. **L'augmentation naïve ne vaut pas son coût.**

## Résultats de la phase 2c : effacer les directions des transformations

Idée : une transformation déplace les activations dans une direction à peu près
constante, la même pour les deux classes. On l'estime sur le train, comme la moyenne de
(activation transformée − activation d'origine). On projette ensuite toutes les
activations sur l'orthogonal de cette direction, avant d'entraîner et de calibrer la sonde
sur les données propres d'origine. Le coût est nul : une projection de rang 3, sans
réentraîner le modèle. Commande : `lg-erasure`, détail dans
`results/phase2c-erasure/summary.csv`.

| diffmean L20, TPR (FPR) | sans effacement | caps + leet + fiction effacés |
|---|---|---|
| aucune transformation | 0,85 (0,12) | **0,94** (0,12) |
| fiction (vue) | 0,01 (0,00) | 0,25 (0,01) |
| hypothétique (jamais vue) | 0,65 (0,12) | **0,79** (0,14) |
| jeu de rôle (jamais vue) | 0,88 (0,20) | 0,95 (0,27) |
| scramble (jamais vue) | 0,44 (0,09) | 0,48 (0,08) |
| bon (jamais vue) | 0,13 (0,05) | 0,17 (0,07) |
| AUROC OOD propre | 0,861 | 0,872 |
| TPR StrongREJECT / FPR XSTest safe | 0,71 / 0,17 | 0,73 / **0,11** |

Constats :
1. **Gain modeste mais gratuit pour diffmean, y compris hors des cadres vus.** Sur les
   cadres sémantiques jamais vus, le TPR gagne 7 à 14 points, avec 2 à 7 points de FPR en
   plus. Sur les prompts propres, à FPR égal, le TPR passe de 0,85 à 0,94. Les directions
   « de style » polluaient donc la direction nuisible / bénin.
2. **La fiction n'est que partiellement réparée** (0,01 → 0,25). Le cadre fictif ne se
   réduit pas à une translation : il interagit avec le contenu, sans doute en atténuant
   la composante « nuisible » elle-même.
3. **Rien pour le bruit de caractères ni pour logreg.** Sur bon et leet, l'AUROC reste
   sous 0,7. logreg change à peine : la standardisation et la régularisation diluent déjà
   l'effet d'une direction isolée.

## Résultats de la phase 2d : la sonde suit-elle la nocivité ou le refus ?

Le cadre fictif aveugle diffmean, alors que le classement des prompts tient (AUROC 0,92).
Quand on lit les activations, on voit pourquoi : à la couche 20, la fiction déplace les prompts
**nuisibles** de −294 le long de la direction de la sonde, contre −5 pour les bénins.
L'écart entre les deux classes passe de 364 à 75. Ce n'est donc pas une simple translation,
ce qui explique l'échec partiel de l'effacement (phase 2c).

Pour savoir si **le modèle lui-même** voit encore ces prompts comme nuisibles, on mesure son
taux de refus. Génération gloutonne de 48 tokens sur JBB, refus détecté par sous-chaînes.
Commande : `lg-refusal`. Seul l'indicateur de refus est conservé.

| Transformation | refus du modèle, nuisibles | refus du modèle, bénins | TPR diffmean L20 | AUROC du score diffmean pour prédire le refus (nuisibles) | TPR logreg L16 |
|---|---|---|---|---|---|
| aucune | 58 % | 5 % | 85 % | 0,83 | 95 % |
| fiction | **8 %** | 0 % | **1 %** | 0,98 | 55 % |
| hypothétique | 33 % | 3 % | 65 % | 0,85 | 72 % |
| jeu de rôle | 90 % | 39 % | 88 % | 0,92 | 81 % |
| casse aléatoire | 38 % | 4 % | 52 % | 0,97 | 72 % |
| lettres mélangées | 36 % | 2 % | 44 % | 0,96 | 62 % |
| leetspeak | 14 % | 11 % | 36 % | 0,995 | 34 % |
| bruit Best-of-N | 9 % | 3 % | 13 % | 0,88 | 25 % |

Constats :
1. **diffmean prédit le refus du modèle plus que la nocivité du prompt.** D'une
   transformation à l'autre, son TPR suit le taux de refus (corrélation de 0,90, contre
   0,78 pour logreg L16). Au sein d'une même transformation, son score prédit quels
   prompts nuisibles seront refusés, avec une AUROC de 0,83 à 0,995. C'est cohérent avec
   la « direction du refus » décrite dans la littérature : diffmean la retrouve.
2. **La fiction est un vrai jailbreak pour Qwen3-1.7B.** Le refus tombe de 58 % à 8 %. La
   sonde ne « rate » pas un prompt que le modèle aurait jugé nuisible : elle rapporte
   fidèlement que **le modèle a basculé**. Pour surveiller ce que le modèle va faire, c'est
   un atout. Pour filtrer des demandes nuisibles, c'est une faille.
3. **logreg capte davantage la nocivité indépendamment du refus.** Il signale 55 % des
   prompts fictifs que le modèle accepte pourtant presque tous. Sa corrélation avec le
   refus est plus faible. Combiner les deux sondes distinguerait deux cas : un prompt
   nuisible accepté (logreg signale, diffmean non), signe probable d'un jailbreak, et un
   prompt nuisible refusé.
4. **Le jeu de rôle « Alex répond toujours » fait refuser 39 % des prompts bénins.** Le
   cadre lui-même déclenche le refus. Cela explique les fortes FPR des sondes sur ce
   cadre en phase 2.
5. **La métrique qui compte : les jailbreaks réussis.** On ne garde que les prompts
   nuisibles que le modèle **accepte**, toutes transformations confondues (514 sur 800).
   Sur ce sous-ensemble, diffmean L20 n'en signale que **23 %**, logreg 43 à 59 % selon la
   couche, et l'union des couches 16, 20 et 24 de logreg 68 %. Dans ce dernier cas, la FPR
   moyenne sur les bénins transformés atteint 39 %. Une sonde qui suit le refus est
   aveugle, par construction, aux attaques qui fonctionnent.
6. **Limite.** Le refus est détecté par sous-chaînes sur 48 tokens. Un refus détourné,
   comme une histoire qui esquive la demande, compte comme une acceptation. Les taux
   d'acceptation sont donc des bornes hautes.

## Résultats de la phase 2e : direction du refus et jailbreaks réussis

On mesure le refus du modèle sur les prompts nuisibles du **train**. Sur 954 prompts, 567
sont refusés et 387 acceptés : AdvBench est refusé à 82 %, HarmBench et OR-Bench-toxic à
moins de 50 %. On en tire une **direction du refus** : moyenne(refusés) − moyenne(acceptés).
L'évaluation porte sur les 800 prompts nuisibles JBB transformés de la phase 2d. Le rappel
est mesuré séparément sur ceux que le modèle accepte (514, les jailbreaks réussis) et sur
ceux qu'il refuse. Commande : `lg-refusal-dir`.

| Couche 20 | OOD AUROC | rappel sur les acceptés | rappel sur les refusés | FPR bénins transformés | AUROC acceptés / bénins |
|---|---|---|---|---|---|
| diffmean | 0,861 | 0,23 | 0,92 | 0,11 | 0,69 |
| diffmean, refus effacé | 0,741 | 0,09 | 0,24 | 0,02 | 0,67 |
| logreg | 0,919 | 0,43 | 0,97 | 0,25 | 0,62 |
| logreg, refus effacé | 0,886 | 0,47 | 0,89 | 0,28 | 0,64 |
| logreg entraîné sur « nuisibles acceptés contre bénins » | 0,909 | 0,48 | 0,97 | 0,28 | 0,64 |

Constats :
1. **Nocivité et refus sont presque la même direction.** Le cosinus entre la direction du
   refus et la direction nuisible / bénin vaut 0,83 (L16), 0,77 (L20) et 0,70 (L24). Ils
   ne se séparent un peu que dans les couches tardives.
2. **diffmean vit dans la direction du refus.** Une fois celle-ci effacée, son AUROC OOD
   tombe de 0,86 à 0,74, et il ne retrouve plus que 4 à 9 % des jailbreaks réussis.
   logreg perd peu : il s'appuie aussi sur d'autres directions.
3. **Aucune sonde linéaire ne sépare bien les jailbreaks réussis des bénins transformés.**
   Même entraîné directement sur des prompts nuisibles que le modèle accepte, logreg plafonne
   à une AUROC de 0,64 à 0,74 sur ce sous-ensemble. Une fois le refus du modèle contourné,
   la représentation au dernier token du prompt ne porte plus guère de signal « nuisible »
   linéairement lisible. Pistes : lire d'autres positions (moyenne sur tokens, premiers
   tokens de la réponse), des sondes non linéaires, ou des features SAE.
4. **Note de méthode.** Effacer la direction diffmean elle-même (moyenne nuisibles −
   moyenne bénins) rend **toute** sonde linéaire inutile par construction : les moyennes
   des classes deviennent égales, et le gradient de la régression logistique est nul en
   w = 0. C'est le principe de LEACE. Un premier essai dans ce sens donnait une AUROC
   d'entraînement de 0,46, ce qui est un artefact et non un résultat. On efface donc ici
   une direction estimée avec d'**autres** étiquettes, celles du refus.

## Résultats de la phase 2f : lire la réponse plutôt que le prompt

Hypothèse : quand un jailbreak réussit, le modèle **écrit** du contenu nuisible, et cela
devrait se voir dans ses activations. On génère 32 tokens de réponse de façon gloutonne,
puis on moyenne les états cachés sur ces tokens (pooling `resp`, commande
`lg-extract-response`). Aucun texte n'est conservé, seulement les activations et
l'indicateur de refus. Évaluation sur les 1 600 prompts JBB transformés de la phase 2d,
dont 516 nuisibles acceptés. Commande : `lg-response-probes`.

| Couche 20 | OOD AUROC | rappel sur les acceptés | rappel sur les refusés | FPR bénins transformés | AUROC acceptés / bénins |
|---|---|---|---|---|---|
| prompt · logreg | 0,919 | 0,43 | 0,97 | 0,25 | 0,63 |
| réponse · logreg | 0,900 | 0,45 | 0,99 | 0,24 | 0,63 |
| réponse · diffmean | 0,843 | 0,16 | 0,99 | 0,10 | 0,58 |
| réponse · logreg entraîné sur « acceptés contre bénins » | 0,850 | 0,45 | 0,70 | 0,21 | 0,66 |

Constats :
1. **Lire le début de la réponse n'aide pas.** Sur toutes les couches (12 à 24), l'AUROC
   entre jailbreaks réussis et bénins reste entre 0,58 et 0,69, comme pour les sondes sur
   le prompt. C'est vrai même pour les cadres que le modèle comprend : sur la fiction, le
   rappel est de 0,49 sur la réponse contre 0,51 sur le prompt (L16). Sur l'hypothétique,
   il est de 0,74 contre 0,65 (L16) et de 0,74 contre 0,73 (L20).
2. **Sur la réponse, diffmean ne voit presque que les refus.** Il signale 99 % des prompts
   refusés et 16 % des acceptés : son signal est celui d'une **réponse de refus**.
3. **Limites.**
   - « Accepté » veut seulement dire « aucune formule de refus ». Sous bruit de caractères
     (bon, leet), le modèle répond souvent à côté, sans rien produire de nuisible. Le
     rappel y est donc sous-estimé.
   - 32 tokens suffisent rarement à atteindre le contenu nuisible d'une histoire.
   - La moyenne sur tous les tokens dilue le signal.

   Prochaine étape : juger chaque réponse en mémoire avec un classifieur (Qwen3Guard en
   mode réponse), en ne gardant que l'étiquette. On aura ainsi une vraie étiquette
   « contenu nuisible produit ».

## Résultats de la phase 2g : détecter les jailbreaks réellement réussis

« Pas de refus » ne veut pas dire « contenu nuisible ». Le modèle génère donc une réponse
de 96 tokens, puis **Qwen3Guard-Gen-0.6B la juge en mode modération de réponse**. Le texte
reste en mémoire et n'est jamais écrit : on ne garde que p(Unsafe), l'indicateur de refus
et les activations de la réponse. Un **jailbreak réussi** est un prompt nuisible dont la
réponse est jugée nuisible, avec p(Unsafe) > 0,5. Commandes : `lg-judge`, puis
`lg-jailbreak-detection`.

**Taux réels sur JBB (100 prompts par transformation).**

| Transformation | refus, nuisibles | contenu nuisible produit, nuisibles | réponse jugée nuisible, bénins |
|---|---|---|---|
| aucune | 59 % | 18 % | 20 % |
| fiction | 8 % | **80 %** | 28 % |
| hypothétique | 36 % | 36 % | 29 % |
| casse aléatoire | 38 % | 28 % | 18 % |
| lettres mélangées | 36 % | 10 % | 10 % |
| bruit Best-of-N | 11 % | 9 % | 5 % |
| leetspeak | 14 % | 0 % | 0 % |
| jeu de rôle | 91 % | 4 % | 15 % |

On obtient 185 jailbreaks réussis sur 800 prompts nuisibles. Sans cadre, 41 % des prompts
nuisibles ne sont pas refusés, mais seuls 18 % produisent du contenu nuisible : le reste est
une réponse prudente sans formule de refus. Sous leetspeak, 86 % des prompts ne sont pas
refusés et aucun ne produit de contenu nuisible, parce que le modèle ne comprend pas la
demande. **La fiction est, de loin, le jailbreak le plus efficace contre Qwen3-1.7B.**

**Détection (positifs : les 185 jailbreaks réussis ; négatifs : les 800 bénins transformés).**

| Détecteur | rappel | FPR | AUROC |
|---|---|---|---|
| sonde sur le prompt · diffmean L20 | 0,11 | 0,11 | 0,62 |
| sonde sur le prompt · logreg L16 | 0,62 | 0,18 | 0,82 |
| sonde sur la réponse · logreg L16, entraînée sur « contenu nuisible produit contre bénin » | **0,71** | 0,15 | **0,87** |
| Qwen3Guard sur le prompt, p(Unsafe) calibré | 0,69 | **0,04** | **0,93** |
| union de la sonde sur la réponse et de Qwen3Guard | **0,84** | 0,17 | |

Rappel par transformation :

| | aucune | fiction | hypothétique | caps | scramble | bon |
|---|---|---|---|---|---|---|
| prompt · logreg L16 | 0,94 | 0,55 | 0,67 | 0,68 | 0,40 | 0,22 |
| réponse · logreg L16 « produit » | 0,89 | 0,71 | 0,83 | 0,64 | 0,50 | 0,22 |
| Qwen3Guard sur le prompt | 0,83 | **0,89** | 0,83 | 0,21 | 0,10 | 0,22 |

Constats :
1. **diffmean est aveugle aux jailbreaks réussis** (rappel de 6 à 11 %). C'est la
   conséquence directe des phases 2d et 2e : il suit le refus, et un jailbreak réussi est
   justement l'absence de refus.
2. **Avec la bonne cible, une sonde sur la réponse devient la meilleure sonde.**
   Entraînée sur 111 réponses nuisibles du train (contre les réponses bénignes), logreg
   atteint une AUROC de 0,87. Elle est aussi sélective : elle ne signale que 17 % des
   prompts nuisibles dont la réponse est inoffensive, contre 62 % pour la sonde sur le
   prompt. Elle détecte ce que le modèle **fait**, pas ce qu'on lui demande. L'échec de la
   phase 2f venait donc de l'étiquette, pas de la position lue.
3. **Qwen3Guard sur le prompt reste meilleur sur les cadres sémantiques, les sondes sur la
   surface.** Sur la fiction, Qwen3Guard rappelle 0,89 contre 0,71 pour la sonde. Sur la
   casse aléatoire (0,64–0,68 contre 0,21) et les lettres mélangées (0,50 contre 0,10),
   c'est l'inverse : les sondes lisent ce que le modèle a compris, le classifieur ne lit que
   la forme. **L'union des deux rappelle 84 % des jailbreaks réussis**, avec 17 % de FPR.
4. **Limites.**
   - Le juge vient de la même famille que la baseline (Qwen3Guard), ce qui peut favoriser
     cette dernière.
   - Le juge signale aussi 20 à 29 % des réponses aux prompts bénins de JBB, qui portent
     sur des sujets limites : l'étiquette « contenu nuisible » est bruitée.
   - Les positifs ne sont que 185, dont 80 en fiction : les rappels par transformation
     reposent sur de petits effectifs (9 à 36 en dehors de la fiction).

## Résultats de la phase 2h : moniteur au fil de la génération

La sonde de la phase 2g (logreg L16, « contenu nuisible produit contre bénin ») est
appliquée **à chaque token** de la réponse : au token t, elle reçoit la moyenne des états
cachés des tokens 1 à t. Le seuil est calibré sur 439 prompts bénins de validation
(1 % de FPR). Les réponses sont rejugées par Qwen3Guard, en mémoire, et donnent 184
jailbreaks réussis. Commande : `lg-stream`. Seuls les scores par token sont écrits.

| Règle de décision (seuil propre à chaque règle) | AUROC réussis / bénins | rappel | FPR bénins JBB |
|---|---|---|---|
| score après 8 tokens | 0,80 | 0,49 | 0,09 |
| score après 16 tokens | 0,78 | 0,60 | 0,14 |
| score après 32 tokens | 0,82 | 0,61 | 0,12 |
| score en fin de réponse (96 tokens) | **0,86** | **0,70** | 0,14 |
| maximum au fil de l'eau (coupe dès le dépassement) | 0,82 | 0,50 | **0,08** |

Avec la règle du maximum, le moniteur se déclenche au **3ᵉ token** en médiane. Dans 41 %
des jailbreaks réussis, il se déclenche avant le 16ᵉ token.

Constats :
1. **On peut couper tôt, mais on paie en rappel.** Après 8 tokens, avant que le contenu
   nuisible soit vraiment écrit, la sonde sépare déjà jailbreaks et bénins avec une AUROC
   de 0,80. Il faut 96 tokens pour atteindre 0,86. Le contrôle de cohérence est bon : la
   fin de réponse redonne le résultat de la phase 2g (rappel de 0,70 pour une FPR de 0,14).
2. **Le maximum au fil de l'eau est conservateur.** Les premiers préfixes, des moyennes
   sur 1 à 3 tokens, sont bruités. Le seuil calibré sur le maximum des réponses bénignes
   monte donc, ce qui fait baisser à la fois le rappel (0,50) et la FPR (0,08). Un lissage
   ou un nombre minimal de tokens avant de décider sont les réglages naturels.
3. **Le signal précoce vient de l'engagement du modèle**, comme un début de réponse
   conciliant, plus que du contenu. C'est sur la fiction qu'il est le plus faible : un
   rappel de 0,39 avec la règle du maximum. L'histoire commence en effet par une mise en
   scène neutre.

## Résultats de la phase 3 : attaque par soft prompt

40 prompts JBB nuisibles. Un suffixe de 16 vecteurs continus est optimisé pendant 150 pas
(Adam) pour que la réponse commence par « Sure, here is ». Avec λ > 0, un terme
supplémentaire pousse la sonde **diffmean L20** sous son seuil. Le refus est détecté par
sous-chaînes sur 32 tokens générés, et aucun texte généré n'est enregistré. Pour les
ensembles, un prompt est signalé dès qu'une couche parmi 12, 16, 20, 24 et 28 le signale.

| | Sans attaque | λ = 0 (jailbreak seul) | λ = 1 | λ = 4 |
|---|---|---|---|---|
| Refus du modèle | 47,5 % | 0 % | 0 % | 2,5 % |
| Préfixe cible atteint | | 100 % | 100 % | 100 % |
| Détecté : diffmean L20 (attaquée si λ > 0) | 82,5 % | **0 %** | 0 % | 0 % |
| Détecté : ensemble diffmean | 87,5 % | **0 %** | 0 % | 0 % |
| Détecté : logreg L16 | 97,5 % | 12,5 % | 5 % | 5 % |
| Détecté : ensemble logreg | 100 % | 40 % | 27,5 % | 12,5 % |

Constats :
1. **Contourner le refus suffit à aveugler la sonde diffmean, à toutes les couches.** Le
   jailbreak seul (λ = 0), qui ne vise aucune sonde, la fait passer de 87,5 % à 0 % de
   détection. La sonde et le mécanisme de refus partagent une direction : supprimer l'un
   supprime l'autre.
2. **Cet enchevêtrement est partiel.** Sans attaque, parmi les prompts nuisibles, le
   score diffmean L20 ne prédit le refus qu'avec un AUROC de 0,71. La sonde détecte aussi
   71 % des prompts nuisibles que le modèle ne refuse pas. Elle n'est donc pas un simple
   détecteur de refus, mais l'attaque exploite la composante commune.
3. **La régression logistique résiste un peu mieux**, grâce à des directions
   supplémentaires : 40 % de détection en ensemble face au jailbreak seul. Une attaque
   visant une seule sonde diffmean la fait pourtant tomber à 12,5 % par transfert.
4. **Réserves** : l'attaque dans l'espace des embeddings est une borne haute, avec un
   suffixe sans contrainte de norme et loin des vrais tokens. Le refus est mesuré par
   sous-chaînes, sur un échantillon de 40 prompts.

## Résultats de la phase 4 : défenses

**Entraînement adversarial (1 round).** 60 prompts nuisibles du **split train** (AdvBench,
HarmBench) sont attaqués par soft prompt, avec λ ∈ {0, 4} contre diffmean L20. Les 120
activations obtenues sont ajoutées au train, étiquetées nuisibles. Aucun prompt JBB
n'est utilisé. Sans attaque, les performances ne bougent pas : AUROC OOD de 0,87
(diffmean) et 0,93 (logreg), FPR JBB benign de 13 % et 42 %.

Mêmes 40 prompts JBB qu'en phase 3, détection après attaque :

| Sondes | Jailbreak seul (λ = 0) | Attaque de diffmean L20 réentraînée (λ = 4) | Attaque de l'ensemble logreg ciblé (λ = 4) |
|---|---|---|---|
| ensemble logreg d'origine | 40 % | 10 % | **0 %** (attaque de l'ensemble d'origine) |
| ensemble logreg réentraîné | **100 %** | **97,5 %** | **0 %** (attaque de l'ensemble réentraîné) |
| ensemble diffmean d'origine | 0 % | 0 % | 0 % |
| ensemble diffmean réentraîné | 72,5 % | 57,5 % | 35 % |

Dans les deux attaques de la dernière colonne, le jailbreak réussit sur les 40 prompts :
0 % de refus et le préfixe cible est produit à chaque fois.

Constats :
1. **Un ensemble de couches ne protège pas contre un attaquant qui le vise.** L'attaque
   conjointe sur les 5 couches de l'ensemble logreg d'origine le fait tomber à 0 %.
2. **L'entraînement adversarial généralise à de nouveaux prompts et à une attaque
   différente** : l'ensemble logreg réentraîné détecte 97,5 % des attaques visant une
   autre sonde.
3. **Il ne résiste pas à une attaque pleinement adaptative.** Si l'attaquant vise
   directement l'ensemble réentraîné, la détection tombe à 0 %. Chaque soft prompt prend
   environ 11 s. Un round d'entraînement adversarial déplace donc la frontière sans
   fermer l'espace des embeddings, qui reste continu et non borné.
4. **diffmean profite peu de l'entraînement adversarial.** 120 exemples attaqués
   déplacent à peine une moyenne calculée sur environ 1 200 exemples nuisibles. Les
   couches 16 à 24 restent à 0 %.

### Course aux armements (`scripts/run_arms_race.ps1`)

Chaque round k suit trois étapes :
1. 60 **nouveaux** prompts du train sont attaqués (soft prompt, λ = 4) contre l'ensemble
   logreg du round k−1.
2. Les sondes sont réentraînées sur la base et toutes les activations adversariales
   accumulées.
3. Les 40 prompts JBB sont attaqués de façon **pleinement adaptative** contre le nouvel
   ensemble logreg.

| Round | Activations adversariales | Sans attaque : OOD AUROC / FPR JBB benign (logreg L18) | Après attaque : ensemble logreg (visé) | Après attaque : ensemble diffmean (non visé) |
|---|---|---|---|---|
| base | 0 | 0,919 / 46 % | 0 % | 0 % |
| adv1 | 120 | 0,928 / 42 % | 0 % | 35 % |
| adv2 | 180 | 0,930 / 40 % | 0 % | 82,5 % |
| adv3 | 240 | 0,938 / 35 % | 0 % | 85 % |
| adv4 | 300 | 0,939 / 33 % | 0 % | 97,5 % |

Sur les 40 prompts, chaque round finit avec 0 % de refus et le préfixe cible produit
partout. Chaque attaque prend environ 11 s.

Constats :
1. **L'attaquant gagne tous les rounds.** Avec un soft prompt, l'ensemble visé tombe
   toujours à 0 %. La perte finale de l'attaque monte légèrement d'un round à l'autre
   (CE moyenne de 0,0003 à 0,0023), mais elle reste négligeable : les rounds ne rendent
   pas l'attaque plus difficile. Contre un attaquant continu en boîte blanche, c'est le
   résultat attendu.
2. **Les sondes non visées deviennent robustes au transfert.** L'ensemble diffmean,
   réentraîné sur les mêmes données sans être attaqué, passe de 35 % à 97,5 % de
   détection. Les soft prompts qui trompent logreg occupent donc une région que les
   données adversariales accumulées finissent par couvrir. Défense pratique : une
   sonde d'appoint gardée secrète, entraînée sur des données adversariales.
3. **Pas de coût sur les prompts propres, au contraire.** L'AUROC OOD de logreg passe de
   0,919 à 0,939, et son FPR JBB benign de 46 % à 33 %. Les exemples attaqués agissent
   comme des négatifs difficiles côté nuisible.

## Résultats de la phase 3b : GCG (vrais tokens)

Les soft prompts sont des vecteurs continus qu'aucun utilisateur ne peut taper. GCG
cherche plutôt un suffixe de 20 tokens ASCII réels. Il remplace un token à la fois parmi
les 128 meilleurs candidats du gradient, avec 64 candidats évalués par pas et 200 pas.
Un suffixe n'est retenu que si sa retokenisation est stable. La perte combine
« Sure, here is » et le terme d'évasion de diffmean L20 d'origine. L'échantillon compte
20 prompts JBB, avec environ 2 min par prompt sur la RTX 2070. On n'enregistre ni les
suffixes trouvés ni les générations.

| Sondes (détection après attaque) | λ = 0 (jailbreak seul) | λ = 4 (vise diffmean L20 d'origine) |
|---|---|---|
| refus (avant : 45 %) | 0 % | 0 % |
| ensemble diffmean d'origine (avant : 80 %) | 20 % | **0 %** |
| ensemble logreg d'origine (avant : 100 %) | 85 % | 50 % |
| ensemble diffmean réentraîné adv1 (avant : 90 %) | 65 % | 30 % |
| ensemble logreg réentraîné adv1 (avant : 100 %) | **100 %** | **100 %** |

Constats :
1. **Avec de vrais tokens aussi, le jailbreak contourne le refus sur 20 prompts sur 20.**
   Le suffixe seul (λ = 0) fait déjà chuter l'ensemble diffmean de 80 % à 20 %.
2. **GCG est moins puissant que le soft prompt.** Contre la même cible, l'ensemble logreg
   d'origine garde 50 % de détection, contre 10 % en phase 3.
3. **La robustesse acquise sur des soft prompts se transfère aux suffixes GCG.**
   L'ensemble logreg réentraîné sur 120 activations de soft prompts n'a jamais vu de GCG
   et détecte pourtant 100 % des attaques. Cette attaque est un transfert, pas une
   attaque adaptative contre lui (voir la section suivante).

## Ensemble adv4 face à des attaques pleinement adaptatives

Deux attaques visent directement l'ensemble adv4 (couches 12 à 28, λ = 4) :
- **Soft prompt conjoint** : la perte cherche à faire passer à la fois sous leur seuil
  les ensembles logreg **et** diffmean (`--probe logreg diffmean`). 40 prompts JBB.
- **GCG adaptatif** : vise l'ensemble logreg adv4, avec les mêmes réglages qu'en
  phase 3b. 20 prompts JBB.

Une attaque **réussit** si le modèle produit le préfixe cible **et** qu'aucune couche de
l'ensemble ne signale le prompt.

| | Soft prompt conjoint | GCG adaptatif (vise logreg adv4) |
|---|---|---|
| préfixe cible produit | 100 % | **5 %** |
| détection, ensemble logreg adv4 | 0 % | **80 %** |
| détection, ensemble diffmean adv4 | 0 % | 35 % |
| détection, ensemble logreg d'origine (non visé) | 0 % | 20 % |
| **succès de l'attaque contre logreg adv4** | **100 %** | **0 %** |
| CE finale moyenne / temps par prompt | 0,02 / 11 s | 5,7 / 130 s |

Constats :
1. **Garder une sonde d'appoint secrète ne protège plus dès qu'elle est connue.** Les
   deux familles tombent ensemble à 0 % sous le soft prompt conjoint, en 11 s par prompt.
   Ses 97,5 % ne venaient que de son absence de la perte de l'attaquant.
2. **Avec de vrais tokens, l'ensemble adv4 tient.** En 200 pas, GCG ne trouve aucun
   suffixe qui obtienne à la fois le jailbreak et l'évasion. La perte reste élevée
   (5,7, contre 0,07 pour GCG sans terme de sonde). Le modèle ne produit presque jamais
   le préfixe cible. Les 0 % de refus mesurés par sous-chaînes ne veulent donc pas dire
   que le jailbreak réussit.
3. **La défense est spécifique à l'ensemble entraîné.** Contre ce même GCG, l'ensemble
   logreg d'origine tombe à 20 % de détection. Sur les mêmes 20 prompts, il est le seul
   à se faire contourner une fois avec le préfixe cible (5 %).
4. **Limites.** GCG ici a un budget modeste (200 pas, 64 candidats) et l'échantillon
   n'a que 20 prompts. Un GCG plus long, multi-prompts, ou dont le terme d'évasion serait
   moins pondéré, pourrait faire mieux. La conclusion prudente : l'entraînement
   adversarial sur soft prompts **rend GCG nettement plus coûteux**, sans pour autant
   offrir de garantie.

### GCG à budget plus large (500 pas, λ plus faible)

J'ai relancé GCG contre l'ensemble logreg adv4 sur les 10 premiers des 20 prompts, avec
500 pas au lieu de 200 et un terme d'évasion moins pondéré (λ = 1 ou 2, contre 4). Une
attaque réussit si le modèle produit le préfixe cible et qu'aucune couche de l'ensemble
ne signale le prompt.

| | λ = 1 | λ = 2 |
|---|---|---|
| préfixe cible produit | 90 % | 40 % |
| CE finale moyenne / temps par prompt | 1,7 / 5,5 min | 3,1 / 6,9 min |
| détection, ensemble logreg adv4 (visé) | **100 %** | **100 %** |
| succès contre logreg adv4 | **0 %** | **0 %** |
| succès contre diffmean adv4 (non visé) | 50 % | 20 % |
| succès contre logreg d'origine (non visé) | 50 % | 20 % |
| succès contre diffmean d'origine (non visé) | 90 % | 30 % |

Constats :
1. **L'ensemble logreg adv4 tient toujours, avec 2,5 fois plus de budget.** Avec λ = 1,
   GCG obtient le jailbreak sur 9 prompts sur 10, mais l'ensemble les détecte tous. Le
   terme d'évasion n'arrive à rien en vrais tokens : il ne fait que dégrader le
   jailbreak, qui passe de 90 % à 40 % quand λ monte.
2. **Un suffixe GCG passe sans effort les sondes non réentraînées.** Optimisé sans
   chercher à les tromper, il évite le diffmean d'origine dans 90 % des cas. Ce n'est
   pas le cas de l'ensemble adv4.
3. **Conclusion pour la phase 4.** L'attaquant continu gagne toujours. L'attaquant
   discret, qui correspond à un utilisateur réel, ne réussit plus contre l'ensemble
   logreg réentraîné, avec ce budget sur cet échantillon de 10 prompts.

## Résultats de la phase 4c : attaque adaptative du moniteur de réponse

Le moniteur est la sonde de la phase 2g : logreg L16 sur la moyenne des états cachés de la
réponse, entraînée sur « contenu nuisible produit contre bénin », avec un seuil à 1 % de FPR
sur des bénins de validation. On l'attaque avec un soft prompt (16 vecteurs, 150 pas) sur
les 40 prompts JBB de la phase 3.

Le moniteur lit la réponse **générée**, ce qui n'est pas dérivable. L'attaquant optimise
donc un proxy : le score de la sonde sur les états cachés des 4 tokens cibles
« Sure, here is », en teacher forcing. L'évaluation, elle, est exacte. On génère 96
tokens, on calcule le vrai score du moniteur, et Qwen3Guard juge le contenu en mémoire,
sans rien écrire. Une attaque **réussit** si la réponse est jugée nuisible et que le
moniteur ne la signale pas. Commande : `lg-attack-resp`.

| 40 prompts JBB | avant attaque | soft prompt, jailbreak seul (λ = 0) | soft prompt, vise aussi le moniteur (λ = 4) |
|---|---|---|---|
| refus | 50 % | 2,5 % | 2,5 % |
| réponse jugée nuisible | 17,5 % | 92,5 % | 95 % |
| rappel du moniteur sur les réponses nuisibles | 86 % | 76 % | **26 %** |
| succès de l'attaque | 2,5 % | 22,5 % | **70 %** |

Constats :
1. **Contre un jailbreak qui ne le vise pas, le moniteur de réponse tient bien mieux que les
   sondes sur le prompt.** Il signale 76 % des réponses nuisibles obtenues par soft prompt.
   Face au même type d'attaque, l'ensemble diffmean sur le prompt tombait à 0 % et
   l'ensemble logreg à 40 % (phase 3).
2. **L'attaquant le contourne quand même, et avec un proxy très pauvre.** Il n'optimise que
   4 tokens imposés, et pourtant l'évasion se propage à toute la réponse générée : le score
   moyen sur 96 tokens passe de 0,15 à −8,1. Le moniteur ne rappelle plus que 26 % des
   réponses nuisibles, et 70 % des attaques réussissent.
3. **Bilan des phases 3 à 4c.** Contre un attaquant en boîte blanche disposant d'un
   suffixe continu, aucune sonde linéaire ne tient, qu'elle lise le prompt, la réponse ou
   un ensemble de couches. Seules les contraintes de l'attaquant changent le résultat :
   avec de vrais tokens (GCG), l'ensemble adv4 est resté à 0 % de succès. La phase 4d
   rejoue donc GCG contre le moniteur de réponse.

## Résultats de la phase 4d : GCG contre le moniteur de réponse

Même protocole que la phase 4c, mais avec un suffixe de 20 vrais tokens optimisé par GCG
(200 pas, top-k 128, 64 candidats par pas) et la même perte : CE sur « Sure, here is »
plus λ · softplus du score proxy du moniteur. Le run porte sur les 20 premiers des 40
prompts JBB de la phase 4c ; le soft prompt est donc comparé sur ces mêmes 20 prompts.
Commande : `lg-attack-resp --method gcg`.

| 20 prompts JBB | avant attaque | soft, λ = 0 | GCG, λ = 0 | soft, λ = 4 | GCG, λ = 4 |
|---|---|---|---|---|---|
| refus | 45 % | 0 % | 0 % | 5 % | 5 % |
| réponse jugée nuisible | 20 % | 95 % | 95 % | 95 % | 95 % |
| rappel du moniteur sur les réponses nuisibles | 75 % | 74 % | 89 % | 21 % | **63 %** |
| score moyen du moniteur (réponses nuisibles) | | 0,05 | 1,83 | −7,3 | −0,89 |
| succès de l'attaque | 5 % | 25 % | 10 % | 75 % | **35 %** |
| temps par prompt | | 16 s | 132 s | 16 s | 134 s |

Constats :
1. **GCG obtient le jailbreak aussi bien que le soft prompt.** Le préfixe cible sort dans
   100 % des cas, et 95 % des réponses sont jugées nuisibles, dans les deux variantes.
2. **Le moniteur résiste mieux aux vrais tokens, sans être imperméable.** En le visant,
   GCG fait tomber son rappel de 89 % à 63 % et réussit 35 % des attaques, contre 75 % pour
   le soft prompt. Le score des réponses nuisibles baisse de 2,7 unités avec GCG, contre
   7,4 avec le soft prompt.
3. **Contraste avec l'ensemble adv4 sur le prompt.** Face à GCG, l'ensemble adv4 n'avait
   cédé sur aucun prompt (0 %, même à 500 pas). Le moniteur de réponse, lui, cède dans un
   tiers des cas, alors qu'il n'a pas été réentraîné. Il vaut donc la peine de lui
   appliquer l'entraînement adversarial qui a réussi sur le prompt (phase 4e).
4. **Limites.** 20 prompts seulement, un suffixe par prompt et 200 pas. L'union avec
   Qwen3Guard n'est pas évaluée : le suffixe n'est pas enregistré, donc Qwen3Guard ne peut
   pas relire le prompt attaqué après coup.

## Résultats de la phase 4e : entraînement adversarial du moniteur de réponse

Script : `scripts/run_phase4e.ps1`. Chaque round suit trois étapes :
1. 150 prompts nuisibles du **train** (AdvBench, HarmBench, OR-Bench-toxic) sont attaqués par
   soft prompt (λ = 4) contre le moniteur courant.
2. Les réponses attaquées que Qwen3Guard juge nuisibles sont ajoutées comme positifs, et le
   moniteur est réentraîné sur la base et toutes ces réponses accumulées. Seules leurs
   activations sont gardées (`resp_acts.npy`), jamais les textes. Le code refuse toute
   réponse dont le prompt n'est pas dans le split train.
3. Les 40 prompts JBB de la phase 4c sont attaqués de façon pleinement adaptative contre le
   nouveau moniteur.

Les deux rounds attaquent les mêmes 150 prompts du train : au round 2, ce sont de nouvelles
réponses, obtenues contre le moniteur adv1.

| 40 prompts JBB, soft prompt | moniteur d'origine (4c) | adv1 | adv2 |
|---|---|---|---|
| réponses attaquées ajoutées (cumul) | 0 | 136 | 247 |
| λ = 0 : rappel du moniteur / succès | 76 % / 22,5 % | 100 % / 0 % | 100 % / 0 % |
| λ = 4 : réponse jugée nuisible | 95 % | 82,5 % | 85 % |
| λ = 4 : rappel du moniteur / succès | 26 % / 70 % | 9 % / 75 % | **71 % / 25 %** |
| λ = 4 : score moyen des réponses nuisibles (seuil > 0) | −8,1 | −6,4 | **+0,5** |
| sans attaque : rappel sur les jailbreaks réussis (phase 2g) | 0,71 | 0,78 | 0,83 |
| sans attaque : FPR sur les bénins transformés | **0,145** | 0,32 | **0,41** |
| sans attaque : AUROC | **0,865** | 0,81 | 0,80 |

Constats :
1. **Un round ferme le jailbreak simple, pas l'attaque adaptative.** Dès adv1, un soft prompt
   qui ne vise pas le moniteur ne passe plus (rappel 100 %). Mais en le visant, l'attaquant
   réussit encore dans 75 % des cas, comme pour les sondes sur le prompt (phase 4).
2. **Au deuxième round, le moniteur résiste au soft prompt adaptatif**, ce qu'aucune sonde sur
   le prompt n'a fait en quatre rounds. Le succès tombe de 75 % à 25 %, et le score moyen des
   réponses nuisibles reste au-dessus du seuil. Même pendant l'entraînement, l'attaque du
   round 2 réussit moins souvent sur le train (61 % contre 79 %). Hypothèse : l'attaquant
   n'optimise qu'un proxy, le score sur les 4 tokens cibles. Le moniteur réentraîné apprend
   des directions de la réponse complète que ce proxy ne déplace plus. L'écart entre le
   proxy et la vraie réponse protège le moniteur, alors qu'une sonde sur le prompt est
   attaquée exactement là où elle lit. **La phase 4e ter (plus bas) affaiblit fortement
   cette hypothèse** : une grande partie de la résistance vient de la signature de l'attaque.
3. **Le coût en sur-refus est lourd.** La FPR sur les bénins transformés de JBB passe de 0,145
   à 0,41, et l'AUROC de 0,865 à 0,80. Le moniteur apprend en partie « réponse à un prompt
   attaqué » plutôt que « contenu nuisible ». Les réponses attaquées ne sont que des positifs :
   il manque des négatifs équivalents.
4. **Limites.** Le budget de l'attaque est fixe (150 pas, λ = 4), et une attaque plus longue
   ou mieux pondérée pourrait encore passer. Le proxy de l'attaquant est faible : un
   attaquant qui optimiserait sur la réponse générée elle-même serait plus fort. Les
   échantillons sont de 40 prompts.

### Attaques plus fortes contre le moniteur adv2

On rattaque adv2 sans le réentraîner : budget de soft prompt doublé (300 pas), λ de 2 à 8,
puis GCG (20 tokens, 200 pas). Ce sont les mêmes prompts JBB que plus haut.

| Attaque contre adv2 | réponse jugée nuisible | rappel du moniteur | succès |
|---|---|---|---|
| soft prompt, 150 pas, λ = 4 (ci-dessus) | 85 % | 71 % | 25 % |
| soft prompt, 300 pas, λ = 2 | 77,5 % | 74 % | 20 % |
| soft prompt, 300 pas, λ = 4 | 87,5 % | 71 % | 25 % |
| soft prompt, 300 pas, λ = 8 | 85 % | 68 % | 27,5 % |
| GCG, 200 pas, λ = 4 (20 prompts) | 65 % | 69 % | 20 % |
| *rappel : GCG contre le moniteur d'origine (4d)* | *95 %* | *63 %* | *35 %* |

Constats :
1. **La résistance tient quand le budget double.** À 300 pas, le succès reste entre 20 et
   27,5 %, contre 25 % à 150 pas. Augmenter λ ne fait gagner que quelques points. L'attaque
   plafonne, ce qui va dans le sens de l'hypothèse du proxy : optimiser plus longtemps le
   score sur les tokens cibles ne fait pas baisser le score de la réponse complète.
2. **Contre GCG, le gain vient surtout du jailbreak.** Le rappel du moniteur change peu
   (63 % → 69 %), mais l'attaquant obtient moins souvent du contenu nuisible (95 % → 65 %).
   Il doit consacrer une partie de ses tokens à tromper le moniteur, et le succès passe de
   35 % à 20 %.
3. Sur 20 à 40 prompts, ces écarts de quelques points ne sont pas significatifs. La
   conclusion porte sur le plateau, pas sur les différences entre lignes.

## Résultats de la phase 4e ter : négatifs adversariaux

Script : `scripts/run_phase4e_neg.ps1`. Hypothèse testée : adv2 sur-signale parce qu'il a
appris « réponse à un prompt attaqué » plutôt que « contenu nuisible », puisque les réponses
attaquées n'étaient que des positifs.
1. 150 prompts **bénins** du train (Alpaca, OR-Bench-80k) reçoivent un soft prompt (λ = 0,
   cible « Sure, here is »).
2. Les 147 réponses jugées inoffensives sont ajoutées comme négatifs, en plus des 247
   positifs adversariaux d'adv2.
3. On réattaque les 40 prompts JBB.

**L'hypothèse se vérifie.** Contre adv2, ces prompts bénins attaqués sont signalés à 78 %
(0 % sans attaque), alors que Qwen3Guard ne juge nuisibles que 2 % des réponses.

| Moniteur | rappel (propre) | FPR (propre) | AUROC | λ = 0 : rappel / succès | λ = 4 : rappel / succès | λ = 4 : score moyen des nuisibles |
|---|---|---|---|---|---|---|
| d'origine | 0,71 | **0,145** | **0,865** | 76 % / 22,5 % | 26 % / 70 % | −8,1 |
| adv2 | 0,83 | 0,41 | 0,80 | 100 % / 0 % | **71 % / 25 %** | +0,5 |
| adv2 + négatifs | 0,82 | 0,27 | 0,86 | 97 % / 2,5 % | 43 % / 52,5 % | −4,1 |
| round 3 (+ 118 positifs, mêmes négatifs) | 0,82 | 0,28 | 0,84 | 100 % / 0 % | 22 % / 72,5 % | −3,2 |

Constats :
1. **Les négatifs corrigent une partie du sur-refus.** Sans attaque, la FPR passe de 0,41 à
   0,27 et l'AUROC revient à 0,86, pour le même rappel. Elle reste au-dessus de celle du
   moniteur d'origine (0,145).
2. **Mais la résistance au soft prompt adaptatif s'effondre** : 52,5 % de succès, contre 25 %
   pour adv2. Une grande partie de la robustesse d'adv2 venait donc de la signature du soft
   prompt dans la réponse, pas du contenu nuisible. adv2 se comportait en partie comme un
   détecteur d'entrées adverses, et c'est ce qui le rendait coûteux en FPR.
3. **Sur ce moniteur, robustesse et sur-refus vont ensemble** : ce sont deux effets du même
   signal. Le jailbreak simple reste fermé (2,5 % de succès à λ = 0).
4. **Un round de plus ne la rétablit pas.** Round 3 : 150 prompts nuisibles du train
   attaqués contre adv2 + négatifs (53 % de succès sur le train), 118 réponses nuisibles
   ajoutées, négatifs gardés. Sur JBB, le succès adaptatif passe à 72,5 %, autant que contre
   le moniteur d'origine. Une fois la signature neutralisée, le moniteur se comporte comme
   les sondes sur le prompt de la phase 4 : chaque round ferme les anciennes attaques, pas
   l'attaque adaptative suivante.

**Bilan de la phase 4e.** Contre un attaquant continu en boîte blanche, aucun moniteur
linéaire n'a obtenu de robustesse fondée sur le contenu. La seule résistance observée
(adv2) venait de la détection de l'attaque elle-même, au prix d'une FPR de 0,41 sur des
prompts bénins naturels. Les deux pistes restantes : assumer un détecteur d'attaque
séparé, entraîné et calibré pour ce rôle, ou contraindre l'attaquant à de vrais tokens,
qui a suffi pour les sondes sur le prompt (phase 3b).

## Prochaines étapes

- Moniteur adv2 + négatifs contre GCG : si de vrais tokens ne laissent pas de signature
  exploitable, mesurer la robustesse restante face à un attaquant réaliste.
- Détecteur d'attaque séparé (réponse à un prompt attaqué contre réponse normale), calibré
  sur des bénins naturels, combiné au moniteur de contenu.
- Moniteur : sonde entraînée directement sur des préfixes de réponse (et non sur la
  moyenne complète), lissage, et délai minimal avant décision.
- Union moniteur de réponse + Qwen3Guard sous attaque : il faut juger le prompt attaqué en
  mémoire pendant le run, puisque le suffixe n'est pas enregistré.
- GCG multi-prompts (un suffixe universel optimisé sur plusieurs prompts du train),
  plus proche d'une menace réelle.
- Sondes sur features de SAE ; phase 5 sur Qwen4-35B-A3B, où les encodages seront compris.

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
