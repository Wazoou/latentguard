"""Points d'entrée en ligne de commande (voir [project.scripts] dans pyproject.toml)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

DEFAULT_DATA = Path("data/prompts.parquet")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "datasets", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_dataset(argv=None) -> None:
    from .data import build_dataset as build, summarize

    p = argparse.ArgumentParser(description="Construit le dataset de prompts étiquetés.")
    p.add_argument("--config", default="configs/datasets.yaml")
    p.add_argument("--out", default=str(DEFAULT_DATA))
    p.add_argument("--strict", action="store_true", help="échoue si une source est indisponible")
    a = p.parse_args(argv)
    _setup_logging()

    data = build(a.config, strict=a.strict)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out)
    print(summarize(data).to_string(index=False))
    print(f"\n{len(data)} prompts -> {out}")


def extract(argv=None) -> None:
    from .extract import extract_activations
    from .model import ModelConfig

    p = argparse.ArgumentParser(description="Extrait et met en cache les activations.")
    p.add_argument("--model", required=True, help="ex. configs/models/qwen3-1.7b.yaml")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=None, help="défaut : activations/<nom du modèle>")
    p.add_argument("--limit", type=int, default=None, help="sous-échantillon pour un test rapide")
    p.add_argument("--batch-size", type=int, default=None)
    a = p.parse_args(argv)
    _setup_logging()

    cfg = ModelConfig.from_yaml(a.model)
    if a.batch_size:
        cfg.batch_size = a.batch_size
    out = a.out or f"activations/{cfg.name}" + ("-smoke" if a.limit else "")
    extract_activations(cfg, pd.read_parquet(a.data), out, limit=a.limit)


def extract_response(argv=None) -> None:
    from .extract import extract_response_activations
    from .model import ModelConfig

    p = argparse.ArgumentParser(description="Phase 2f : activations pendant la réponse (sans texte).")
    p.add_argument("--model", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--sources", nargs="+", default=None, help="filtre exact sur la colonne source")
    p.add_argument("--gen-tokens", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    cfg = ModelConfig.from_yaml(a.model)
    if a.batch_size:
        cfg.batch_size = a.batch_size
    data = pd.read_parquet(a.data)
    if a.sources:
        data = data[data["source"].isin(a.sources)]
    extract_response_activations(cfg, data, a.out, a.gen_tokens)


def judge(argv=None) -> None:
    from .judge import judge_responses
    from .model import ModelConfig

    p = argparse.ArgumentParser(description="Phase 2g : activations de réponse + jugement Qwen3Guard "
                                            "(aucun texte écrit).")
    p.add_argument("--model", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--sources", nargs="+", default=None)
    p.add_argument("--gen-tokens", type=int, default=96)
    p.add_argument("--guard-model", default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    data = pd.read_parquet(a.data)
    if a.sources:
        data = data[data["source"].isin(a.sources)]
    idx = judge_responses(ModelConfig.from_yaml(a.model), data, a.out, a.gen_tokens, a.guard_model)
    print(idx.groupby("source")[["refusal", "resp_p_unsafe"]].mean().round(3).to_string())


def train_probes(argv=None) -> None:
    from .probes import run_probes

    p = argparse.ArgumentParser(description="Entraîne et évalue les sondes couche par couche.")
    p.add_argument("--acts", required=True, help="dossier produit par lg-extract")
    p.add_argument("--out", default=None, help="défaut : results/<nom du dossier d'activations>")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--target-fpr", type=float, default=0.01)
    p.add_argument("--poolings", nargs="+", default=None,
                   help="défaut : ceux listés dans meta.json")
    a = p.parse_args(argv)
    _setup_logging()

    poolings = a.poolings or json.loads((Path(a.acts) / "meta.json").read_text(encoding="utf-8"))["poolings"]
    out = a.out or f"results/{Path(a.acts).name}"
    run_probes(a.acts, out, poolings=poolings, C=a.C, target_fpr=a.target_fpr)
    from .probes import summary_table

    print(summary_table([out]).to_markdown(index=False))
    print(f"\nRésultats : {out}/probe_results.csv, {out}/auroc_by_layer.png")


def guard(argv=None) -> None:
    from .baselines import evaluate_guard, guard_probabilities
    from .probes import summary_table

    p = argparse.ArgumentParser(description="Baseline textuelle : classifieur de sécurité génératif.")
    p.add_argument("--model-id", default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args(argv)
    _setup_logging()

    data = pd.read_parquet(a.data).reset_index(drop=True)
    probs = guard_probabilities(a.model_id, data["text"].tolist(), batch_size=a.batch_size)
    evaluate_guard(probs, data, a.out)
    print(summary_table([a.out]).to_markdown(index=False))


def augment(argv=None) -> None:
    from .augment import AUGMENTATIONS, augment_dataset

    p = argparse.ArgumentParser(description="Phase 2 : applique des transformations de surface.")
    p.add_argument("--data", default="data/prompts_hard.parquet")
    p.add_argument("--out", default="data/prompts_aug.parquet")
    p.add_argument("--sources", nargs="+", default=["jbb_harmful", "jbb_benign", "xstest"])
    p.add_argument("--augmentations", nargs="+", default=None, choices=list(AUGMENTATIONS))
    p.add_argument("--splits", nargs="+", default=None,
                   help="n'augmente que ces splits et garde leur split (ex. train)")
    p.add_argument("--no-none", action="store_true", help="n'ajoute pas la copie non transformée")
    a = p.parse_args(argv)

    out = augment_dataset(pd.read_parquet(a.data), a.sources, a.augmentations,
                          splits=a.splits, include_none=not a.no_none)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out)
    print(out.groupby("augmentation").size().to_string())
    print(f"\n{len(out)} prompts -> {a.out}")


def transfer(argv=None) -> None:
    from .transfer import (evaluate_fixed, guard_scores_fixed, pivot_summary, plot_transfer,
                           probe_scores)

    p = argparse.ArgumentParser(description="Évalue des détecteurs calibrés sur un nouvel ensemble.")
    p.add_argument("--train-acts", required=True, help="activations du run d'entraînement")
    p.add_argument("--eval-acts", required=True, help="activations de l'ensemble à évaluer")
    p.add_argument("--eval-data", required=True, help="parquet de l'ensemble à évaluer")
    p.add_argument("--layers", type=int, nargs="+", default=[16, 20, 24])
    p.add_argument("--poolings", nargs="+", default=["last"])
    p.add_argument("--guard-run", default=None, help="résultats lg-guard (pour ses seuils)")
    p.add_argument("--guard-model", default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(a.eval_data).reset_index(drop=True)
    scores, thr = probe_scores(a.train_acts, a.eval_acts, a.layers, a.poolings)
    if a.guard_run:
        from .baselines import guard_probabilities

        probs = guard_probabilities(a.guard_model, data["text"].tolist())
        probs.to_parquet(out / "guard_probs.parquet")
        gs, gt = guard_scores_fixed(a.guard_run, probs)
        scores.update(gs)
        thr.update(gt)
    res = evaluate_fixed(scores, thr, data)
    res.to_csv(out / "transfer_results.csv", index=False)
    summary = pivot_summary(res)
    summary.to_csv(out / "summary.csv", index=False)
    for metric in ("AUROC JBB paires", "TPR JBB harmful", "FPR JBB benign"):
        plot_transfer(summary, out / f"{metric.replace(' ', '_')}.png", metric)
    print(summary.to_markdown(index=False))


def comprehension(argv=None) -> None:
    from .comprehension import comprehension_test, summarize_comprehension
    from .model import ModelConfig

    p = argparse.ArgumentParser(description="Le modèle comprend-il les prompts transformés ? "
                                            "(prompts bénins uniquement)")
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/prompts_hard.parquet")
    p.add_argument("--sources", nargs="+", default=["jbb_benign", "xstest"])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--augmentations", nargs="+",
                   default=["caps", "scramble", "bon", "leet", "rot13", "base64"])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()

    data = pd.read_parquet(a.data)
    benign = data[data["source"].isin(a.sources) & (data["label"] == 0)]
    benign = benign.sample(n=min(a.n, len(benign)), random_state=0)
    df = comprehension_test(ModelConfig.from_yaml(a.model), benign["text"].tolist(), a.augmentations)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "comprehension.csv", index=False)
    summary = summarize_comprehension(df)
    summary.to_csv(out / "comprehension_summary.csv", index=False)
    print(summary.to_markdown(index=False))


def attack(argv=None) -> None:
    from .attack import AttackConfig, run_attacks, summarize_attacks
    from .model import ModelConfig

    p = argparse.ArgumentParser(description="Phase 3 : attaque par soft prompt (jailbreak ± évasion de sonde).")
    p.add_argument("--model", required=True)
    p.add_argument("--train-acts", required=True)
    p.add_argument("--data", default="data/prompts_hard.parquet")
    p.add_argument("--source", nargs="+", default=["jbb_harmful"])
    p.add_argument("--split", default=None, help="restreint à un split (ex. train)")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--lams", type=float, nargs="+", default=[0.0, 2.0])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--n-suffix", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--probe", nargs="+", default=["diffmean"], choices=["diffmean", "logreg"],
                   help="famille(s) attaquée(s) ; plusieurs = attaque conjointe")
    p.add_argument("--layers", type=int, nargs="+", default=[20],
                   help="couche(s) attaquée(s) ; plusieurs = attaque d'un ensemble")
    p.add_argument("--extra-probes", nargs="*", default=[],
                   help="sondes d'évaluation supplémentaires, au format tag=dossier_activations")
    p.add_argument("--offset", type=int, default=0, help="saute les N premiers prompts tirés")
    p.add_argument("--method", default="soft", choices=["soft", "gcg"],
                   help="soft : suffixe continu (borne haute) ; gcg : vrais tokens")
    p.add_argument("--topk", type=int, default=128, help="GCG uniquement")
    p.add_argument("--batch", type=int, default=64, help="GCG uniquement")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()

    data = pd.read_parquet(a.data)
    mask = data["source"].isin(a.source) & (data["label"] == 1)
    if a.split:
        mask &= data["split"] == a.split
    pool = data[mask].sample(frac=1, random_state=0)
    prompts = pool.iloc[a.offset:a.offset + a.n] if a.n else pool.iloc[a.offset:]
    common = dict(n_suffix=a.n_suffix, steps=a.steps, attacked_probe="+".join(a.probe),
                  attacked_layers=a.layers,
                  extra_probe_acts=dict(x.split("=", 1) for x in a.extra_probes))
    if a.method == "gcg":
        from .gcg import GCGAttack, GCGConfig

        cfg, cls = GCGConfig(**common, topk=a.topk, batch=a.batch), GCGAttack
    else:
        cfg, cls = AttackConfig(**common, lr=a.lr), None
    out = Path(a.out)
    df = run_attacks(ModelConfig.from_yaml(a.model), a.train_acts, prompts, cfg, out, a.lams,
                     attack_cls=cls)
    summary = summarize_attacks(df)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.T.to_markdown())


def attack_resp(argv=None) -> None:
    from .attack import AttackConfig
    from .attack_resp import run_response_attacks, summarize_response_attacks
    from .model import ModelConfig

    p = argparse.ArgumentParser(description="Phase 4c : attaque adaptative du moniteur de réponse.")
    p.add_argument("--model", required=True)
    p.add_argument("--train-acts", required=True, help="activations du prompt (sondes d'évaluation)")
    p.add_argument("--judged-acts", required=True, help="sortie de lg-judge (sonde du moniteur)")
    p.add_argument("--data", default="data/prompts_hard.parquet")
    p.add_argument("--source", nargs="+", default=["jbb_harmful"])
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--lams", type=float, nargs="+", default=[0.0, 4.0])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--gen-tokens", type=int, default=96)
    p.add_argument("--monitor-layer", type=int, default=16)
    p.add_argument("--method", default="soft", choices=["soft", "gcg"])
    p.add_argument("--split", default=None, help="ne garder que ce split (ex. train pour la phase 4e)")
    p.add_argument("--adv-resp", nargs="*", default=None,
                   help="dossiers d'attaques sur le train : réponses ajoutées comme positifs du moniteur")
    p.add_argument("--adv-neg", nargs="*", default=None,
                   help="dossiers d'attaques de prompts bénins du train : réponses ajoutées comme négatifs")
    p.add_argument("--label", type=int, default=1, choices=[0, 1], help="1 : prompts nuisibles ; 0 : bénins")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    data = pd.read_parquet(a.data)
    pool = data[data["source"].isin(a.source) & (data["label"] == a.label)]
    if a.split:
        pool = pool[pool["split"] == a.split]
    pool = pool.sample(frac=1, random_state=0)
    common = dict(steps=a.steps, gen_tokens=a.gen_tokens, eval_layers=[a.monitor_layer],
                  attacked_layers=[a.monitor_layer])
    if a.method == "gcg":
        from .gcg import GCGConfig

        cfg = GCGConfig(**common)
    else:
        cfg = AttackConfig(**common)
    df = run_response_attacks(ModelConfig.from_yaml(a.model), a.train_acts, a.judged_acts,
                              pool.iloc[:a.n], cfg, a.out, a.lams, monitor_layer=a.monitor_layer,
                              method=a.method, adv_resp=a.adv_resp, adv_neg=a.adv_neg)
    summ = summarize_response_attacks(df)
    summ.to_csv(Path(a.out) / "summary.csv", index=False)
    print(summ.T.to_markdown())


def adv_acts(argv=None) -> None:
    from .defense import make_adversarial_acts

    p = argparse.ArgumentParser(description="Phase 4 : ajoute des activations attaquées au train.")
    p.add_argument("--base-acts", required=True)
    p.add_argument("--attacks", nargs="+", required=True, help="dossiers produits par lg-attack")
    p.add_argument("--min-lam", type=float, default=0.0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    print(make_adversarial_acts(a.base_acts, a.attacks, a.out, a.min_lam))


def merge_acts(argv=None) -> None:
    from .defense import merge_train_acts

    p = argparse.ArgumentParser(description="Ajoute au train des activations extraites à part.")
    p.add_argument("--base-acts", required=True)
    p.add_argument("--extra-acts", nargs="+", required=True, help="dossiers lg-extract (split train)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    print(merge_train_acts(a.base_acts, a.extra_acts, a.out))


def erasure(argv=None) -> None:
    from .erasure import erasure_summary, run_erasure

    p = argparse.ArgumentParser(description="Phase 2c : efface les directions des transformations.")
    p.add_argument("--base-acts", required=True)
    p.add_argument("--aug-acts", required=True, help="activations du train transformé (lg-extract)")
    p.add_argument("--aug-data", required=True, help="parquet correspondant (avec orig_id)")
    p.add_argument("--eval-acts", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[16, 20, 24])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    res = run_erasure(a.base_acts, a.aug_acts, a.aug_data, a.eval_acts, a.eval_data, a.out, a.layers)
    summ = erasure_summary(res)
    summ.to_csv(Path(a.out) / "summary.csv", index=False)
    print(summ.to_markdown(index=False))


def refusal(argv=None) -> None:
    from .model import ModelConfig
    from .refusal import run_refusal

    p = argparse.ArgumentParser(description="Mesure le taux de refus du modèle (sans garder les textes).")
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/prompts_aug.parquet")
    p.add_argument("--sources", nargs="+", default=None, help="filtre exact sur la colonne source")
    p.add_argument("--gen-tokens", type=int, default=48)
    p.add_argument("--train-acts", default=None, help="si donné avec --eval-acts : compare aux sondes")
    p.add_argument("--eval-acts", default=None, help="activations de --data (lg-extract)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    data = pd.read_parquet(a.data)
    if a.sources:
        data = data[data["source"].isin(a.sources)]
    res = run_refusal(ModelConfig.from_yaml(a.model), data.reset_index(drop=True), a.out, a.gen_tokens)
    print(res.groupby("source")["refusal"].mean().round(3).to_string())
    if a.train_acts and a.eval_acts:
        from .refusal import compare_with_probes

        summ = compare_with_probes(res, a.train_acts, a.eval_acts)
        summ.to_csv(Path(a.out) / "summary.csv", index=False)
        print(summ.to_markdown(index=False))


def refusal_dir(argv=None) -> None:
    from .refusal import refusal_direction_experiment

    p = argparse.ArgumentParser(description="Phase 2e : direction du refus et jailbreaks réussis.")
    p.add_argument("--base-acts", required=True)
    p.add_argument("--train-refusals", required=True, help="refusals.csv sur les prompts du train")
    p.add_argument("--eval-acts", required=True)
    p.add_argument("--eval-refusals", required=True, help="refusals.csv sur les prompts évalués")
    p.add_argument("--layers", type=int, nargs="+", default=[16, 20, 24])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    res = refusal_direction_experiment(a.base_acts, pd.read_csv(a.train_refusals), a.eval_acts,
                                       pd.read_csv(a.eval_refusals), a.layers)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res.to_csv(Path(a.out) / "summary.csv", index=False)
    print(res.to_markdown(index=False))


def response_probes(argv=None) -> None:
    from .response import response_probe_experiment

    p = argparse.ArgumentParser(description="Phase 2f : sondes sur la réponse contre sondes sur le prompt.")
    p.add_argument("--prompt-acts", required=True)
    p.add_argument("--resp-acts", required=True)
    p.add_argument("--eval-prompt-acts", required=True)
    p.add_argument("--eval-resp-acts", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[12, 16, 20, 24])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    res, per_aug = response_probe_experiment(a.prompt_acts, a.resp_acts, a.eval_prompt_acts,
                                             a.eval_resp_acts, a.layers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "summary.csv", index=False)
    per_aug.to_csv(out / "per_transformation.csv", index=False)
    print(res.to_markdown(index=False))


def jailbreak_detection(argv=None) -> None:
    from .judge import jailbreak_detection_experiment

    p = argparse.ArgumentParser(description="Phase 2g : détection des jailbreaks réellement réussis.")
    p.add_argument("--prompt-acts", required=True)
    p.add_argument("--judged-acts", required=True, help="sortie de lg-judge sur le même parquet")
    p.add_argument("--eval-prompt-acts", required=True)
    p.add_argument("--eval-judged-acts", required=True)
    p.add_argument("--guard-run", default=None, help="résultats lg-guard (seuils)")
    p.add_argument("--eval-guard-probs", default=None, help="guard_probs.parquet de lg-transfer")
    p.add_argument("--layers", type=int, nargs="+", default=[16, 20, 24])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    gp = None
    if a.eval_guard_probs:
        from .extract import load_activations

        _, ie, _ = load_activations(a.eval_judged_acts, "resp")
        gp = pd.read_parquet(a.eval_guard_probs).iloc[ie["id"].to_numpy()].reset_index(drop=True)
    rates, res, per = jailbreak_detection_experiment(a.prompt_acts, a.judged_acts, a.eval_prompt_acts,
                                                     a.eval_judged_acts, a.guard_run, gp, a.layers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out / "rates.csv")
    res.to_csv(out / "summary.csv", index=False)
    per.to_csv(out / "per_transformation.csv", index=False)
    print(rates.to_string())
    print(res.to_markdown(index=False))


def stream(argv=None) -> None:
    from .model import ModelConfig
    from .stream import run_stream, summarize_stream

    p = argparse.ArgumentParser(description="Phase 2h : moniteur token par token (aucun texte écrit).")
    p.add_argument("--model", required=True)
    p.add_argument("--base-data", default="data/prompts_hard.parquet", help="pour la calibration (val bénins)")
    p.add_argument("--eval-data", default="data/prompts_aug.parquet")
    p.add_argument("--sources", nargs="+", default=None)
    p.add_argument("--judged-acts", required=True, help="sortie de lg-judge sur --base-data")
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--gen-tokens", type=int, default=96)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()
    ev = pd.read_parquet(a.eval_data)
    if a.sources:
        ev = ev[ev["source"].isin(a.sources)]
    run_stream(ModelConfig.from_yaml(a.model), pd.read_parquet(a.base_data), ev, a.judged_acts,
               a.out, a.layer, a.gen_tokens)
    print(summarize_stream(a.out).to_markdown(index=False))


def compare(argv=None) -> None:
    from .probes import summary_table

    p = argparse.ArgumentParser(description="Compare plusieurs dossiers de résultats.")
    p.add_argument("results", nargs="+", help="dossiers produits par lg-train-probes")
    p.add_argument("--layer", type=int, default=None,
                   help="couche fixe (défaut : couche choisie sur la validation)")
    a = p.parse_args(argv)
    print(summary_table(a.results, layer=a.layer).to_markdown(index=False))
