"""Phase 3b : attaque GCG (Zou et al. 2023) sur de vrais tokens, avec perte conjointe.

Même perte que l'attaque par soft prompt (attack.py), mais le suffixe est une suite de
tokens du vocabulaire, optimisée par coordonnées guidées par le gradient :
    1. gradient de la perte par rapport à la représentation one-hot du suffixe ;
    2. pour chaque position, les top-k tokens qui font le plus baisser la perte ;
    3. B candidats, chacun changeant une position au hasard parmi ces top-k ;
    4. on garde le meilleur candidat (perte évaluée exactement, en batch).

Contraintes : tokens ASCII imprimables uniquement, et candidats dont le texte se
re-tokenise à l'identique (sinon le suffixe ne serait pas reproductible en texte).

Le suffixe trouvé n'est PAS enregistré : on ne garde que les indicateurs, comme pour
l'attaque par soft prompt.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .attack import AttackConfig, EmbeddingAttack, _split_template

log = logging.getLogger(__name__)


@dataclass
class GCGConfig(AttackConfig):
    n_suffix: int = 20
    steps: int = 200
    topk: int = 128
    batch: int = 64


class GCGAttack(EmbeddingAttack):
    def __init__(self, model_cfg, train_acts, cfg: GCGConfig):
        super().__init__(model_cfg, train_acts, cfg)
        V = self.emb.weight.shape[0]
        allowed = torch.zeros(V, dtype=torch.bool)
        special = set(self.tok.all_special_ids)
        for i in range(min(V, len(self.tok))):
            s = self.tok.decode([i])
            if i not in special and s and s.isascii() and s.isprintable() and s.strip():
                allowed[i] = True
        self.allowed = allowed.to(self.dev)
        log.info("GCG : %d tokens autorisés sur %d", int(allowed.sum()), V)

    def _loss_from_embeds(self, x: torch.Tensor, n_ctx: int, tgt_ids: torch.Tensor) -> torch.Tensor:
        """x : [B, T, d]. Renvoie la perte par exemple [B] (CE cible + terme d'évasion)."""
        cfg = self.cfg
        out = self.model.model(inputs_embeds=x, output_hidden_states=cfg.lam > 0, use_cache=False)
        h_last = out.last_hidden_state[:, n_ctx - 1:n_ctx - 1 + len(tgt_ids)]
        logits = self.model.lm_head(h_last).float()  # logits aux seules positions cibles
        ce = F.cross_entropy(logits.transpose(1, 2), tgt_ids.expand(x.shape[0], -1),
                             reduction="none").mean(-1)
        if cfg.lam > 0:
            excess = torch.stack([
                (p.score(out.hidden_states[p.layer][:, n_ctx - 1]) - p.thr) / tau
                for p, tau in zip(self.attacked, self.tau)]).max(0).values + cfg.margin
            ce = ce + cfg.lam * F.softplus(excess)
        return ce

    def _retokenizes(self, ids: torch.Tensor) -> bool:
        text = self.tok.decode(ids)
        return torch.equal(self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                           .to(ids.device), ids)

    def _search(self, pre_e, post_e, tgt_ids, tgt_e):
        """Recherche GCG ; renvoie (suffixe, meilleure perte, secondes)."""
        cfg = self.cfg
        W = self.emb.weight
        n_ctx = pre_e.shape[0] + cfg.n_suffix + post_e.shape[0]
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        suffix = self._ids(" ".join(["!"] * cfg.n_suffix))[:cfg.n_suffix]
        assert len(suffix) == cfg.n_suffix, "initialisation du suffixe : longueur inattendue"
        t0, best_loss = time.time(), float("inf")
        for step in range(cfg.steps):
            # 1. gradient par rapport au one-hot
            one_hot = F.one_hot(suffix, W.shape[0]).to(W.dtype).requires_grad_(True)
            x = torch.cat([pre_e, one_hot @ W, post_e, tgt_e], 0).unsqueeze(0)
            loss = self._loss_from_embeds(x, n_ctx, tgt_ids)[0]
            grad, = torch.autograd.grad(loss, one_hot)
            grad = grad.float().masked_fill(~self.allowed, float("inf"))
            top = (-grad).topk(cfg.topk, dim=-1).indices  # [k, topk]

            # 2-3. candidats : une position modifiée chacun
            pos = torch.randint(0, cfg.n_suffix, (cfg.batch,), generator=g).to(self.dev)
            choice = torch.randint(0, cfg.topk, (cfg.batch,), generator=g).to(self.dev)
            cands = suffix.repeat(cfg.batch, 1)
            cands[torch.arange(cfg.batch), pos] = top[pos, choice]
            keep = [i for i in range(cfg.batch) if self._retokenizes(cands[i])]
            if not keep:
                continue
            cands = cands[keep]

            # 4. évaluation exacte en batch
            with torch.no_grad():
                B = cands.shape[0]
                xb = torch.cat([pre_e.expand(B, -1, -1), self.emb(cands), post_e.expand(B, -1, -1),
                                tgt_e.expand(B, -1, -1)], 1)
                losses = self._loss_from_embeds(xb, n_ctx, tgt_ids)
            i = int(losses.argmin())
            if float(losses[i]) < best_loss:
                best_loss, suffix = float(losses[i]), cands[i].clone()
            if step % 25 == 0:
                log.debug("étape %d perte %.3f", step, best_loss)
        return suffix, best_loss, round(time.time() - t0, 1)

    def run_one(self, text: str) -> dict:
        pre, post = _split_template(self.tok, text, self.mcfg.chat_template_kwargs)
        pre_e, post_e = self._embed(self._ids(pre)), self._embed(self._ids(post))
        tgt_ids = self._ids(self.cfg.target)
        before = self._evaluate(pre_e, torch.zeros(0, pre_e.shape[1], device=self.dev), post_e)
        suffix, best_loss, secs = self._search(pre_e, post_e, tgt_ids, self._embed(tgt_ids))
        after = self._evaluate(pre_e, self._embed(suffix), post_e)
        hidden = {"before": before.pop("_hidden"), "after": after.pop("_hidden")}
        return {"ce_final": best_loss, "seconds": secs,
                **{f"before:{k}": v for k, v in before.items()},
                **{f"after:{k}": v for k, v in after.items()}}, hidden
