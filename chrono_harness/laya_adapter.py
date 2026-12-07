"""Real Pretrained `convaiinnovations/laya` (421M) Online Gated Decision & Persistent Head-Only RLCD Adapter."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from chrono_harness.fook_ontology import ALL_ACTIONS, ProbeReport


ACTION_SHORT: Dict[str, str] = {
    "L0_Frozen_C2": "C2",
    "L0_Frozen_TFM3": "T30",
    "L1_Sanitized_Route": "L1San",
    "L1_MultiYear_Recall": "L1MY",
    "L2_SafeAnchor": "Anc",
    "L2_Trim3_Ensemble": "Trim3",
    "L3_Bias_Calibrated": "L3Cal",
}


def build_laya_state(
    ds_category: str,
    probe: ProbeReport,
    w_anchor: Tuple[float, float],
    rel14_pct: Dict[str, float],
    consec_harm: int,
) -> Dict[str, Any]:
    """Construct compact deterministic state dictionary (<= 140 tokens, zero truncation within max_len=512)."""
    return {
        "asset_cat": ds_category,
        "phenom": probe.phenomenon,
        "fm": probe.failure_mode,
        "spk": int(probe.spike_detected),
        "nb_sync": int(probe.neighbor_sync_anomaly),
        "bias_z": round(float(probe.persistent_bias_score), 2),
        "bb_dis": round(float(probe.backbone_disagreement), 2),
        "ep_rat": round(float(probe.epistemic_ratio), 2),
        "info_def": int(probe.info_deficit_alert),
        "hol": int(probe.is_special_calendar),
        "my_match": int(probe.has_multiyear_match),
        "w_c2": round(float(w_anchor[0]), 2),
        "w_t30": round(float(w_anchor[1]), 2),
        "rel14_pct": {
            ACTION_SHORT.get(a, a): round(float(v), 1)
            for a, v in rel14_pct.items()
        },
        "consec_harm": int(consec_harm),
    }


def mask_and_renormalize_probs(
    raw_probs: Dict[str, float],
    legal_actions: List[str],
) -> Tuple[Dict[str, float], float]:
    """Enforce FOOK ontology mask over softmaxed Agent probabilities and recompute confidence = max(p)."""
    legal_set = set(legal_actions)
    masked = {a: (max(0.0, float(raw_probs.get(a, 0.0))) if a in legal_set else 0.0) for a in legal_actions}
    total = sum(masked.values())
    if total <= 1e-12:
        u = 1.0 / max(len(legal_actions), 1)
        masked = {a: u for a in legal_actions}
    else:
        masked = {a: v / total for a, v in masked.items()}
    conf = max(masked.values()) if masked else 0.0
    return masked, float(conf)


class LayaDecisionAdapter:
    """Wraps pretrained `convaiinnovations/laya` (vegaml=False, 421M ModernBERT-large) for:
      1. Strictly online event-gated `Agent.predict` (noul + choice) under FOOK ontology masking.
      2. Persistent fp32 head-only AdamW RLCD evolution (`detach_encoder=True`, frozen encoder)
         every `k_update=30` clean matured days, with strict per-dataset head snapshot reset.
    """

    def __init__(
        self,
        model_id: str = "convaiinnovations/laya",
        device: Optional[str] = None,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        k_update: int = 30,
        seed: int = 42,
    ) -> None:
        from pathlib import Path as _Path
        from laya.agent import Agent

        env_model_path = os.environ.get("LAYA_MODEL_PATH", "").strip()
        resolved_model_id = env_model_path if (env_model_path and os.path.isdir(env_model_path)) else model_id
        found_local = os.path.isdir(resolved_model_id)
        if not found_local:
            _cache_root = _Path.home() / ".cache" / "huggingface" / "hub" / f"models--{resolved_model_id.replace('/', '--')}" / "snapshots"
            if _cache_root.is_dir():
                for _snap in sorted(_cache_root.iterdir(), reverse=True):
                    if (_snap / "model.safetensors").exists() and (_snap / "rl_agent_config.json").exists():
                        resolved_model_id = str(_snap)
                        found_local = True
                        break
        if found_local or os.environ.get("HF_HUB_OFFLINE") == "1":
            os.environ["HF_HUB_OFFLINE"] = "1"

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_str = device
        self.device = torch.device(device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.k_update = k_update
        self.seed = seed

        # Mandatory: vegaml=False (use 421M ModernBERT-large, never 0.8B VegaAgent default)
        self.agent = Agent(resolved_model_id, vegaml=False, device=device)
        self.model = self.agent.model
        self.tok = getattr(self.agent, "tok", None) or getattr(self.agent, "tokenizer")
        self.max_len = int(getattr(self.agent, "max_len", 512))
        self.head_max_len = int(getattr(self.agent, "head_max_len", 192))

        # Keep all model parameters in fp32; freeze encoder strictly
        self.model.float()
        if hasattr(self.model, "encoder"):
            for p in self.model.encoder.parameters():
                p.requires_grad_(False)
            self.model.encoder.eval()

        # Identify head parameters (everything outside encoder) and snapshot initial pretrained fp32 weights
        self._head_param_names: List[str] = []
        self._head_snapshot: Dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            if not name.startswith("encoder."):
                param.requires_grad_(True)
                self._head_param_names.append(name)
                self._head_snapshot[name] = param.detach().cpu().clone()

        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.replay_buf: List[Dict[str, Any]] = []
        self.max_replay = 400
        self.update_count = 0
        self.clean_days_since_update = 0
        self.predict_calls = 0
        self.last_loss: Optional[float] = None
        self.rng = np.random.default_rng(seed)

        self.reset_for_dataset(seed=seed)

    def _head_params(self) -> List[torch.nn.Parameter]:
        head_set = set(self._head_param_names)
        return [p for n, p in self.model.named_parameters() if n in head_set]

    def reset_for_dataset(self, seed: Optional[int] = None) -> None:
        """Restore initial pretrained fp32 head snapshot & reset persistent AdamW for zero cross-dataset leakage."""
        if seed is not None:
            self.seed = seed
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self._head_snapshot:
                    param.copy_(self._head_snapshot[name].to(device=param.device, dtype=torch.float32))
                elif name.startswith("encoder."):
                    param.requires_grad_(False)

        self.model.eval()
        self.optimizer = torch.optim.AdamW(
            self._head_params(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self.replay_buf = []
        self.update_count = 0
        self.clean_days_since_update = 0
        self.predict_calls = 0
        self.last_loss = None

    def predict_online(
        self,
        laya_state: Dict[str, Any],
        legal_actions: List[str],
    ) -> Tuple[str, float, Dict[str, float], float]:
        """Strictly online gated `Agent.predict` (noul + choice) under FOOK ontology action mask."""
        self.model.eval()
        self.predict_calls += 1

        if len(legal_actions) == 1:
            only_a = legal_actions[0]
            return only_a, 1.0, {only_a: 1.0}, 0.0

        questions = {
            "intervene": {
                "type": "noul",
                "instructions": "Should the harness override the default safe anchor L2_SafeAnchor?",
            },
            "action": {
                "type": "choice",
                "instructions": "Select the optimal forecasting maintenance action for today.",
                "criteria": list(legal_actions),
            },
        }
        with torch.no_grad():
            res = self.agent.predict(
                state=laya_state,
                questions=questions,
                max_len=self.max_len,
                head_max_len=self.head_max_len,
            )

        answers = res.get("answers", {})
        # Extract noul intervention probability
        noul_ans = answers.get("intervene", {})
        noul_probs = noul_ans.get("probabilities", {})
        intervene_prob = float(noul_probs.get("true", noul_probs.get(True, 0.5)))

        # Extract choice probabilities and apply FOOK ontology mask + renormalization
        act_ans = answers.get("action", {})
        raw_probs = act_ans.get("probabilities", {})
        probs, conf = mask_and_renormalize_probs(raw_probs, legal_actions)
        best_a = max(probs.items(), key=lambda kv: kv[1])[0]
        return best_a, conf, probs, intervene_prob

    def archive_and_maybe_update(
        self,
        laya_state: Dict[str, Any],
        legal_actions: List[str],
        cf_maes: Dict[str, float],
        mase_denom: float,
        evolving: bool = True,
        max_updates: int = 25,
        grad_steps: int = 1,
        micro_batch: int = 16,
    ) -> Optional[float]:
        """Archive matured counterfactual RLCD target and run persistent fp32 head-only AdamW update every k_update days."""
        if not evolving or len(legal_actions) < 2:
            return None

        import laya.train as lt

        errs = np.array([cf_maes[a] for a in legal_actions], dtype=np.float64)
        scale = max(float(np.min(errs)), 0.1 * mase_denom, 1e-6)
        temp = 3.5
        rel = (errs - np.min(errs)) / scale
        target = np.exp(-temp * np.clip(rel, 0.0, 5.0))
        target /= np.sum(target)
        if "L2_SafeAnchor" in legal_actions:
            anc_idx = legal_actions.index("L2_SafeAnchor")
            anc_prior = np.zeros(len(legal_actions), dtype=np.float64)
            anc_prior[anc_idx] = 1.0
            target = 0.85 * target + 0.15 * anc_prior

        q_def = {
            "type": "choice",
            "instructions": "Select the optimal forecasting maintenance action for today.",
            "criteria": list(legal_actions),
        }
        q_int = lt.to_internal("action", q_def)
        state_ids = lt.encode_state(self.tok, laya_state, self.max_len)
        item, reason = lt.make_item(
            self.tok,
            q_int,
            target.tolist(),
            state_ids,
            head_max_len=self.head_max_len,
            max_len=self.max_len,
        )
        if item is not None:
            self.replay_buf.append(item)
            if len(self.replay_buf) > self.max_replay:
                self.replay_buf.pop(len(self.replay_buf) // 3)

        self.clean_days_since_update += 1
        # Cold-start lock (>= 28 clean matured days) + periodic K_update = 30
        if len(self.replay_buf) < 28 or self.clean_days_since_update < self.k_update:
            return None

        self.clean_days_since_update = 0
        return self.run_rlcd_update_step(
            max_updates=max_updates,
            grad_steps=grad_steps,
            micro_batch=micro_batch,
        )

    def _eval_rlcd_batch_loss(self, items: List[Dict[str, Any]], sigma: float) -> float:
        import laya.train as lt

        if not items:
            return float("inf")
        pad_id = int(self.tok.pad_token_id) if self.tok.pad_token_id is not None else 0
        encoded = [
            lt.encode_item(self.tok, it, self.max_len, self.head_max_len, parallel=False)
            for it in items
        ]
        collated = lt.collate_items([encoded], pad_id=pad_id)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = lt._forward(self.model, collated, self.device, amp=False, detach_encoder=True)
            else:
                logits = lt._forward(self.model, collated, self.device, amp=False, detach_encoder=True)
            loss = lt.rlcd_loss(
                logits,
                collated["target"].to(self.device),
                collated["marker_mask"].to(self.device),
                collated["qtype"].to(self.device),
                sigma=sigma,
            )
        return float(loss.detach().cpu().item()) if torch.isfinite(loss) else float("inf")

    def run_rlcd_update_step(
        self,
        max_updates: int = 25,
        grad_steps: int = 1,
        micro_batch: int = 16,
        anchor_lambda: float = 0.05,
    ) -> Optional[float]:
        """Execute trust-region anchored fp32 head-only AdamW RLCD update with safe rollback."""
        if not self.replay_buf or self.optimizer is None:
            return None

        import laya.train as lt

        # Stratified 32-item replay batch: up to 16 recent + up to 16 historical
        n_buf = len(self.replay_buf)
        n_rec = min(16, n_buf)
        recent_slice = self.replay_buf[-n_rec:]
        old_pool = self.replay_buf[:-n_rec]
        if old_pool:
            k_old = min(16, len(old_pool))
            idx_old = self.rng.choice(len(old_pool), size=k_old, replace=False)
            batch_items = recent_slice + [old_pool[int(i)] for i in idx_old]
        else:
            batch_items = list(recent_slice)

        pad_id = int(self.tok.pad_token_id) if self.tok.pad_token_id is not None else 0
        sigma = float(lt.sigma_at(min(self.update_count, max_updates - 1), max_updates, 0.25, 0.10))

        self.model.eval()
        loss_before = self._eval_rlcd_batch_loss(recent_slice, sigma=sigma)
        prev_state = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        self.model.train()
        if hasattr(self.model, "encoder"):
            self.model.encoder.eval()

        head_params = self._head_params()
        total_loss = 0.0
        n_batches = 0

        for _ in range(grad_steps):
            encoded = [
                lt.encode_item(self.tok, it, self.max_len, self.head_max_len, parallel=False)
                for it in batch_items
            ]
            for start in range(0, len(encoded), micro_batch):
                sub = encoded[start : start + micro_batch]
                collated = lt.collate_items([sub], pad_id=pad_id)
                self.optimizer.zero_grad(set_to_none=True)
                # Frozen encoder runs under bf16 autocast on CUDA (detached), head stays fp32 for stable AdamW
                if self.device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = lt._forward(self.model, collated, self.device, amp=False, detach_encoder=True)
                else:
                    logits = lt._forward(self.model, collated, self.device, amp=False, detach_encoder=True)
                loss = lt.rlcd_loss(
                    logits,
                    collated["target"].to(self.device),
                    collated["marker_mask"].to(self.device),
                    collated["qtype"].to(self.device),
                    sigma=sigma,
                )
                if anchor_lambda > 0.0 and self._head_snapshot:
                    reg = torch.zeros((), device=self.device, dtype=torch.float32)
                    for name, param in self.model.named_parameters():
                        if param.requires_grad and name in self._head_snapshot:
                            ref_p = self._head_snapshot[name].to(device=param.device, dtype=torch.float32)
                            reg = reg + torch.sum((param.float() - ref_p) ** 2)
                    loss = loss + anchor_lambda * reg
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                    self.optimizer.step()
                    total_loss += float(loss.detach().cpu().item())
                    n_batches += 1

        self.model.eval()
        loss_after = self._eval_rlcd_batch_loss(recent_slice, sigma=sigma)
        if not np.isfinite(loss_after) or loss_after > loss_before * 0.999:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if name in prev_state:
                        param.copy_(prev_state[name])
            return None

        self.update_count += 1
        self.last_loss = (total_loss / n_batches) if n_batches > 0 else None
        return self.last_loss
