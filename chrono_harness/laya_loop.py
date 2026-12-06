"""Nested Dual-Loop Harness (TSFMHarnessLoop) with Self-Evolving Calibrated Decision Engine.

Implements:
- Inner Loop (Forecast-Time Synchronous Loop):
    M1/M2 (4-layer probes + ontology action mask) -> M5 (Laya-interface decision engine: noul/choice/score)
    -> M3 (shadow execution) -> M4 (pre-release physics + matured backtest verify)
    -> Ontology-guided pruning & re-planning up to K_max steps -> Conformalized release / L0 fallback.
- Outer Loop (Delayed Settlement & Counterfactual Parametric RSI):
    When labels mature at t + lag, settle counterfactual errors across all shadow actions,
    revise multi-year episodic ledger, and update decision policy parameters via RLCD-style
    proper-scoring counterfactual distillation with anti-forgetting replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from chrono_harness.fook_ontology import (
    ALL_ACTIONS,
    DomainOntologyConfig,
    FOOKOntologyKernel,
    ProbeReport,
    compute_night_zero_mask,
)
from chrono_harness.laya_adapter import LayaDecisionAdapter, build_laya_state, mask_and_renormalize_probs
from chrono_harness.sandbox_and_gate import CounterfactualShadowSandbox


ACTION_TO_IDX = {a: i for i, a in enumerate(ALL_ACTIONS)}
NUM_ACTIONS = len(ALL_ACTIONS)


class SelfEvolvingDecisionPolicy:
    """Compact parametric System-1 decision model (Laya-compatible noul/choice/score interface).

    Trained online via Counterfactual RLCD (soft proper-scoring target over all shadow actions
    once ground-truth matures) with a stratified replay buffer to retain multi-year knowledge.
    Optionally fuses zero-shot prior logits from convaiinnovations/laya when enabled.
    """

    def __init__(self, feat_dim: int, lr: float = 0.008, evolving: bool = True, seed: int = 42) -> None:
        self.feat_dim = feat_dim
        self.lr = lr
        self.evolving = evolving
        rng = np.random.default_rng(seed)

        # Two-layer compact MLP policy: feat_dim -> 24 -> NUM_ACTIONS
        self.W1 = rng.normal(0.0, 0.04, size=(24, feat_dim)).astype(np.float64)
        self.b1 = np.zeros(24, dtype=np.float64)
        self.W2 = np.zeros((NUM_ACTIONS, 24), dtype=np.float64)
        # Domain-neutral safe initial bias strongly favoring L2_SafeAnchor & L1_MultiYear_Recall
        self.b2 = np.array([-0.10, -0.10, 0.10, 0.35, 0.85, 0.10, -0.50], dtype=np.float64)

        # Adam state
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.adam_t = 0

        # Anti-forgetting replay buffer: stores (feat_vec, soft_target_probs)
        self.replay_buf: List[Tuple[np.ndarray, np.ndarray]] = []
        self.max_replay = 400
        self.update_count = 0

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # X: (B, feat_dim)
        h_pre = X @ self.W1.T + self.b1[None, :]
        h = np.tanh(h_pre)
        logits = h @ self.W2.T + self.b2[None, :]
        return logits, h

    def predict_probs(
        self,
        feat: np.ndarray,
        legal_actions: List[str],
        laya_prior_logits: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        logits, _ = self._forward(feat[None, :])
        z = logits[0].copy()
        if laya_prior_logits is not None:
            z = z + 0.5 * laya_prior_logits

        # Apply Ontology-Compiled Action Mask (strict -inf for forbidden/illegal actions)
        mask = np.full(NUM_ACTIONS, -1e9, dtype=np.float64)
        for a in legal_actions:
            if a in ACTION_TO_IDX:
                mask[ACTION_TO_IDX[a]] = 0.0
        masked_z = z + mask
        masked_z -= np.max(masked_z)
        probs = np.exp(masked_z)
        probs /= np.sum(probs)
        return {a: float(probs[ACTION_TO_IDX[a]]) for a in legal_actions}

    def choose_plan(
        self,
        feat: np.ndarray,
        legal_actions: List[str],
        laya_prior_logits: Optional[np.ndarray] = None,
    ) -> Tuple[str, float, Dict[str, float]]:
        """Laya `choice` primitive under ontology action mask."""
        probs = self.predict_probs(feat, legal_actions, laya_prior_logits)
        best_a = max(probs.items(), key=lambda kv: kv[1])[0]
        return best_a, probs[best_a], probs

    def online_counterfactual_update(
        self,
        feat: np.ndarray,
        cf_maes: Dict[str, float],
        mase_denom: float,
        steps: int = 2,
    ) -> None:
        """Outer-Loop Counterfactual RLCD update using exact matured shadow errors."""
        if not self.evolving:
            return
        errs = np.array([cf_maes[a] for a in ALL_ACTIONS], dtype=np.float64)
        scale = max(float(np.min(errs)), 0.1 * mase_denom, 1e-6)
        # Soft counterfactual target distribution with conservative temperature & anchor smoothing
        temp = 3.5
        rel = (errs - np.min(errs)) / scale
        target = np.exp(-temp * np.clip(rel, 0.0, 5.0))
        target /= np.sum(target)
        anchor_prior = np.zeros(NUM_ACTIONS, dtype=np.float64)
        anchor_prior[ACTION_TO_IDX["L2_SafeAnchor"]] = 1.0
        target = 0.85 * target + 0.15 * anchor_prior

        self.replay_buf.append((feat.copy(), target))
        if len(self.replay_buf) > self.max_replay:
            # Stratified retention: drop from middle-old to preserve both earliest seasons & recent
            self.replay_buf.pop(len(self.replay_buf) // 3)

        # Cold-start protection (SIRI utility-verified internalization): wait >= 28 clean matured days before weight updates
        if len(self.replay_buf) < 28:
            return

        # Mini-batch: recent 8 + random 16 from replay buffer (retains Year-1 seasonal experience!)
        rng = np.random.default_rng(self.update_count + 100)
        recent_slice = self.replay_buf[-8:]
        old_pool = self.replay_buf[:-8]
        k_old = min(16, len(old_pool))
        idx_old = rng.choice(len(old_pool), size=k_old, replace=False)
        batch = recent_slice + [old_pool[i] for i in idx_old]

        X_b = np.stack([b[0] for b in batch], axis=0)
        Y_b = np.stack([b[1] for b in batch], axis=0)
        B = X_b.shape[0]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for _ in range(steps):
            self.adam_t += 1
            logits, h = self._forward(X_b)
            z = logits - np.max(logits, axis=1, keepdims=True)
            probs = np.exp(z)
            probs /= np.sum(probs, axis=1, keepdims=True)

            # Proper-scoring KL / cross-entropy gradient with strong L2 regularization
            dz = (probs - Y_b) / B
            gW2 = dz.T @ h + 1e-2 * self.W2
            gb2 = np.sum(dz, axis=0) + 1e-3 * self.b2
            dh = dz @ self.W2
            dh_pre = dh * (1.0 - h * h)
            gW1 = dh_pre.T @ X_b + 1e-2 * self.W1
            gb1 = np.sum(dh_pre, axis=0) + 1e-3 * self.b1

            grads = [gW1, gb1, gW2, gb2]
            for idx, (p, g) in enumerate(zip(self.params, grads)):
                g_clip = np.clip(g, -2.0, 2.0)
                self.m[idx] = beta1 * self.m[idx] + (1 - beta1) * g_clip
                self.v[idx] = beta2 * self.v[idx] + (1 - beta2) * (g_clip ** 2)
                m_hat = self.m[idx] / (1 - beta1 ** self.adam_t)
                v_hat = self.v[idx] / (1 - beta2 ** self.adam_t)
                p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        self.update_count += 1


@dataclass
class LoopRunResult:
    method_name: str
    point: np.ndarray              # (N, 24)
    quantiles: np.ndarray          # (N, 9, 24)
    coverage_80: float             # empirical coverage of [q10, q90] across all 24h
    active_coverage_80: float      # empirical coverage of [q10, q90] across active (non-night-zero) hours
    avg_inner_steps: float         # average inner-loop debug iterations
    y1_avg_steps: float
    y2_avg_steps: float
    info_deficit_alerts: int
    rollbacks: int
    multiyear_recalls: int
    action_counts: Dict[str, int]
    laya_predict_calls: int = 0
    laya_updates: int = 0
    raw_quantiles: Optional[np.ndarray] = None


def _build_policy_features(
    probe: ProbeReport,
    sandbox: CounterfactualShadowSandbox,
    origin_dt64: np.datetime64,
    mase_denom: float,
) -> np.ndarray:
    """Compact multi-scale state vector for System-1 Laya decision policy."""
    days = int((origin_dt64 - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "D"))
    dow = (days + 3) % 7
    doy = float(days % 365)

    # Recent matured relative performance of each action vs L0_Frozen_C2
    recent = sandbox.matured_days[-14:]
    rel_scores = np.zeros(NUM_ACTIONS, dtype=np.float64)
    if len(recent) >= 3:
        ref_m = float(np.mean([sandbox.shadow_maes["L0_Frozen_C2"][d] for d in recent])) + 1e-6
        for i, a in enumerate(ALL_ACTIONS):
            a_m = float(np.mean([sandbox.shadow_maes[a][d] for d in recent]))
            rel_scores[i] = np.clip((ref_m - a_m) / ref_m, -0.5, 0.5) * 4.0

    w_bb = sandbox._dynamic_bb_weights()
    vec = np.array([
        1.0 if probe.spike_detected else 0.0,
        1.0 if probe.neighbor_sync_anomaly else 0.0,
        min(probe.persistent_bias_score, 2.0),
        min(probe.backbone_disagreement, 2.0),
        min(probe.epistemic_ratio, 2.0),
        1.0 if probe.info_deficit_alert else 0.0,
        1.0 if probe.is_special_calendar else 0.0,
        1.0 if probe.has_multiyear_match else 0.0,
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        np.sin(2 * np.pi * doy / 365.0),
        np.cos(2 * np.pi * doy / 365.0),
        float(w_bb[0]),
        float(w_bb[1]),
        float(w_bb[2]),
    ], dtype=np.float64)
    return np.concatenate([vec, rel_scores])


def run_chrono_harness_loop(
    ds_name: str,
    ds_category: str,
    origins: np.ndarray,
    contexts: List[np.ndarray],
    targets: np.ndarray,
    observed_targets: np.ndarray,
    mase_denom: float,
    non_negative: bool,
    maturity_lag_days: int,
    c2_pt: np.ndarray, c2_q: np.ndarray,
    tfm25_pt: np.ndarray, tfm25_q: np.ndarray,
    tfm30_pt: np.ndarray, tfm30_q: np.ndarray,
    c2_cov_pt: Optional[np.ndarray] = None, c2_cov_q: Optional[np.ndarray] = None,
    tfm30_cov_pt: Optional[np.ndarray] = None, tfm30_cov_q: Optional[np.ndarray] = None,
    neighbor_zscore_fn=None,
    neighbor_context_fn=None,
    l1_clean_c2: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    l1_clean_tfm30: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    laya_adapter: Optional[LayaDecisionAdapter] = None,
    method_name: str = "ChronoHarness_Full",
    use_ontology_mask: bool = True,
    use_physics_ontology: bool = True,
    use_topology_ontology: bool = True,
    ontology_config: Optional[DomainOntologyConfig] = None,
    use_multiyear: bool = True,
    use_conformal: bool = True,
    use_laya_backbone: bool = False,
    use_laya_evolution: bool = True,
    use_l1_cleaning: bool = True,
    use_shadow_gate: bool = True,
    k_max: int = 3,
) -> LoopRunResult:
    """Execute the complete Nested Dual-Loop TSFMHarnessLoop over all N rolling origins."""
    N, H = targets.shape
    pt_out = np.zeros((N, H), dtype=np.float32)
    q_out = np.zeros((N, 9, H), dtype=np.float32)
    raw_q_out = np.zeros((N, 9, H), dtype=np.float32)

    ontology = FOOKOntologyKernel(
        ds_name,
        ds_category,
        use_ontology_mask=use_ontology_mask,
        use_physics_ontology=use_physics_ontology,
        use_topology_ontology=use_topology_ontology,
        ontology_config=ontology_config,
    )
    sandbox = CounterfactualShadowSandbox(
        ontology=ontology,
        mase_denom=mase_denom,
        non_negative=non_negative,
        use_multiyear=use_multiyear,
        use_conformal=use_conformal,
    )
    feat_dim = 15 + NUM_ACTIONS
    policy = SelfEvolvingDecisionPolicy(feat_dim=feat_dim, evolving=use_laya_evolution)
    active_laya = laya_adapter if (use_laya_backbone and laya_adapter is not None) else None
    if active_laya is not None:
        active_laya.reset_for_dataset(seed=42)

    # Audit logs
    recent_mature_res: List[np.ndarray] = []
    recent_ref_maes: List[float] = []
    recent_active_maes: List[float] = []
    cached_feats: Dict[int, np.ndarray] = {}
    cached_laya_states: Dict[int, Tuple[Dict, List[str]]] = {}
    cached_used_my: Dict[int, bool] = {}
    cached_had_my: Dict[int, bool] = {}
    cached_released_q: Dict[int, np.ndarray] = {}
    cached_night_masks: Dict[int, np.ndarray] = {}
    night_masks_all = np.zeros((N, H), dtype=bool)
    action_counts = {a: 0 for a in ALL_ACTIONS}
    inner_steps_trace: List[int] = []
    info_alerts = 0
    rollbacks = 0
    consec_harm = 0

    for t in range(N):
        # ==============================================================
        # OUTER LOOP: Delayed Settlement & Counterfactual RSI Evolution
        # ==============================================================
        s_mat = t - maturity_lag_days
        if s_mat >= 0 and np.all(np.isfinite(observed_targets[s_mat])):
            y_obs = observed_targets[s_mat].astype(np.float64)
            s_night = cached_night_masks.get(s_mat)
            s_active = (~s_night) if s_night is not None else None
            cf_maes, best_a, is_clean = sandbox.settle_matured_day(
                matured_day=s_mat,
                origin_dt64=origins[s_mat],
                y_obs_24h=y_obs,
                c2_pt=c2_pt[s_mat],
                tfm25_pt=tfm25_pt[s_mat],
                tfm30_pt=tfm30_pt[s_mat],
                released_q_9x24=cached_released_q[s_mat],
                used_multiyear_recall=cached_used_my.get(s_mat, False),
                had_multiyear_match=cached_had_my.get(s_mat, False),
                active_mask=s_active,
                c2_cov_pt=(c2_cov_pt[s_mat] if c2_cov_pt is not None else None),
                tfm30_cov_pt=(tfm30_cov_pt[s_mat] if tfm30_cov_pt is not None else None),
            )
            act_mae = float(np.mean(np.abs(y_obs - pt_out[s_mat].astype(np.float64))))
            ref_mae = cf_maes["L2_SafeAnchor"]
            recent_ref_maes.append(ref_mae)
            recent_active_maes.append(act_mae)
            recent_mature_res.append(y_obs - pt_out[s_mat].astype(np.float64))

            if act_mae > ref_mae * 1.03:
                consec_harm += 1
            else:
                consec_harm = 0

            # Counterfactual RLCD update of decision policy on clean matured days
            if is_clean:
                if active_laya is not None and s_mat in cached_laya_states:
                    st_s, leg_s = cached_laya_states[s_mat]
                    active_laya.archive_and_maybe_update(
                        st_s, leg_s, cf_maes, mase_denom, evolving=use_laya_evolution
                    )
                elif s_mat in cached_feats:
                    policy.online_counterfactual_update(cached_feats[s_mat], cf_maes, mase_denom)

        # ==============================================================
        # INNER LOOP: Pre-Release Active Diagnosis, Governance & Verify
        # ==============================================================
        night_mask = compute_night_zero_mask(contexts[t], ontology.physics)
        cached_night_masks[t] = night_mask
        night_masks_all[t] = night_mask

        # Causal per-backbone selection between univariate and Cov_DetFuture
        eff_c2_pt, eff_c2_q, eff_t30_pt, eff_t30_q = sandbox.select_causal_backbone_views(
            c2_pt[t], c2_q[t], tfm30_pt[t], tfm30_q[t],
            c2_cov_pt=(c2_cov_pt[t] if c2_cov_pt is not None else None),
            c2_cov_q=(c2_cov_q[t] if c2_cov_q is not None else None),
            tfm30_cov_pt=(tfm30_cov_pt[t] if tfm30_cov_pt is not None else None),
            tfm30_cov_q=(tfm30_cov_q[t] if tfm30_cov_q is not None else None),
        )

        # Preview multi-year match without incrementing recall_hits
        has_my_preview, _, _ = sandbox.ledger.query_multiyear_residual(t, origins[t], count_hit=False)
        nb_z = neighbor_zscore_fn(ds_name, t) if neighbor_zscore_fn is not None else []
        nb_ctxs = neighbor_context_fn(ds_name, t) if neighbor_context_fn is not None else []
        probe = ontology.run_four_layer_probes(
            day_idx=t,
            origin_dt64=origins[t],
            context=contexts[t],
            mase_denom=mase_denom,
            recent_mature_res=recent_mature_res,
            recent_ref_maes=recent_ref_maes,
            recent_active_maes=recent_active_maes,
            backbone_preds_today={"C2": eff_c2_pt, "TFM25": tfm25_pt[t], "TFM30": eff_t30_pt},
            neighbor_recent_zscores=nb_z,
            has_multiyear_match=has_my_preview,
            neighbor_contexts=nb_ctxs,
        )
        if probe.info_deficit_alert:
            info_alerts += 1

        c2_cln = l1_clean_c2.get(t) if (use_l1_cleaning and l1_clean_c2 is not None) else None
        t30_cln = l1_clean_tfm30.get(t) if (use_l1_cleaning and l1_clean_tfm30 is not None) else None
        cands, has_my = sandbox.compute_all_shadow_candidates(
            day_idx=t,
            origin_dt64=origins[t],
            c2_pt=eff_c2_pt, c2_q=eff_c2_q,
            tfm25_pt=tfm25_pt[t], tfm25_q=tfm25_q[t],
            tfm30_pt=eff_t30_pt, tfm30_q=eff_t30_q,
            spike_detected=(probe.spike_detected and use_l1_cleaning),
            night_mask=night_mask,
            c2_clean_pt=(c2_cln[0] if c2_cln is not None else None),
            c2_clean_q=(c2_cln[1] if c2_cln is not None else None),
            tfm30_clean_pt=(t30_cln[0] if t30_cln is not None else None),
            tfm30_clean_q=(t30_cln[1] if t30_cln is not None else None),
        )
        cached_had_my[t] = has_my

        feat = _build_policy_features(probe, sandbox, origins[t], mase_denom)
        cached_feats[t] = feat

        # Build compact Laya state if real Laya adapter is active
        laya_state_today = None
        is_gated_day = (
            probe.is_special_calendar
            or probe.spike_detected
            or (probe.phenomenon in ("Isolated_Telemetry_Spike", "Persistent_Bias_Shift", "Calendar_Seasonal_Mismatch", "Post_Maintenance_Harm"))
            or (t % 7 == 0)
            or (consec_harm >= 2)
        )
        if active_laya is not None:
            recent_14 = sandbox.matured_days[-14:]
            rel14_pct: Dict[str, float] = {}
            if len(recent_14) >= 3:
                ref_m14 = float(np.mean([sandbox.shadow_maes["L2_SafeAnchor"][d] for d in recent_14])) + 1e-6
                for a in probe.legal_actions:
                    a_m14 = float(np.mean([sandbox.shadow_maes[a][d] for d in recent_14]))
                    rel14_pct[a] = (ref_m14 - a_m14) / ref_m14 * 100.0
            else:
                rel14_pct = {a: 0.0 for a in probe.legal_actions}
            laya_state_today = build_laya_state(
                ds_category, probe, sandbox._anchor2_weights(), rel14_pct, consec_harm
            )
            cached_laya_states[t] = (laya_state_today, list(probe.legal_actions))

        # Auto-rollback override if consecutive harm triggered (when shadow gate enabled)
        if use_shadow_gate and consec_harm >= 4:
            chosen_action = "L2_SafeAnchor"
            steps_used = 1
            rollbacks += 1
            consec_harm = 0
        elif active_laya is not None and not is_gated_day and not (probe.spike_detected and use_l1_cleaning):
            # Non-gated stationary day: execute L2_SafeAnchor directly (<0.1 ms/day)
            chosen_action = "L2_SafeAnchor"
            steps_used = 1
        else:
            legal = list(probe.legal_actions)
            chosen_action = None
            steps_used = 0
            cached_laya_probs: Optional[Dict[str, float]] = None
            cached_interv_p: float = 0.5
            for k in range(k_max):
                steps_used = k + 1
                # When FOOK Probe 1 confirms F1 telemetry spike under ontology guard, prioritize L1_Sanitized_Route first
                if (
                    k == 0
                    and use_l1_cleaning
                    and use_ontology_mask
                    and probe.spike_detected
                    and "L1_Sanitized_Route" in legal
                ):
                    cand_a, conf = "L1_Sanitized_Route", 1.0
                elif active_laya is not None and laya_state_today is not None:
                    if cached_laya_probs is None:
                        cand_a, conf, cached_laya_probs, cached_interv_p = active_laya.predict_online(laya_state_today, legal)
                    else:
                        # Reuse calibrated probabilities on pruned legal space (no redundant GPU forward pass)
                        p_pruned, conf = mask_and_renormalize_probs(cached_laya_probs, legal)
                        cand_a = max(p_pruned.items(), key=lambda kv: kv[1])[0]
                    # noul abstention guard: if noul says do not override and L2_SafeAnchor is legal, stay on anchor
                    if cand_a != "L2_SafeAnchor" and "L2_SafeAnchor" in legal and cached_interv_p < 0.45:
                        cand_a = "L2_SafeAnchor"
                else:
                    cand_a, conf, _ = policy.choose_plan(feat, legal)

                # Confidence gating: only deviate from L2_SafeAnchor when confident (>= 0.55)
                if (
                    use_shadow_gate
                    and cand_a != "L2_SafeAnchor"
                    and "L2_SafeAnchor" in legal
                    and conf < 0.55
                    and not (cand_a == "L1_Sanitized_Route" and probe.spike_detected and use_l1_cleaning)
                ):
                    cand_a = "L2_SafeAnchor"

                if not use_shadow_gate:
                    chosen_action = cand_a
                    break

                cand_pt, _ = cands[cand_a]
                rep = sandbox.pre_release_verify(
                    cand_a,
                    cand_pt,
                    contexts[t],
                    origin_dt64=origins[t],
                    night_mask=night_mask,
                    spike_detected=(probe.spike_detected and use_l1_cleaning),
                )
                if rep.passed:
                    chosen_action = cand_a
                    break
                # Ontology-guided pruning & re-planning
                legal = ontology.prune_after_failure(legal, cand_a, rep.failure_reasons)

            if chosen_action is None:
                chosen_action = "L2_SafeAnchor"

        action_counts[chosen_action] += 1
        inner_steps_trace.append(steps_used)
        used_my_today = (chosen_action == "L1_MultiYear_Recall")
        cached_used_my[t] = used_my_today
        if used_my_today:
            sandbox.ledger.record_release_hit()

        sel_pt, sel_q = cands[chosen_action]
        cal_q = sandbox.conformal.calibrate_quantiles(sel_q, non_negative=non_negative, night_mask=night_mask)
        pt_out[t] = sel_pt
        raw_q_out[t] = sel_q
        q_out[t] = cal_q
        cached_released_q[t] = cal_q

    # Compute empirical 80% interval coverage [q10, q90] across all 24h AND active hours
    valid = np.all(np.isfinite(targets), axis=1)
    y_v = targets[valid]
    lo_v = q_out[valid, 0, :]
    hi_v = q_out[valid, 8, :]
    in_pi = (y_v >= lo_v) & (y_v <= hi_v)
    cov_80 = float(np.mean(in_pi))
    active_v = ~night_masks_all[valid]
    active_cov_80 = float(np.mean(in_pi[active_v])) if np.any(active_v) else cov_80

    mid = N // 2
    return LoopRunResult(
        method_name=method_name,
        point=pt_out,
        quantiles=q_out,
        coverage_80=cov_80,
        active_coverage_80=active_cov_80,
        avg_inner_steps=float(np.mean(inner_steps_trace)),
        y1_avg_steps=float(np.mean(inner_steps_trace[:mid])),
        y2_avg_steps=float(np.mean(inner_steps_trace[mid:])),
        info_deficit_alerts=info_alerts,
        rollbacks=rollbacks,
        multiyear_recalls=sandbox.ledger.recall_hits,
        action_counts=action_counts,
        laya_predict_calls=(active_laya.predict_calls if active_laya is not None else 0),
        laya_updates=(active_laya.update_count if active_laya is not None else 0),
        raw_quantiles=raw_q_out,
    )
