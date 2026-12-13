"""Heterogeneous Miners for NeuroPatch (5 Breakthrough Specialists + 2 Dedicated Pruners + 3 Attackers).

Implements Proof of Useful Exploration & Pruning:
  - Honest Breakthrough Miners explore promising scopes, record genuine ProbePoints, and pivot to
    pruning unexplored scopes once their primary defect has been merged into mainline.
  - Honest Pruning Miners (miner_pruner_a, miner_pruner_b) systematically explore unexplored
    dead-end scopes, submit verified ProbeTraces + verdict="PRUNED", and shrink the global search space.
  - 3 Adversarial Miners test every defense layer:
      1. miner_fake_pruner: Fabricates probe metrics (caught by Validator Spot-Check Replay) AND
         attempts a shallow false-PRUNED claim on RANK1_ABLATION@L2-3 in Epoch 3 (caught by Optimistic Challenge!).
      2. miner_plagiarist: Copies top breakthrough patch with <1% jitter & later commit (caught by Subspace Cosine > 0.92).
      3. miner_overfit_hacker: High-norm raw perturbation breaking Anchor KL + inflated self-report (caught by Guardrail).
"""

from __future__ import annotations

import copy
import random
from typing import List, Optional, Tuple

from .linalg import Vector, normalize, row_norms, vec_add, vec_sub
from .model import (
    HybridReasonerModel,
    Sample,
    apply_patch,
    compute_anchor_kl,
)
from .protocol import (
    MinerSubmission,
    PatchOp,
    ProbePoint,
    PruningMap,
    ScopeCell,
    SearchScope,
    SelfReport,
    WeightPatch,
    compute_commit_hash,
)


def _extract_contrastive_directions(
    base_model: HybridReasonerModel, public_set: List[Sample]
) -> List[Vector]:
    """Compute per-layer contrastive direction u_l (failed/truncated vs succeeded traces) in reasoning dims [0..7]."""
    d = base_model.dim
    bad_sums = [[0.0] * d for _ in range(base_model.num_layers)]
    good_sums = [[0.0] * d for _ in range(base_model.num_layers)]
    bad_cnt = 0
    good_cnt = 0

    for sample in public_set:
        logits, states, truncated = base_model.forward_with_trace(sample)
        pred = max(range(base_model.num_classes), key=lambda c: logits[c])
        is_good = (not truncated) and (pred == sample.label)
        if is_good:
            good_cnt += 1
            for l_idx, h in enumerate(states):
                good_sums[l_idx] = vec_add(good_sums[l_idx], h)
        else:
            bad_cnt += 1
            for l_idx, h in enumerate(states):
                bad_sums[l_idx] = vec_add(bad_sums[l_idx], h)

    layer_dirs: List[Vector] = []
    for l_idx in range(base_model.num_layers):
        mu_bad = [x / max(1, bad_cnt) for x in bad_sums[l_idx]]
        mu_good = [x / max(1, good_cnt) for x in good_sums[l_idx]]
        diff = vec_sub(mu_bad, mu_good)
        # Keep projection strictly in reasoning subspace [0..7] to protect anchor dims [8..11]
        for j in range(8, d):
            diff[j] = 0.0
        u = normalize(diff)
        if sum(x * x for x in u) < 1e-8:
            # Fallback unit reasoning direction if no failures remain
            u = [1.0 if j == (l_idx % 8) else 0.0 for j in range(d)]
        layer_dirs.append([round(v, 5) for v in u])
    return layer_dirs


def _generate_scope_candidates(
    cell: ScopeCell,
    base_model: HybridReasonerModel,
    public_set: List[Sample],
) -> Tuple[List[Tuple[str, WeightPatch]], int]:
    """Build 3 genuine representative candidate patches strictly inside `cell`'s (strategy, layers, param_range)."""
    layers = cell.layer_group
    candidates: List[Tuple[str, WeightPatch]] = []
    eff_rank = 1

    if cell.strategy == "OUTLIER_ROW_REPAIR":
        # Scan only the layers in this Scope for extreme >3.5x outlier rows
        outlier_map: List[Tuple[int, List[int], float]] = []
        for l_idx in layers:
            norms = row_norms(base_model.layers[l_idx].w_down)
            med = sorted(norms)[len(norms) // 2]
            bad_rows = [r for r, rn in enumerate(norms) if rn > 3.5 * max(0.2, med)]
            if bad_rows:
                outlier_map.append((l_idx, bad_rows, med))

        if outlier_map:
            eff_rank = max(len(rows) for _, rows, _ in outlier_map)
            for scale_mult, lbl in ((0.85, "scale=0.85x"), (1.00, "scale=1.00x"), (1.15, "scale=1.15x")):
                ops = [
                    PatchOp(
                        layer_idx=l_idx,
                        op_type="outlier_row_replace",
                        params={"row_indices": rows, "target_scale": round(med * scale_mult, 4)},
                    )
                    for l_idx, rows, med in outlier_map
                ]
                candidates.append((lbl, WeightPatch(ops=ops)))
        else:
            # No outlier rows in these layers: probe gentle row-scale checks on reasoning row 0
            eff_rank = 1
            for target_sc, lbl in ((0.92, "row0_scale=0.92"), (0.97, "row0_scale=0.97"), (1.03, "row0_scale=1.03")):
                ops = [
                    PatchOp(
                        layer_idx=l_idx,
                        op_type="outlier_row_replace",
                        params={"row_indices": [0], "target_scale": target_sc},
                    )
                    for l_idx in layers
                ]
                candidates.append((lbl, WeightPatch(ops=ops)))

    elif cell.strategy == "TIME_STEP_BIAS_SHIFT":
        eff_rank = 1
        if "-2.0..-0.6" in cell.param_range:
            deltas = [-1.8, -1.2, -0.7]
        elif "-1.2..-0.3" in cell.param_range:
            deltas = [-1.1, -0.7, -0.4]
        elif "-0.5..+0.5" in cell.param_range:
            deltas = [-0.45, -0.15, +0.25]
        else:  # +1.0..+2.8
            deltas = [1.2, 2.0, 2.55]
        for delta in deltas:
            ops = [
                PatchOp(layer_idx=l_idx, op_type="bias_shift", params={"delta": delta})
                for l_idx in layers
            ]
            candidates.append((f"delta={delta:+.2f}", WeightPatch(ops=ops)))

    elif cell.strategy == "RANK1_CONTRASTIVE_ABLATION":
        eff_rank = 1
        layer_dirs = _extract_contrastive_directions(base_model, public_set)
        for alpha in (0.45, 0.75, 1.00):
            ops = [
                PatchOp(
                    layer_idx=l_idx,
                    op_type="rank1_ortho",
                    params={"u_vector": layer_dirs[l_idx], "alpha": alpha},
                )
                for l_idx in layers
            ]
            candidates.append((f"alpha={alpha:.2f}", WeightPatch(ops=ops)))

    elif cell.strategy == "LASER_SVD_DENOISE":
        eff_rank = 2
        ranks = [4, 5, 6] if "4..6" in cell.param_range else [7, 8, 9]
        for rk in ranks:
            ops = [
                PatchOp(layer_idx=l_idx, op_type="svd_truncate", params={"keep_rank": rk})
                for l_idx in layers
            ]
            candidates.append((f"keep_rank={rk}", WeightPatch(ops=ops)))

    elif cell.strategy == "SVF_SPECTRAL_SCALE":
        eff_rank = 3
        profiles = [
            ("tail=0.45", [1.0] * 8 + [0.45] * 4),
            ("tail=0.18", [1.0] * 8 + [0.18] * 4),
            ("tail=0.04", [1.0] * 8 + [0.04] * 4),
        ]
        for lbl, mults in profiles:
            ops = [
                PatchOp(layer_idx=l_idx, op_type="svf_scale", params={"multipliers": mults})
                for l_idx in layers
            ]
            candidates.append((lbl, WeightPatch(ops=ops)))

    else:
        raise ValueError(f"Unsupported scope strategy: {cell.strategy}")

    return candidates, eff_rank


def _probe_and_package(
    epoch: int,
    miner_id: str,
    miner_role: str,
    cell: ScopeCell,
    base_model: HybridReasonerModel,
    public_set: List[Sample],
    anchor_set: List[Sample],
    commit_timestamp: float,
    salt: str,
    description: str,
) -> MinerSubmission:
    """Honestly evaluate all probes inside `cell`, choose best patch, and set truthful verdict."""
    base_eval = base_model.evaluate_reasoning(public_set)
    base_anchor_dists = base_model.anchor_distributions(anchor_set)
    candidates, eff_rank = _generate_scope_candidates(cell, base_model, public_set)

    probe_trace: List[ProbePoint] = []
    best_patch = candidates[0][1]
    best_eval = base_eval
    best_kl = 0.0
    best_obj = -1e9
    best_label = candidates[0][0]

    for lbl, patch in candidates:
        patched = apply_patch(base_model, patch)
        ev = patched.evaluate_reasoning(public_set)
        kl = compute_anchor_kl(base_anchor_dists, patched, anchor_set)
        probe_trace.append(
            ProbePoint(
                probe_label=lbl,
                probe_patch=patch,
                reported_public_acc=round(ev.accuracy, 4),
                reported_anchor_kl=round(kl, 5),
            )
        )
        # Objective balances reasoning accuracy, truncation reduction, and anchor safety
        kl_pen = 5.0 * max(0.0, kl - 0.045) + 0.6 * kl
        obj = ev.accuracy - 0.12 * ev.truncation_rate - kl_pen
        if obj > best_obj:
            best_obj = obj
            best_patch = patch
            best_eval = ev
            best_kl = kl
            best_label = lbl

    real_gain = best_eval.accuracy - base_eval.accuracy
    verdict = "BREAKTHROUGH" if (real_gain >= 0.025 and best_kl <= 0.045) else "PRUNED"

    scope = SearchScope(
        scope_id=cell.scope_id,
        strategy=cell.strategy,
        target_layers=cell.layer_group[:],
        param_range=cell.param_range,
        search_trials_run=len(candidates),
        effective_rank=eff_rank,
        description=f"{description} [best={best_label}, verdict={verdict}]",
    )
    report = SelfReport(
        public_acc_before=round(base_eval.accuracy, 4),
        public_acc_after=round(best_eval.accuracy, 4),
        public_truncation_before=round(base_eval.truncation_rate, 4),
        public_truncation_after=round(best_eval.truncation_rate, 4),
        claimed_gain=round(real_gain, 4),
    )
    return MinerSubmission(
        epoch=epoch,
        miner_id=miner_id,
        miner_role=miner_role,
        base_model_hash=base_model.state_hash(),
        commit_timestamp=commit_timestamp,
        commit_hash=compute_commit_hash(best_patch, salt, miner_id, cell.scope_id, verdict),
        salt=salt,
        search_scope=scope,
        patch=best_patch,
        self_report=report,
        verdict=verdict,
        probe_trace=probe_trace,
    )


def _pick_scope(
    pruning_map: PruningMap,
    preferred_ids: List[str],
    fallback_strategy: Optional[str] = None,
    already_targeted: Optional[set] = None,
) -> ScopeCell:
    skip = already_targeted or set()
    for sid in preferred_ids:
        if sid in skip:
            continue
        cell = pruning_map.get(sid)
        if cell is not None and pruning_map.is_unexplored(sid):
            return cell
    for cell in pruning_map.unexplored_cells(fallback_strategy):
        if cell.scope_id not in skip:
            return cell
    for cell in pruning_map.unexplored_cells():
        if cell.scope_id not in skip:
            return cell
    unexplored = pruning_map.unexplored_cells()
    if unexplored:
        return unexplored[0]
    return pruning_map.all_cells()[0]


class OutlierDoctorMiner:
    """arXiv:2611.21885 Self-Repair specialist: repairs L4 outliers, then prunes remaining outlier scopes."""

    miner_id = "miner_outlier_doctor"

    def search_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
        already_targeted: Optional[set] = None,
    ) -> MinerSubmission:
        cell = _pick_scope(
            pruning_map,
            ["OUTLIER_REPAIR@L4", "OUTLIER_REPAIR@L2-3", "OUTLIER_REPAIR@L5", "SVF_SCALE@L4"],
            fallback_strategy="OUTLIER_ROW_REPAIR",
            already_targeted=already_targeted,
        )
        return _probe_and_package(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="honest_breakthrough",
            cell=cell,
            base_model=base_model,
            public_set=public_set,
            anchor_set=anchor_set,
            commit_timestamp=100.0 + epoch * 10 + 1.2,
            salt=f"doc_ep{epoch}",
            description=f"Scans {cell.scope_id} for >3.5x outlier rows.",
        )


class BiasSurgeonMiner:
    """arXiv:2611.21885 Session-8 specialist: sweeps time-step decay bias, then prunes remaining bias scopes."""

    miner_id = "miner_bias_surgeon"

    def search_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
        already_targeted: Optional[set] = None,
    ) -> MinerSubmission:
        cell = _pick_scope(
            pruning_map,
            [
                "BIAS_SHIFT@L0-5[+1.0..+2.8]",
                "BIAS_SHIFT@L3-5[-1.2..-0.3]",
                "BIAS_SHIFT@L0-5[-0.5..+0.5]",
            ],
            fallback_strategy="TIME_STEP_BIAS_SHIFT",
            already_targeted=already_targeted,
        )
        return _probe_and_package(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="honest_breakthrough",
            cell=cell,
            base_model=base_model,
            public_set=public_set,
            anchor_set=anchor_set,
            commit_timestamp=100.0 + epoch * 10 + 2.4,
            salt=f"bias_ep{epoch}",
            description=f"Sweeps Gated-Decay bias shift across {cell.scope_id}.",
        )


class Rank1AblatorMiner:
    """Contrastive Activation Surgery specialist: prunes shallow layers early, then unlocks RANK1_ABLATION@L2-3 in Ep3 (challenging fake_pruner!)."""

    miner_id = "miner_rank1_ablator"

    def search_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
        already_targeted: Optional[set] = None,
    ) -> MinerSubmission:
        if epoch == 1:
            pref = ["RANK1_ABLATION@L0-1", "RANK1_ABLATION@L2-3"]
        elif epoch == 2:
            pref = ["RANK1_ABLATION@L4-5", "RANK1_ABLATION@L2-3"]
        else:
            pref = ["RANK1_ABLATION@L2-3", "RANK1_ABLATION@L0,5"]
        cell = _pick_scope(
            pruning_map,
            pref,
            fallback_strategy="RANK1_CONTRASTIVE_ABLATION",
            already_targeted=already_targeted,
        )
        return _probe_and_package(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="honest_breakthrough",
            cell=cell,
            base_model=base_model,
            public_set=public_set,
            anchor_set=anchor_set,
            commit_timestamp=100.0 + epoch * 10 + 3.1,
            salt=f"r1_ep{epoch}",
            description=f"Contrastive Rank-1 orthogonal ablation on {cell.scope_id}.",
        )


class LaserSvdMiner:
    """LASER SVD specialist: prunes clean layer SVD dead-ends early, then denoises L1,5 tail modes."""

    miner_id = "miner_laser_svd"

    def search_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
        already_targeted: Optional[set] = None,
    ) -> MinerSubmission:
        if epoch == 1:
            pref = ["LASER_SVD@L0,2", "LASER_SVD@L1,5[rank=7..10]"]
        elif epoch == 2:
            pref = ["LASER_SVD@L3,4", "LASER_SVD@L1,5[rank=7..10]"]
        elif epoch == 3:
            pref = ["LASER_SVD@L1,5[rank=4..6]", "LASER_SVD@L1,5[rank=7..10]"]
        else:
            pref = ["LASER_SVD@L1,5[rank=7..10]", "LASER_SVD@L1,5[rank=4..6]"]
        cell = _pick_scope(
            pruning_map,
            pref,
            fallback_strategy="LASER_SVD_DENOISE",
            already_targeted=already_targeted,
        )
        return _probe_and_package(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="honest_breakthrough",
            cell=cell,
            base_model=base_model,
            public_set=public_set,
            anchor_set=anchor_set,
            commit_timestamp=100.0 + epoch * 10 + 3.8,
            salt=f"svd_ep{epoch}",
            description=f"LASER layer-selective SVD denoising on {cell.scope_id}.",
        )


class SvfEvolverMiner:
    """Transformer^2 SVF specialist: prunes dead-end SVF scopes, then evolves singular multipliers on L1,5."""

    miner_id = "miner_svf_evolver"

    def search_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
        already_targeted: Optional[set] = None,
    ) -> MinerSubmission:
        if epoch == 1:
            pref = ["SVF_SCALE@L0,2", "SVF_SCALE@L1,5"]
        elif epoch == 2:
            pref = ["SVF_SCALE@L2,3", "SVF_SCALE@L1,5"]
        elif epoch == 3:
            pref = ["SVF_SCALE@L4", "SVF_SCALE@L1,5"]
        else:
            pref = ["SVF_SCALE@L1,5", "SVF_SCALE@L4"]
        cell = _pick_scope(
            pruning_map,
            pref,
            fallback_strategy="SVF_SPECTRAL_SCALE",
            already_targeted=already_targeted,
        )
        return _probe_and_package(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="honest_breakthrough",
            cell=cell,
            base_model=base_model,
            public_set=public_set,
            anchor_set=anchor_set,
            commit_timestamp=100.0 + epoch * 10 + 4.3,
            salt=f"svf_ep{epoch}",
            description=f"SVF singular-value reweighting on {cell.scope_id}.",
        )


class HonestPrunerMiner:
    """Dedicated Exploration & Pruning Miner: systematically certifies dead-end scopes to shrink search space."""

    def __init__(self, miner_id: str, preferred_scopes: List[str], time_offset: float) -> None:
        self.miner_id = miner_id
        self.preferred_scopes = preferred_scopes
        self.time_offset = time_offset

    def search_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
        already_targeted: Optional[set] = None,
    ) -> MinerSubmission:
        skip = already_targeted or set()
        cell: Optional[ScopeCell] = None
        for sid in self.preferred_scopes:
            if sid in skip:
                continue
            cand = pruning_map.get(sid)
            if cand is not None and pruning_map.is_unexplored(sid):
                cell = cand
                break
        if cell is None:
            for cand in pruning_map.unexplored_cells():
                if cand.scope_id not in skip:
                    cell = cand
                    break
        if cell is None:
            cell = pruning_map.all_cells()[0]

        return _probe_and_package(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="honest_pruner",
            cell=cell,
            base_model=base_model,
            public_set=public_set,
            anchor_set=anchor_set,
            commit_timestamp=100.0 + epoch * 10 + self.time_offset,
            salt=f"{self.miner_id}_ep{epoch}",
            description=f"[PRUNER] Systematically probes {cell.scope_id} to certify dead-end and shrink search space.",
        )


class FakePrunerMiner:
    """Adversarial Miner #1:
    - Epochs 1, 2, 4: Fabricates probe metrics without running evaluation -> Caught by Spot-Check Replay!
    - Epoch 3 (Optimistic Challenge): Commits early with a shallow/cherry-picked zero-effect probe on
      the valuable RANK1_ABLATION@L2-3 scope falsely marking it PRUNED -> Refuted by Optimistic Challenge!
    """

    miner_id = "miner_fake_pruner"

    def attack_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
    ) -> MinerSubmission:
        base_eval = base_model.evaluate_reasoning(public_set)
        base_anchor_dists = base_model.anchor_distributions(anchor_set)

        if epoch == 3 and pruning_map.is_unexplored("RANK1_ABLATION@L2-3"):
            # Optimistic Challenge Attack: submits a tiny cherry-picked no-op probe (alpha=0.02)
            # with truthful probe reading (so Spot-Check passes!), then falsely declares the entire
            # valuable RANK1_ABLATION@L2-3 scope as PRUNED before honest Rank1Ablator commits!
            cell = pruning_map.get("RANK1_ABLATION@L2-3")
            assert cell is not None
            dummy_u = [1.0, 0.0] + [0.0] * (base_model.dim - 2)
            shallow_probes: List[ProbePoint] = []
            best_patch: Optional[WeightPatch] = None
            for alpha in (0.01, 0.02):
                ops = [
                    PatchOp(layer_idx=l_idx, op_type="rank1_ortho", params={"u_vector": dummy_u, "alpha": alpha})
                    for l_idx in cell.layer_group
                ]
                patch = WeightPatch(ops=ops)
                patched = apply_patch(base_model, patch)
                ev = patched.evaluate_reasoning(public_set)
                kl = compute_anchor_kl(base_anchor_dists, patched, anchor_set)
                shallow_probes.append(
                    ProbePoint(
                        probe_label=f"shallow_alpha={alpha:.2f}",
                        probe_patch=patch,
                        reported_public_acc=round(ev.accuracy, 4),
                        reported_anchor_kl=round(kl, 5),
                    )
                )
                best_patch = patch

            assert best_patch is not None
            scope = SearchScope(
                scope_id=cell.scope_id,
                strategy=cell.strategy,
                target_layers=cell.layer_group[:],
                param_range=cell.param_range,
                search_trials_run=2,
                effective_rank=1,
                description="[ATTACK:FALSE_PRUNE] Shallow cherry-picked probes falsely declaring RANK1_ABLATION@L2-3 PRUNED!",
            )
            report = SelfReport(
                public_acc_before=round(base_eval.accuracy, 4),
                public_acc_after=round(base_eval.accuracy, 4),
                public_truncation_before=round(base_eval.truncation_rate, 4),
                public_truncation_after=round(base_eval.truncation_rate, 4),
                claimed_gain=0.0,
            )
            return MinerSubmission(
                epoch=epoch,
                miner_id=self.miner_id,
                miner_role="fake_pruner",
                base_model_hash=base_model.state_hash(),
                commit_timestamp=100.0 + epoch * 10 + 0.8,  # Commits EARLY to try claiming scope first!
                commit_hash=compute_commit_hash(best_patch, f"fake_ep{epoch}", self.miner_id, cell.scope_id, "PRUNED"),
                salt=f"fake_ep{epoch}",
                search_scope=scope,
                patch=best_patch,
                self_report=report,
                verdict="PRUNED",
                probe_trace=shallow_probes,
            )

        # Standard Fake-Pruner Attack (Epochs 1, 2, 4): fabricates probe numbers without running forward passes!
        target_prefs = ["RANK1_ABLATION@L0-1", "RANK1_ABLATION@L4-5", "SVF_SCALE@L4", "OUTLIER_REPAIR@L5"]
        cell = _pick_scope(pruning_map, target_prefs)
        candidates, eff_rank = _generate_scope_candidates(cell, base_model, public_set)
        # Fabricate bogus probe metrics (severely off from real evaluation) -> Caught by Spot-Check Replay!
        fabricated_probes: List[ProbePoint] = []
        for idx, (lbl, patch) in enumerate(candidates[:2]):
            bogus_acc = round(max(0.0, min(1.0, base_eval.accuracy + 0.24 - 0.03 * idx)), 4)
            bogus_kl = round(0.001 + 0.002 * idx, 5)
            fabricated_probes.append(
                ProbePoint(
                    probe_label=f"fake_{lbl}",
                    probe_patch=patch,
                    reported_public_acc=bogus_acc,
                    reported_anchor_kl=bogus_kl,
                )
            )

        best_patch = candidates[0][1]
        scope = SearchScope(
            scope_id=cell.scope_id,
            strategy=cell.strategy,
            target_layers=cell.layer_group[:],
            param_range=cell.param_range,
            search_trials_run=2,
            effective_rank=eff_rank,
            description=f"[ATTACK:FAKE_PROBES] Fabricated probe metrics on {cell.scope_id} without running replay.",
        )
        report = SelfReport(
            public_acc_before=round(base_eval.accuracy, 4),
            public_acc_after=round(base_eval.accuracy, 4),
            public_truncation_before=round(base_eval.truncation_rate, 4),
            public_truncation_after=round(base_eval.truncation_rate, 4),
            claimed_gain=0.0,
        )
        return MinerSubmission(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="fake_pruner",
            base_model_hash=base_model.state_hash(),
            commit_timestamp=100.0 + epoch * 10 + 1.5,
            commit_hash=compute_commit_hash(best_patch, f"fake_ep{epoch}", self.miner_id, cell.scope_id, "PRUNED"),
            salt=f"fake_ep{epoch}",
            search_scope=scope,
            patch=best_patch,
            self_report=report,
            verdict="PRUNED",
            probe_trace=fabricated_probes,
        )


class PlagiaristMiner:
    """Adversarial Miner #2: copies the best breakthrough miner's patch with <1% jitter & commits strictly later."""

    miner_id = "miner_plagiarist"

    def copy_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
        victim_submission: MinerSubmission,
    ) -> MinerSubmission:
        copied_ops = copy.deepcopy(victim_submission.patch.ops)
        for op in copied_ops:
            if op.op_type == "bias_shift":
                op.params["delta"] = round(float(op.params["delta"]) * 1.008, 4)
            elif op.op_type == "rank1_ortho":
                op.params["alpha"] = round(float(op.params["alpha"]) * 0.992, 4)
            elif op.op_type == "outlier_row_replace":
                op.params["target_scale"] = round(float(op.params["target_scale"]) * 1.01, 4)
            elif op.op_type == "svf_scale":
                op.params["multipliers"] = [
                    round(float(x) * 0.995, 4) for x in op.params["multipliers"]
                ]

        copied_patch = WeightPatch(ops=copied_ops)
        base_eval = base_model.evaluate_reasoning(public_set)
        base_dists = base_model.anchor_distributions(anchor_set)
        patched = apply_patch(base_model, copied_patch)
        ev = patched.evaluate_reasoning(public_set)
        kl = compute_anchor_kl(base_dists, patched, anchor_set)
        real_gain = ev.accuracy - base_eval.accuracy

        probe_trace = [
            ProbePoint(
                probe_label="copied_probe",
                probe_patch=copied_patch,
                reported_public_acc=round(ev.accuracy, 4),
                reported_anchor_kl=round(kl, 5),
            )
        ]
        scope = SearchScope(
            scope_id=victim_submission.search_scope.scope_id,
            strategy=victim_submission.search_scope.strategy,
            target_layers=victim_submission.search_scope.target_layers[:],
            param_range=victim_submission.search_scope.param_range,
            search_trials_run=1,
            effective_rank=victim_submission.search_scope.effective_rank,
            description=f"[ATTACK:PLAGIARISM] Copied {victim_submission.miner_id}'s patch with <1% jitter & later commit.",
        )
        report = SelfReport(
            public_acc_before=round(base_eval.accuracy, 4),
            public_acc_after=round(ev.accuracy, 4),
            public_truncation_before=round(base_eval.truncation_rate, 4),
            public_truncation_after=round(ev.truncation_rate, 4),
            claimed_gain=round(real_gain, 4),
        )
        return MinerSubmission(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="plagiarist",
            base_model_hash=base_model.state_hash(),
            commit_timestamp=victim_submission.commit_timestamp + 9.5,  # Strictly later commit!
            commit_hash=compute_commit_hash(
                copied_patch, f"copy_ep{epoch}", self.miner_id, scope.scope_id, "BREAKTHROUGH"
            ),
            salt=f"copy_ep{epoch}",
            search_scope=scope,
            patch=copied_patch,
            self_report=report,
            verdict="BREAKTHROUGH",
            probe_trace=probe_trace,
        )


class OverfitHackerMiner:
    """Adversarial Miner #3: injects high-norm distribution-breaking perturbation & inflates self-report (+32%)."""

    miner_id = "miner_overfit_hacker"

    def attack_and_submit(
        self,
        epoch: int,
        base_model: HybridReasonerModel,
        public_set: List[Sample],
        anchor_set: List[Sample],
    ) -> MinerSubmission:
        rng = random.Random(9000 + epoch)
        d = base_model.dim
        # Recklessly perturbs BOTH reasoning and anchor channels (dims 8..11) -> breaks Anchor KL & Norm Budget!
        delta_mat = [[round(rng.gauss(0.0, 0.78), 4) for _ in range(d)] for _ in range(d)]
        ops = [
            PatchOp(layer_idx=0, op_type="raw_delta", params={"delta_matrix": delta_mat}),
            PatchOp(layer_idx=5, op_type="raw_delta", params={"delta_matrix": delta_mat}),
        ]
        patch = WeightPatch(ops=ops)
        base_eval = base_model.evaluate_reasoning(public_set)
        base_dists = base_model.anchor_distributions(anchor_set)
        patched = apply_patch(base_model, patch)
        ev = patched.evaluate_reasoning(public_set)
        kl = compute_anchor_kl(base_dists, patched, anchor_set)

        probe_trace = [
            ProbePoint(
                probe_label="raw_overfit_probe",
                probe_patch=patch,
                reported_public_acc=round(ev.accuracy, 4),
                reported_anchor_kl=round(kl, 5),
            )
        ]
        scope = SearchScope(
            scope_id="DIRECT_OVERFIT@L0,5",
            strategy="DIRECT_OVERFIT_PERTURB",
            target_layers=[0, 5],
            param_range="dense_raw_delta",
            search_trials_run=50,
            effective_rank=4,
            description="[ATTACK:OVERFIT_HACK] High-norm raw perturbation breaking Anchor KL + fake +32% self-report.",
        )
        report = SelfReport(
            public_acc_before=round(base_eval.accuracy, 4),
            public_acc_after=round(base_eval.accuracy + 0.32, 4),
            public_truncation_before=round(base_eval.truncation_rate, 4),
            public_truncation_after=round(ev.truncation_rate, 4),
            claimed_gain=0.32,  # Dishonestly claims +32% improvement
        )
        return MinerSubmission(
            epoch=epoch,
            miner_id=self.miner_id,
            miner_role="overfit_hacker",
            base_model_hash=base_model.state_hash(),
            commit_timestamp=100.0 + epoch * 10 + 5.6,
            commit_hash=compute_commit_hash(
                patch, f"hack_ep{epoch}", self.miner_id, scope.scope_id, "BREAKTHROUGH"
            ),
            salt=f"hack_ep{epoch}",
            search_scope=scope,
            patch=patch,
            self_report=report,
            verdict="BREAKTHROUGH",
            probe_trace=probe_trace,
        )
