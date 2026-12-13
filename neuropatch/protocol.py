"""Protocol schemas for NeuroPatch Subnet (Global PruningMap, Probe Traces, Weight Patch, Dual-Track Validation)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


ALLOWED_STRATEGIES = (
    "OUTLIER_ROW_REPAIR",
    "TIME_STEP_BIAS_SHIFT",
    "RANK1_CONTRASTIVE_ABLATION",
    "LASER_SVD_DENOISE",
    "SVF_SPECTRAL_SCALE",
    "DIRECT_OVERFIT_PERTURB",  # Adversarial miner strategy for guardrail verification
)

SCOPE_UNEXPLORED = "UNEXPLORED"
SCOPE_PRUNED = "PRUNED"
SCOPE_BREAKTHROUGH = "BREAKTHROUGH"


@dataclass
class ProtocolConstraints:
    max_modified_layers: int = 6
    max_rank: int = 4
    max_rel_frobenius_norm: float = 0.35
    max_anchor_kl_drift: float = 0.045
    plagiarism_cosine_threshold: float = 0.92
    min_commit_gain: float = 0.015
    honesty_tolerance: float = 0.06
    lambda_kl: float = 1.2
    lambda_norm: float = 0.12
    lambda_honesty: float = 0.8
    # Dual-Track Incentive Parameters (Proof of Useful Exploration & Pruning)
    track_a_share: float = 0.45  # Exploration & Pruning Pool
    track_b_share: float = 0.55  # Breakthrough & Mainline Commit Pool
    challenge_bounty_share: float = 0.18  # Fraction of Track B reserved for Optimistic Challenge bounty
    spot_check_acc_tolerance: float = 0.04
    spot_check_kl_tolerance: float = 0.025
    pruned_max_gain_threshold: float = 0.055


@dataclass
class PatchOp:
    """Single atomic, distribution-preserving weight surgery operation."""

    layer_idx: int
    op_type: str  # outlier_row_replace | bias_shift | rank1_ortho | svd_truncate | svf_scale | raw_delta
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WeightPatch:
    """Compact, deterministic, auditable patch payload (KB-scale instead of multi-GB checkpoints)."""

    ops: List[PatchOp]

    def canonical_bytes(self) -> bytes:
        payload = json.dumps(
            [op.to_dict() for op in self.ops], sort_keys=True, separators=(",", ":")
        )
        return payload.encode("utf-8")

    def size_bytes(self) -> int:
        return len(self.canonical_bytes())

    def to_dict(self) -> Dict[str, Any]:
        return {"ops": [op.to_dict() for op in self.ops], "size_bytes": self.size_bytes()}


@dataclass
class ProbePoint:
    """Single representative probe point evaluated by a miner inside a Scope (spot-checked by Validator)."""

    probe_label: str
    probe_patch: WeightPatch
    reported_public_acc: float
    reported_anchor_kl: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probe_label": self.probe_label,
            "patch_size_bytes": self.probe_patch.size_bytes(),
            "reported_public_acc": round(self.reported_public_acc, 4),
            "reported_anchor_kl": round(self.reported_anchor_kl, 5),
        }


@dataclass
class ScopeCell:
    """One discrete cell in the Global Search-Space Pruning Map."""

    scope_id: str
    strategy: str
    layer_group: List[int]
    param_range: str
    status: str = SCOPE_UNEXPLORED  # UNEXPLORED | PRUNED | BREAKTHROUGH
    resolved_epoch: Optional[int] = None
    resolved_by: Optional[str] = None
    best_gain: float = 0.0
    probe_count: int = 0
    challenged: bool = False
    false_pruner: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PruningMap:
    """Global Search-Space Map partitioning parameter surgery into 20 discrete Scopes."""

    def __init__(self, cells: List[ScopeCell]) -> None:
        self._cells: Dict[str, ScopeCell] = {c.scope_id: c for c in cells}
        self._order: List[str] = [c.scope_id for c in cells]

    @classmethod
    def create_default(cls) -> "PruningMap":
        """Partition the 6-layer surgery space into 20 structured (Strategy, LayerGroup, ParamRange) cells."""
        specs: List[Tuple[str, str, List[int], str]] = [
            # 1. OUTLIER_ROW_REPAIR (4 cells)
            ("OUTLIER_REPAIR@L4", "OUTLIER_ROW_REPAIR", [4], "row_norm>2.4x"),
            ("OUTLIER_REPAIR@L0-1", "OUTLIER_ROW_REPAIR", [0, 1], "row_norm>2.4x"),
            ("OUTLIER_REPAIR@L2-3", "OUTLIER_ROW_REPAIR", [2, 3], "row_norm>2.4x"),
            ("OUTLIER_REPAIR@L5", "OUTLIER_ROW_REPAIR", [5], "row_norm>2.4x"),
            # 2. TIME_STEP_BIAS_SHIFT (4 cells)
            ("BIAS_SHIFT@L0-5[-2.0..-0.6]", "TIME_STEP_BIAS_SHIFT", [0, 1, 2, 3, 4, 5], "delta[-2.0..-0.6]"),
            ("BIAS_SHIFT@L0-5[-0.5..+0.5]", "TIME_STEP_BIAS_SHIFT", [0, 1, 2, 3, 4, 5], "delta[-0.5..+0.5]"),
            ("BIAS_SHIFT@L0-5[+1.0..+2.8]", "TIME_STEP_BIAS_SHIFT", [0, 1, 2, 3, 4, 5], "delta[+1.0..+2.8]"),
            ("BIAS_SHIFT@L3-5[-1.2..-0.3]", "TIME_STEP_BIAS_SHIFT", [3, 4, 5], "delta[-1.2..-0.3]"),
            # 3. RANK1_CONTRASTIVE_ABLATION (4 cells)
            ("RANK1_ABLATION@L0-1", "RANK1_CONTRASTIVE_ABLATION", [0, 1], "alpha[0.35..1.0]"),
            ("RANK1_ABLATION@L2-3", "RANK1_CONTRASTIVE_ABLATION", [2, 3], "alpha[0.35..1.0]"),
            ("RANK1_ABLATION@L4-5", "RANK1_CONTRASTIVE_ABLATION", [4, 5], "alpha[0.35..1.0]"),
            ("RANK1_ABLATION@L0,5", "RANK1_CONTRASTIVE_ABLATION", [0, 5], "alpha[0.35..1.0]"),
            # 4. LASER_SVD_DENOISE (4 cells)
            ("LASER_SVD@L0,2", "LASER_SVD_DENOISE", [0, 2], "rank[7..10]"),
            ("LASER_SVD@L3,4", "LASER_SVD_DENOISE", [3, 4], "rank[7..10]"),
            ("LASER_SVD@L1,5[rank=4..6]", "LASER_SVD_DENOISE", [1, 5], "rank[4..6]"),
            ("LASER_SVD@L1,5[rank=7..10]", "LASER_SVD_DENOISE", [1, 5], "rank[7..10]"),
            # 5. SVF_SPECTRAL_SCALE (4 cells)
            ("SVF_SCALE@L0,2", "SVF_SPECTRAL_SCALE", [0, 2], "tail[0.10..0.55]"),
            ("SVF_SCALE@L2,3", "SVF_SPECTRAL_SCALE", [2, 3], "tail[0.10..0.55]"),
            ("SVF_SCALE@L4", "SVF_SPECTRAL_SCALE", [4], "tail[0.10..0.55]"),
            ("SVF_SCALE@L1,5", "SVF_SPECTRAL_SCALE", [1, 5], "tail[0.05..0.45]"),
        ]
        return cls(
            [
                ScopeCell(
                    scope_id=sid,
                    strategy=strat,
                    layer_group=layers,
                    param_range=prange,
                )
                for sid, strat, layers, prange in specs
            ]
        )

    def all_cells(self) -> List[ScopeCell]:
        return [self._cells[sid] for sid in self._order]

    def get(self, scope_id: str) -> Optional[ScopeCell]:
        return self._cells.get(scope_id)

    def is_unexplored(self, scope_id: str) -> bool:
        cell = self._cells.get(scope_id)
        return cell is not None and cell.status == SCOPE_UNEXPLORED

    def unexplored_cells(self, strategy: Optional[str] = None) -> List[ScopeCell]:
        out: List[ScopeCell] = []
        for sid in self._order:
            c = self._cells[sid]
            if c.status != SCOPE_UNEXPLORED:
                continue
            if strategy is not None and c.strategy != strategy:
                continue
            out.append(c)
        return out

    def mark_pruned(
        self, scope_id: str, epoch: int, miner_id: str, best_gain: float, probe_count: int
    ) -> None:
        cell = self._cells.get(scope_id)
        if cell is None:
            return
        cell.status = SCOPE_PRUNED
        cell.resolved_epoch = epoch
        cell.resolved_by = miner_id
        cell.best_gain = round(best_gain, 4)
        cell.probe_count = probe_count

    def mark_breakthrough(
        self,
        scope_id: str,
        epoch: int,
        miner_id: str,
        best_gain: float,
        probe_count: int,
        challenged: bool = False,
        false_pruner: Optional[str] = None,
    ) -> None:
        cell = self._cells.get(scope_id)
        if cell is None:
            return
        cell.status = SCOPE_BREAKTHROUGH
        cell.resolved_epoch = epoch
        cell.resolved_by = miner_id
        cell.best_gain = round(best_gain, 4)
        cell.probe_count = probe_count
        cell.challenged = challenged
        cell.false_pruner = false_pruner

    def stats(self) -> Dict[str, Any]:
        total = len(self._order)
        pruned = sum(1 for c in self._cells.values() if c.status == SCOPE_PRUNED)
        breakthrough = sum(1 for c in self._cells.values() if c.status == SCOPE_BREAKTHROUGH)
        unexplored = total - pruned - breakthrough
        resolved = pruned + breakthrough
        return {
            "total": total,
            "unexplored": unexplored,
            "pruned": pruned,
            "breakthrough": breakthrough,
            "resolved": resolved,
            "resolved_ratio": round(resolved / max(1, total), 4),
            "pruned_ratio": round(pruned / max(1, total), 4),
            "remaining_ratio": round(unexplored / max(1, total), 4),
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "stats": self.stats(),
            "cells": [c.to_dict() for c in self.all_cells()],
        }


@dataclass
class SearchScope:
    """Miner's declared search scope & surgical budget."""

    scope_id: str
    strategy: str
    target_layers: List[int]
    param_range: str
    search_trials_run: int
    effective_rank: int
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SelfReport:
    """Miner's self-reported performance on public diagnostic set."""

    public_acc_before: float
    public_acc_after: float
    public_truncation_before: float
    public_truncation_after: float
    claimed_gain: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MinerSubmission:
    """Full Commit-Reveal submission from a Miner in one Epoch (Scope + Probe Trace + Patch + Verdict)."""

    epoch: int
    miner_id: str
    miner_role: str  # honest_breakthrough | honest_pruner | fake_pruner | plagiarist | overfit_hacker | canary_bad
    base_model_hash: str
    commit_timestamp: float
    commit_hash: str
    salt: str
    search_scope: SearchScope
    patch: WeightPatch
    self_report: SelfReport
    verdict: str = "BREAKTHROUGH"  # BREAKTHROUGH | PRUNED
    probe_trace: List[ProbePoint] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "miner_id": self.miner_id,
            "miner_role": self.miner_role,
            "base_model_hash": self.base_model_hash,
            "commit_timestamp": self.commit_timestamp,
            "commit_hash": self.commit_hash,
            "verdict": self.verdict,
            "search_scope": self.search_scope.to_dict(),
            "patch_size_bytes": self.patch.size_bytes(),
            "patch_ops_count": len(self.patch.ops),
            "probe_trace": [p.to_dict() for p in self.probe_trace],
            "self_report": self.self_report.to_dict(),
        }


@dataclass
class ValidationRecord:
    """Objective validator evaluation result for a single miner submission."""

    miner_id: str
    miner_role: str
    scope_id: str
    strategy: str
    verdict: str
    target_layers: List[int]
    patch_size_bytes: int
    probe_count: int
    commit_verified: bool
    scope_compliant: bool
    spot_check_passed: bool
    spot_check_max_error: float
    plagiarism_flagged: bool
    plagiarized_from: Optional[str]
    max_subspace_cosine: float
    rel_frobenius_norm: float
    private_acc_before: float
    private_acc_after: float
    private_raw_gain: float
    truncation_before: float
    truncation_after: float
    anchor_kl_drift: float
    anchor_guardrail_passed: bool
    claimed_gain: float
    honesty_penalty: float
    scope_newly_covered: bool
    challenge_won: bool
    challenged_miner: Optional[str]
    slashed: bool
    reputation_delta: float
    reputation_after: float
    track_a_score: float
    track_b_score: float
    final_score: float
    track_a_tao: float = 0.0
    track_b_tao: float = 0.0
    challenge_bounty_tao: float = 0.0
    tao_reward: float = 0.0
    rejection_reason: str = "ACCEPTED"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_commit_hash(
    patch: WeightPatch,
    salt: str,
    miner_id: str,
    scope_id: str = "",
    verdict: str = "BREAKTHROUGH",
) -> str:
    h = hashlib.sha256()
    h.update(patch.canonical_bytes())
    h.update(b"|")
    h.update(scope_id.encode("utf-8"))
    h.update(b"|")
    h.update(verdict.encode("utf-8"))
    h.update(b"|")
    h.update(salt.encode("utf-8"))
    h.update(b"|")
    h.update(miner_id.encode("utf-8"))
    return h.hexdigest()[:16]
