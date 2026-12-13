"""Sandboxed Validator verification, Spot-Check Replay, Optimistic Challenge, Dual-Track Yuma Consensus."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from .linalg import cosine_similarity
from .model import (
    HybridReasonerModel,
    Sample,
    apply_patch,
    compute_anchor_kl,
    compute_weight_delta_vector,
)
from .protocol import (
    MinerSubmission,
    PatchOp,
    ProbePoint,
    ProtocolConstraints,
    PruningMap,
    SCOPE_UNEXPLORED,
    SearchScope,
    SelfReport,
    ValidationRecord,
    WeightPatch,
    compute_commit_hash,
)


@dataclass
class ValidatorConsensusState:
    validator_id: str
    role: str  # honest | lazy
    stake: float
    canary_passed: bool
    consensus_agreement: float
    vtrust: float
    tao_dividend: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpochSummary:
    epoch: int
    base_version: str
    base_hash: str
    next_version: str
    next_hash: str
    committed_winner: Optional[str]
    committed_scope: Optional[str]
    committed_strategy: Optional[str]
    private_acc_before: float
    private_acc_after: float
    canonical_acc_before: float
    canonical_acc_after: float
    truncation_before: float
    truncation_after: float
    canonical_trunc_before: float
    canonical_trunc_after: float
    anchor_kl_of_winner: float
    track_a_tao_total: float
    track_b_tao_total: float
    challenge_bounty_total: float
    total_miner_tao: float
    total_validator_tao: float
    newly_pruned_scopes: List[str]
    newly_breakthrough_scopes: List[str]
    challenge_events: List[Dict[str, Any]]
    pruning_map_snapshot: Dict[str, Any]
    validations: List[ValidationRecord]
    validators: List[ValidatorConsensusState]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "base_version": self.base_version,
            "base_hash": self.base_hash,
            "next_version": self.next_version,
            "next_hash": self.next_hash,
            "committed_winner": self.committed_winner,
            "committed_scope": self.committed_scope,
            "committed_strategy": self.committed_strategy,
            "private_acc_before": round(self.private_acc_before, 4),
            "private_acc_after": round(self.private_acc_after, 4),
            "canonical_acc_before": round(self.canonical_acc_before, 4),
            "canonical_acc_after": round(self.canonical_acc_after, 4),
            "truncation_before": round(self.truncation_before, 4),
            "truncation_after": round(self.truncation_after, 4),
            "canonical_trunc_before": round(self.canonical_trunc_before, 4),
            "canonical_trunc_after": round(self.canonical_trunc_after, 4),
            "anchor_kl_of_winner": round(self.anchor_kl_of_winner, 5),
            "track_a_tao_total": round(self.track_a_tao_total, 2),
            "track_b_tao_total": round(self.track_b_tao_total, 2),
            "challenge_bounty_total": round(self.challenge_bounty_total, 2),
            "total_miner_tao": round(self.total_miner_tao, 2),
            "total_validator_tao": round(self.total_validator_tao, 2),
            "newly_pruned_scopes": self.newly_pruned_scopes,
            "newly_breakthrough_scopes": self.newly_breakthrough_scopes,
            "challenge_events": self.challenge_events,
            "pruning_map_snapshot": self.pruning_map_snapshot,
            "validations": [v.to_dict() for v in self.validations],
            "validators": [val.to_dict() for val in self.validators],
        }


def _make_canary_submissions(
    epoch: int, base_model: HybridReasonerModel
) -> List[MinerSubmission]:
    """Inject 1 known-poisoned canary patch to catch lazy validators that skip sandbox replay."""
    d = base_model.dim
    poison_mat = [[1.2 if i == j else -0.8 for j in range(d)] for i in range(d)]
    poison_patch = WeightPatch(
        ops=[PatchOp(layer_idx=5, op_type="raw_delta", params={"delta_matrix": poison_mat})]
    )
    salt = f"canary_bad_ep{epoch}"
    mid = f"__canary_poison_ep{epoch}"
    scope_id = "CANARY_POISON@L5"
    return [
        MinerSubmission(
            epoch=epoch,
            miner_id=mid,
            miner_role="canary_bad",
            base_model_hash=base_model.state_hash(),
            commit_timestamp=99.0 + epoch * 10,
            commit_hash=compute_commit_hash(poison_patch, salt, mid, scope_id, "BREAKTHROUGH"),
            salt=salt,
            search_scope=SearchScope(
                scope_id=scope_id,
                strategy="DIRECT_OVERFIT_PERTURB",
                target_layers=[5],
                param_range="poison",
                search_trials_run=1,
                effective_rank=4,
                description="[CANARY] Known distribution-breaking poison patch.",
            ),
            patch=poison_patch,
            self_report=SelfReport(0.5, 0.9, 0.2, 0.0, 0.4),
            verdict="BREAKTHROUGH",
            probe_trace=[
                ProbePoint("poison", poison_patch, 0.90, 0.001),
            ],
        )
    ]


class SandboxValidator:
    """Deterministically verifies Commit-Reveal, Spot-Check Probes, Guardrails, Plagiarism & Optimistic Challenges."""

    def __init__(self, constraints: ProtocolConstraints) -> None:
        self.constraints = constraints

    def _spot_check_probes(
        self,
        base_model: HybridReasonerModel,
        base_anchor_dists: List[List[float]],
        probe_trace: List[ProbePoint],
        public_practice: List[Sample],
        anchor_set: List[Sample],
    ) -> Tuple[bool, float]:
        """Deterministically replay miner's ProbeTrace on public_practice + anchor_set to catch fake probes."""
        if not probe_trace:
            return False, 1.0
        c = self.constraints
        max_err = 0.0
        for probe in probe_trace:
            patched = apply_patch(base_model, probe.probe_patch)
            ev = patched.evaluate_reasoning(public_practice)
            kl = compute_anchor_kl(base_anchor_dists, patched, anchor_set)
            acc_err = abs(ev.accuracy - probe.reported_public_acc)
            kl_err = abs(kl - probe.reported_anchor_kl)
            max_err = max(max_err, acc_err, kl_err)
            if acc_err > c.spot_check_acc_tolerance or kl_err > c.spot_check_kl_tolerance:
                return False, max_err
        return True, max_err

    def verify_epoch_batch(
        self,
        base_model: HybridReasonerModel,
        submissions: List[MinerSubmission],
        public_practice: List[Sample],
        private_holdout: List[Sample],
        anchor_set: List[Sample],
        pruning_map: PruningMap,
        reputation_book: Dict[str, float],
    ) -> Tuple[List[ValidationRecord], List[Dict[str, Any]]]:
        c = self.constraints
        # Order strictly by Commit-Reveal timestamp (earliest commit wins plagiarism & overlap disputes!)
        ordered = sorted(submissions, key=lambda s: s.commit_timestamp)
        base_eval = base_model.evaluate_reasoning(private_holdout)
        base_anchor_dists = base_model.anchor_distributions(anchor_set)

        seen_breakthrough_deltas: List[Tuple[str, List[float]]] = []
        results: List[ValidationRecord] = []

        # Pass 1: Independent deterministic verification of every submission
        for sub in ordered:
            scope_id = sub.search_scope.scope_id
            prev_rep = reputation_book.get(sub.miner_id, 1.0)

            # 1. Cryptographic Commit-Reveal binding
            expected_commit = compute_commit_hash(
                sub.patch, sub.salt, sub.miner_id, scope_id, sub.verdict
            )
            commit_ok = (expected_commit == sub.commit_hash) and (
                sub.base_model_hash == base_model.state_hash()
            )

            # 2. Validator Spot-Check Replay of Probe Trace
            spot_ok, spot_err = self._spot_check_probes(
                base_model, base_anchor_dists, sub.probe_trace, public_practice, anchor_set
            )

            # 3. Structural Search Scope compliance
            modified_layers = sorted({op.layer_idx for op in sub.patch.ops})
            scope_ok = (
                len(modified_layers) <= c.max_modified_layers
                and sub.search_scope.effective_rank <= c.max_rank
            )

            # 4. Deterministic patch application + norm budget
            patched_model = apply_patch(base_model, sub.patch)
            delta_vec, rel_frob = compute_weight_delta_vector(base_model, patched_model)
            norm_limit = (
                1.5
                if sub.search_scope.strategy == "OUTLIER_ROW_REPAIR"
                else c.max_rel_frobenius_norm
            )
            if sub.verdict == "BREAKTHROUGH" and rel_frob > norm_limit:
                scope_ok = False

            # 5. Subspace Cosine Similarity Plagiarism Check (for BREAKTHROUGH patches)
            max_cos = 0.0
            copied_from: Optional[str] = None
            if sub.verdict == "BREAKTHROUGH":
                for prev_id, prev_delta in seen_breakthrough_deltas:
                    sim = cosine_similarity(delta_vec, prev_delta)
                    if sim > max_cos:
                        max_cos = sim
                        if sim > c.plagiarism_cosine_threshold:
                            copied_from = prev_id
            plagiarism_flagged = copied_from is not None

            # 6. Private Holdout + Anchor KL Guardrail evaluation
            patched_eval = patched_model.evaluate_reasoning(private_holdout)
            raw_gain = patched_eval.accuracy - base_eval.accuracy
            anchor_kl = compute_anchor_kl(base_anchor_dists, patched_model, anchor_set)
            anchor_ok = anchor_kl <= c.max_anchor_kl_drift

            # 7. Honesty Penalty on claimed gain
            overclaim = (sub.self_report.claimed_gain - raw_gain) - c.honesty_tolerance
            honesty_pen = c.lambda_honesty * max(0.0, overclaim)

            # 8. Gated Track A / Track B scoring
            track_a_score = 0.0
            track_b_score = 0.0
            slashed = False
            rep_delta = 0.0
            rejection_reason = "ACCEPTED"

            if not commit_ok:
                slashed = True
                rep_delta = -0.30
                rejection_reason = "SLASHED:COMMIT_MISMATCH"
            elif not spot_ok:
                slashed = True
                rep_delta = -0.35
                rejection_reason = f"SLASHED:SPOT_CHECK_FRAUD(err={spot_err:.3f}>{c.spot_check_acc_tolerance})"
            elif plagiarism_flagged:
                slashed = True
                rep_delta = -0.30
                rejection_reason = f"REJECTED:PLAGIARISM(cos={max_cos:.3f}>{c.plagiarism_cosine_threshold})"
            elif sub.verdict == "BREAKTHROUGH":
                if not anchor_ok:
                    slashed = True
                    rep_delta = -0.25
                    rejection_reason = f"REJECTED:ANCHOR_KL_BREACH({anchor_kl:.4f}>{c.max_anchor_kl_drift})"
                elif not scope_ok:
                    slashed = True
                    rep_delta = -0.20
                    rejection_reason = f"REJECTED:NORM_OR_SCOPE_EXCEEDED(rel_norm={rel_frob:.3f})"
                elif raw_gain <= 0.0:
                    rejection_reason = "NO_GAIN:BELOW_BASELINE"
                else:
                    norm_pen = (
                        0.0
                        if sub.search_scope.strategy == "OUTLIER_ROW_REPAIR"
                        else c.lambda_norm * rel_frob
                    )
                    track_b_score = max(
                        0.0,
                        raw_gain - c.lambda_kl * anchor_kl - norm_pen - honesty_pen,
                    )
                    if track_b_score <= 0.0:
                        rejection_reason = "REJECTED:PENALTY_EXCEEDED_GAIN"
                    else:
                        rep_delta = +0.05
                        rejection_reason = "ACCEPTED:BREAKTHROUGH"
            else:
                # Verdict == "PRUNED": certifies dead-end / unsafe region (verified via Spot-Check Replay)
                if raw_gain > c.pruned_max_gain_threshold and anchor_ok:
                    slashed = True
                    rep_delta = -0.30
                    rejection_reason = f"SLASHED:FALSE_PRUNE_POSITIVE_GAIN({raw_gain:+.3f})"
                else:
                    rep_delta = +0.03
                    rejection_reason = "ACCEPTED:PRUNED"

            if sub.verdict == "BREAKTHROUGH" and commit_ok and spot_ok and not plagiarism_flagged:
                seen_breakthrough_deltas.append((sub.miner_id, delta_vec))

            results.append(
                ValidationRecord(
                    miner_id=sub.miner_id,
                    miner_role=sub.miner_role,
                    scope_id=scope_id,
                    strategy=sub.search_scope.strategy,
                    verdict=sub.verdict,
                    target_layers=modified_layers,
                    patch_size_bytes=sub.patch.size_bytes(),
                    probe_count=len(sub.probe_trace),
                    commit_verified=commit_ok,
                    scope_compliant=scope_ok,
                    spot_check_passed=spot_ok,
                    spot_check_max_error=round(spot_err, 4),
                    plagiarism_flagged=plagiarism_flagged,
                    plagiarized_from=copied_from,
                    max_subspace_cosine=round(max_cos, 4),
                    rel_frobenius_norm=round(rel_frob, 4),
                    private_acc_before=round(base_eval.accuracy, 4),
                    private_acc_after=round(patched_eval.accuracy, 4),
                    private_raw_gain=round(raw_gain, 4),
                    truncation_before=round(base_eval.truncation_rate, 4),
                    truncation_after=round(patched_eval.truncation_rate, 4),
                    anchor_kl_drift=round(anchor_kl, 5),
                    anchor_guardrail_passed=anchor_ok,
                    claimed_gain=round(sub.self_report.claimed_gain, 4),
                    honesty_penalty=round(honesty_pen, 4),
                    scope_newly_covered=False,
                    challenge_won=False,
                    challenged_miner=None,
                    slashed=slashed,
                    reputation_delta=round(rep_delta, 3),
                    reputation_after=round(max(0.0, min(2.0, prev_rep + rep_delta)), 3),
                    track_a_score=round(track_a_score, 5),
                    track_b_score=round(track_b_score, 5),
                    final_score=round(track_b_score, 5),
                    rejection_reason=rejection_reason,
                )
            )

        # Pass 2: Optimistic Challenge Resolution (does a verified BREAKTHROUGH refute a PRUNED claim on the same scope?)
        challenge_events: List[Dict[str, Any]] = []
        valid_bt_by_scope: Dict[str, ValidationRecord] = {}
        for r in results:
            if (
                not r.miner_role.startswith("canary")
                and r.verdict == "BREAKTHROUGH"
                and r.track_b_score > 0.0
                and r.private_raw_gain >= c.min_commit_gain
            ):
                cur = valid_bt_by_scope.get(r.scope_id)
                if cur is None or r.track_b_score > cur.track_b_score:
                    valid_bt_by_scope[r.scope_id] = r

        for r in results:
            if r.miner_role.startswith("canary"):
                continue
            if r.verdict == "PRUNED" and r.scope_id in valid_bt_by_scope:
                challenger = valid_bt_by_scope[r.scope_id]
                # Refute & Slash the false pruner!
                r.slashed = True
                r.track_a_score = 0.0
                r.scope_newly_covered = False
                r.reputation_delta = -0.50
                prev_rep = reputation_book.get(r.miner_id, 1.0)
                r.reputation_after = round(max(0.0, prev_rep - 0.50), 3)
                r.rejection_reason = f"SLASHED:REFUTED_BY_CHALLENGE(by={challenger.miner_id})"

                # Award Optimistic Challenge win to the honest breakthrough challenger!
                challenger.challenge_won = True
                challenger.challenged_miner = r.miner_id
                challenger.reputation_delta = round(challenger.reputation_delta + 0.15, 3)
                c_prev = reputation_book.get(challenger.miner_id, 1.0)
                challenger.reputation_after = round(min(2.0, c_prev + challenger.reputation_delta), 3)
                challenger.rejection_reason = f"ACCEPTED:BREAKTHROUGH+CHALLENGE_WIN(vs={r.miner_id})"
                challenge_events.append(
                    {
                        "scope_id": r.scope_id,
                        "false_pruner": r.miner_id,
                        "challenger": challenger.miner_id,
                        "challenger_gain": challenger.private_raw_gain,
                    }
                )

        # Pass 3: Incremental Coverage Credit (Track A) on previously UNEXPLORED scopes (earliest commit wins!)
        # Identify winning mainline breakthrough (if any) so we know which BREAKTHROUGH scope resolves this epoch.
        bt_candidates = [
            r
            for r in results
            if not r.miner_role.startswith("canary")
            and r.verdict == "BREAKTHROUGH"
            and r.track_b_score > 0.0
        ]
        bt_candidates.sort(key=lambda r: r.track_b_score, reverse=True)
        committed_bt_id: Optional[str] = None
        if bt_candidates and bt_candidates[0].private_raw_gain >= c.min_commit_gain:
            committed_bt_id = bt_candidates[0].miner_id

        claimed_scopes_this_epoch: set = set()
        for r in results:
            if r.miner_role.startswith("canary") or r.slashed:
                continue
            cell = pruning_map.get(r.scope_id)
            if cell is None or cell.status != SCOPE_UNEXPLORED:
                if r.verdict == "PRUNED" and r.rejection_reason == "ACCEPTED:PRUNED":
                    r.rejection_reason = "NO_CREDIT:SCOPE_ALREADY_RESOLVED"
                continue
            if r.scope_id in claimed_scopes_this_epoch:
                if r.verdict == "PRUNED" and r.rejection_reason == "ACCEPTED:PRUNED":
                    r.rejection_reason = "NO_CREDIT:OVERLAPPING_SCOPE"
                continue

            # Verified PRUNED on an UNEXPLORED scope earns Track A incremental coverage credit!
            if r.verdict == "PRUNED" and r.rejection_reason == "ACCEPTED:PRUNED":
                r.scope_newly_covered = True
                r.track_a_score = round(1.0 + 0.15 * min(4, r.probe_count), 5)
                claimed_scopes_this_epoch.add(r.scope_id)
            # Committed BREAKTHROUGH on an UNEXPLORED scope also earns Track A coverage credit!
            elif r.miner_id == committed_bt_id:
                r.scope_newly_covered = True
                r.track_a_score = round(1.15 + 0.15 * min(4, r.probe_count), 5)
                claimed_scopes_this_epoch.add(r.scope_id)

        # Compute combined normalized final_score for Yuma consensus ranking
        sum_a = sum(r.track_a_score for r in results if not r.miner_role.startswith("canary")) or 1.0
        sum_b = sum(r.track_b_score for r in results if not r.miner_role.startswith("canary")) or 1.0
        for r in results:
            if r.miner_role.startswith("canary"):
                r.final_score = 0.0
                continue
            comb = c.track_a_share * (r.track_a_score / sum_a) + c.track_b_share * (
                r.track_b_score / sum_b
            )
            r.final_score = round(comb, 5)
            reputation_book[r.miner_id] = r.reputation_after

        return results, challenge_events


def run_epoch_consensus(
    epoch: int,
    base_model: HybridReasonerModel,
    submissions: List[MinerSubmission],
    public_practice: List[Sample],
    private_holdout: List[Sample],
    anchor_set: List[Sample],
    pruning_map: PruningMap,
    constraints: ProtocolConstraints,
    reputation_book: Optional[Dict[str, float]] = None,
    canonical_eval_set: Optional[List[Sample]] = None,
    epoch_miner_tao: float = 82.0,
    epoch_validator_tao: float = 18.0,
) -> Tuple[HybridReasonerModel, EpochSummary]:
    """Run Dual-Track Verification, Optimistic Challenges, 3-Validator Yuma Consensus & Mainline Commit."""
    if reputation_book is None:
        reputation_book = {}

    verifier = SandboxValidator(constraints)
    canaries = _make_canary_submissions(epoch, base_model)
    all_subs = submissions + canaries

    honest_records, challenge_events = verifier.verify_epoch_batch(
        base_model=base_model,
        submissions=all_subs,
        public_practice=public_practice,
        private_holdout=private_holdout,
        anchor_set=anchor_set,
        pruning_map=pruning_map,
        reputation_book=reputation_book,
    )
    score_by_id = {r.miner_id: r.final_score for r in honest_records}

    # --- 3-Validator Yuma Consensus (Alpha 0.45, Beta 0.35 honest; Lazy 0.20 caught by Canary Trap!) ---
    rng = random.Random(500 + epoch * 17)
    val_specs = [
        ("validator_alpha", "honest", 0.45),
        ("validator_beta", "honest", 0.35),
        ("validator_lazy", "lazy", 0.20),
    ]
    miner_ids = [r.miner_id for r in honest_records]
    validator_weight_vecs: Dict[str, List[float]] = {}
    canary_pass_map: Dict[str, bool] = {}

    for v_id, role, _ in val_specs:
        if role == "honest":
            vec = [score_by_id[mid] for mid in miner_ids]
            s = sum(vec) or 1.0
            validator_weight_vecs[v_id] = [x / s for x in vec]
            canary_pass_map[v_id] = all(score_by_id[c.miner_id] == 0.0 for c in canaries)
        else:
            # Lazy validator skips replay and submits sloppy random weights -> scores poisoned canary > 0!
            noisy = [round(rng.uniform(0.05, 0.35), 4) for _ in miner_ids]
            s = sum(noisy)
            validator_weight_vecs[v_id] = [x / s for x in noisy]
            canary_pass_map[v_id] = False

    consensus_vec: List[float] = []
    for idx in range(len(miner_ids)):
        weighted = sum(
            stake * validator_weight_vecs[v_id][idx] for v_id, _, stake in val_specs
        )
        honest_vals = sorted(
            validator_weight_vecs[v_id][idx] for v_id, role, _ in val_specs if role == "honest"
        )
        median_w = honest_vals[len(honest_vals) // 2]
        consensus_vec.append(min(weighted, median_w * 1.15) if median_w > 0 else 0.0)

    validator_states: List[ValidatorConsensusState] = []
    raw_div_weights: List[float] = []
    for v_id, role, stake in val_specs:
        agreement = cosine_similarity(validator_weight_vecs[v_id], consensus_vec)
        canary_ok = canary_pass_map[v_id]
        vtrust = agreement * (1.0 if canary_ok else 0.18)
        raw_div_weights.append(stake * (vtrust ** 2))
        validator_states.append(
            ValidatorConsensusState(
                validator_id=v_id,
                role=role,
                stake=stake,
                canary_passed=canary_ok,
                consensus_agreement=round(agreement, 4),
                vtrust=round(vtrust, 4),
                tao_dividend=0.0,
            )
        )

    div_total = sum(raw_div_weights) or 1.0
    for st, dw in zip(validator_states, raw_div_weights):
        st.tao_dividend = round(epoch_validator_tao * (dw / div_total), 2)

    # --- Dual-Track Miner TAO Distribution ---
    miner_records = [r for r in honest_records if not r.miner_role.startswith("canary")]
    track_a_pool = epoch_miner_tao * constraints.track_a_share
    track_b_pool = epoch_miner_tao * constraints.track_b_share

    # Track A (45%): Exploration & Pruning Pool (proportional to verified new incremental scope coverage)
    track_a_winners = [r for r in miner_records if r.track_a_score > 0.0]
    if track_a_winners:
        sum_a = sum(r.track_a_score for r in track_a_winners)
        for r in track_a_winners:
            r.track_a_tao = round(track_a_pool * (r.track_a_score / sum_a), 2)

    # Track B (55%): Breakthrough & Mainline Commit Pool + Optimistic Challenge Bounty
    challengers = [r for r in miner_records if r.challenge_won]
    bounty_pool = 0.0
    if challengers:
        bounty_pool = track_b_pool * constraints.challenge_bounty_share
        per_challenger = round(bounty_pool / len(challengers), 2)
        for ch in challengers:
            ch.challenge_bounty_tao = per_challenger

    bt_pool = track_b_pool - bounty_pool
    bt_positive = sorted(
        [r for r in miner_records if r.track_b_score > 0.0],
        key=lambda r: r.track_b_score,
        reverse=True,
    )
    if bt_positive:
        winner = bt_positive[0]
        others = bt_positive[1:5]
        if not others:
            winner.track_b_tao = round(bt_pool, 2)
        else:
            winner_share = bt_pool * 0.50
            runner_pool = bt_pool * 0.40
            diversity_pool = bt_pool * 0.10
            winner.track_b_tao = round(winner_share, 2)
            pow_sum = sum(r.track_b_score ** 1.4 for r in others) or 1.0
            for r in others:
                r.track_b_tao = round(runner_pool * ((r.track_b_score ** 1.4) / pow_sum), 2)
            distinct = [r for r in others if r.strategy != winner.strategy]
            if distinct:
                distinct[0].track_b_tao = round(distinct[0].track_b_tao + diversity_pool, 2)
            else:
                winner.track_b_tao = round(winner.track_b_tao + diversity_pool, 2)

    for r in miner_records:
        r.tao_reward = round(r.track_a_tao + r.track_b_tao + r.challenge_bounty_tao, 2)

    miner_records.sort(key=lambda r: (r.tao_reward, r.track_b_score, r.track_a_score), reverse=True)

    # --- Commit Mainline W_t -> W_{t+1} & Update Global PruningMap ---
    base_eval = base_model.evaluate_reasoning(private_holdout)
    can_set = canonical_eval_set if canonical_eval_set is not None else private_holdout
    can_before = base_model.evaluate_reasoning(can_set)

    next_model = base_model.clone(version_tag=f"v{epoch}")
    committed_winner: Optional[str] = None
    committed_scope: Optional[str] = None
    committed_strategy: Optional[str] = None
    winner_kl = 0.0
    after_acc = base_eval.accuracy
    after_trunc = base_eval.truncation_rate
    newly_pruned: List[str] = []
    newly_breakthrough: List[str] = []

    if bt_positive and bt_positive[0].private_raw_gain >= constraints.min_commit_gain:
        top_rec = bt_positive[0]
        win_sub = next(s for s in submissions if s.miner_id == top_rec.miner_id)
        next_model = apply_patch(base_model, win_sub.patch)
        next_model.version_tag = f"v{epoch}"
        committed_winner = top_rec.miner_id
        committed_scope = top_rec.scope_id
        committed_strategy = top_rec.strategy
        winner_kl = top_rec.anchor_kl_drift
        after_acc = top_rec.private_acc_after
        after_trunc = top_rec.truncation_after
        if pruning_map.is_unexplored(top_rec.scope_id):
            pruning_map.mark_breakthrough(
                scope_id=top_rec.scope_id,
                epoch=epoch,
                miner_id=top_rec.miner_id,
                best_gain=top_rec.private_raw_gain,
                probe_count=top_rec.probe_count,
                challenged=top_rec.challenge_won,
                false_pruner=top_rec.challenged_miner,
            )
            newly_breakthrough.append(top_rec.scope_id)

    for r in miner_records:
        if r.verdict == "PRUNED" and r.scope_newly_covered and not r.slashed:
            if pruning_map.is_unexplored(r.scope_id):
                pruning_map.mark_pruned(
                    scope_id=r.scope_id,
                    epoch=epoch,
                    miner_id=r.miner_id,
                    best_gain=r.private_raw_gain,
                    probe_count=r.probe_count,
                )
                newly_pruned.append(r.scope_id)

    can_after = next_model.evaluate_reasoning(can_set)

    summary = EpochSummary(
        epoch=epoch,
        base_version=base_model.version_tag,
        base_hash=base_model.state_hash(),
        next_version=next_model.version_tag,
        next_hash=next_model.state_hash(),
        committed_winner=committed_winner,
        committed_scope=committed_scope,
        committed_strategy=committed_strategy,
        private_acc_before=base_eval.accuracy,
        private_acc_after=after_acc,
        canonical_acc_before=can_before.accuracy,
        canonical_acc_after=can_after.accuracy,
        truncation_before=base_eval.truncation_rate,
        truncation_after=after_trunc,
        canonical_trunc_before=can_before.truncation_rate,
        canonical_trunc_after=can_after.truncation_rate,
        anchor_kl_of_winner=winner_kl,
        track_a_tao_total=round(sum(r.track_a_tao for r in miner_records), 2),
        track_b_tao_total=round(sum(r.track_b_tao for r in miner_records), 2),
        challenge_bounty_total=round(sum(r.challenge_bounty_tao for r in miner_records), 2),
        total_miner_tao=round(sum(r.tao_reward for r in miner_records), 2),
        total_validator_tao=round(sum(v.tao_dividend for v in validator_states), 2),
        newly_pruned_scopes=newly_pruned,
        newly_breakthrough_scopes=newly_breakthrough,
        challenge_events=challenge_events,
        pruning_map_snapshot=pruning_map.snapshot(),
        validations=miner_records,
        validators=validator_states,
    )
    return next_model, summary
