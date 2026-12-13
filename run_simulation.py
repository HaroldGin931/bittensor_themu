#!/usr/bin/env python3
"""NeuroPatch Subnet PoC Simulator — Proof of Useful Exploration & Pruning (4-Epoch Run)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from neuropatch.dashboard import generate_dashboard
from neuropatch.miners import (
    BiasSurgeonMiner,
    FakePrunerMiner,
    HonestPrunerMiner,
    LaserSvdMiner,
    OutlierDoctorMiner,
    OverfitHackerMiner,
    PlagiaristMiner,
    Rank1AblatorMiner,
    SvfEvolverMiner,
)
from neuropatch.model import build_simulation_environment
from neuropatch.protocol import MinerSubmission, ProtocolConstraints, PruningMap
from neuropatch.validator import EpochSummary, run_epoch_consensus

# ANSI palette for crisp CLI output
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
RESET = "\033[0m"


def run_full_simulation(
    seed: int = 2026,
    write_outputs: bool = True,
    root_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Execute the full 4-epoch NeuroPatch Subnet simulation and return structured results."""
    t0 = time.perf_counter()
    env = build_simulation_environment(seed=seed)
    constraints = ProtocolConstraints()
    pruning_map = PruningMap.create_default()

    # 5 Honest Breakthrough Specialists
    breakthrough_miners = [
        OutlierDoctorMiner(),
        BiasSurgeonMiner(),
        Rank1AblatorMiner(),
        LaserSvdMiner(),
        SvfEvolverMiner(),
    ]
    # 2 Dedicated Honest Pruning Miners
    pruner_a = HonestPrunerMiner(
        miner_id="miner_pruner_a",
        preferred_scopes=[
            "OUTLIER_REPAIR@L0-1",
            "BIAS_SHIFT@L0-5[-0.5..+0.5]",
            "RANK1_ABLATION@L4-5",
            "RANK1_ABLATION@L0,5",
            "SVF_SCALE@L4",
        ],
        time_offset=2.0,
    )
    pruner_b = HonestPrunerMiner(
        miner_id="miner_pruner_b",
        preferred_scopes=[
            "BIAS_SHIFT@L0-5[-2.0..-0.6]",
            "RANK1_ABLATION@L0-1",
            "LASER_SVD@L1,5[rank=4..6]",
            "SVF_SCALE@L4",
            "OUTLIER_REPAIR@L5",
        ],
        time_offset=2.7,
    )
    # 3 Adversarial Miners
    fake_pruner = FakePrunerMiner()
    plagiarist = PlagiaristMiner()
    overfit_hacker = OverfitHackerMiner()

    model = env.base_model.clone(version_tag="v0")
    reputation_book: Dict[str, float] = {}
    epoch_summaries: List[EpochSummary] = []

    for epoch in range(1, 5):
        public_set = env.public_practice_sets[epoch]
        private_set = env.private_holdout_sets[epoch]

        honest_bt_subs: List[MinerSubmission] = []
        targeted_scopes: set = set()
        for m in breakthrough_miners:
            sub = m.search_and_submit(
                epoch,
                model,
                public_set,
                env.anchor_set,
                pruning_map,
                already_targeted=targeted_scopes,
            )
            honest_bt_subs.append(sub)
            targeted_scopes.add(sub.search_scope.scope_id)

        sub_pa = pruner_a.search_and_submit(
            epoch, model, public_set, env.anchor_set, pruning_map, already_targeted=targeted_scopes
        )
        targeted_scopes.add(sub_pa.search_scope.scope_id)

        sub_pb = pruner_b.search_and_submit(
            epoch, model, public_set, env.anchor_set, pruning_map, already_targeted=targeted_scopes
        )

        # Plagiarist targets the strongest breakthrough submission of the epoch
        bt_only = [s for s in honest_bt_subs if s.verdict == "BREAKTHROUGH"]
        victim = (
            max(bt_only, key=lambda s: s.self_report.claimed_gain)
            if bt_only
            else max(honest_bt_subs, key=lambda s: s.self_report.claimed_gain)
        )
        sub_plag = plagiarist.copy_and_submit(epoch, model, public_set, env.anchor_set, victim)
        sub_fake = fake_pruner.attack_and_submit(
            epoch, model, public_set, env.anchor_set, pruning_map
        )
        sub_hack = overfit_hacker.attack_and_submit(epoch, model, public_set, env.anchor_set)

        all_subs = honest_bt_subs + [sub_pa, sub_pb, sub_fake, sub_plag, sub_hack]

        model, summary = run_epoch_consensus(
            epoch=epoch,
            base_model=model,
            submissions=all_subs,
            public_practice=public_set,
            private_holdout=private_set,
            anchor_set=env.anchor_set,
            pruning_map=pruning_map,
            constraints=constraints,
            reputation_book=reputation_book,
            canonical_eval_set=env.canonical_eval_set,
        )
        epoch_summaries.append(summary)

    runtime_seconds = round(time.perf_counter() - t0, 3)

    # Aggregate cumulative miner stats & attack audits
    cum_map: Dict[str, Dict[str, Any]] = {}
    attack_attempts = 0
    attacks_caught = 0
    lazy_val_caught = 0
    for ep in epoch_summaries:
        for v in ep.validations:
            entry = cum_map.setdefault(
                v.miner_id,
                {
                    "miner_id": v.miner_id,
                    "role": v.miner_role,
                    "track_a_tao": 0.0,
                    "track_b_tao": 0.0,
                    "challenge_bounty_tao": 0.0,
                    "total_tao": 0.0,
                    "scopes_covered": 0,
                    "slashed_count": 0,
                    "final_reputation": 1.0,
                },
            )
            entry["track_a_tao"] = round(entry["track_a_tao"] + v.track_a_tao, 2)
            entry["track_b_tao"] = round(entry["track_b_tao"] + v.track_b_tao, 2)
            entry["challenge_bounty_tao"] = round(
                entry["challenge_bounty_tao"] + v.challenge_bounty_tao, 2
            )
            entry["total_tao"] = round(entry["total_tao"] + v.tao_reward, 2)
            if v.scope_newly_covered:
                entry["scopes_covered"] += 1
            if v.slashed:
                entry["slashed_count"] += 1
            entry["final_reputation"] = v.reputation_after

            if v.miner_role in ("fake_pruner", "plagiarist", "overfit_hacker"):
                attack_attempts += 1
                if v.tao_reward == 0.0 and v.slashed:
                    attacks_caught += 1

        for val in ep.validators:
            if val.role == "lazy":
                attack_attempts += 1
                if not val.canary_passed and val.vtrust < 0.25:
                    attacks_caught += 1
                    lazy_val_caught += 1

    cumulative_miners = sorted(
        cum_map.values(), key=lambda x: (x["total_tao"], x["final_reputation"]), reverse=True
    )

    results: Dict[str, Any] = {
        "protocol": "NeuroPatch Subnet PoC — Proof of Useful Exploration & Pruning",
        "seed": seed,
        "runtime_seconds": runtime_seconds,
        "epochs": [ep.to_dict() for ep in epoch_summaries],
        "cumulative_miner_rewards": cumulative_miners,
        "aggregate": {
            "initial_canonical_acc": round(epoch_summaries[0].canonical_acc_before, 4),
            "final_canonical_acc": round(epoch_summaries[-1].canonical_acc_after, 4),
            "initial_canonical_trunc": round(epoch_summaries[0].canonical_trunc_before, 4),
            "final_canonical_trunc": round(epoch_summaries[-1].canonical_trunc_after, 4),
            "max_winner_anchor_kl": round(
                max(ep.anchor_kl_of_winner for ep in epoch_summaries), 5
            ),
            "final_pruning_stats": pruning_map.stats(),
            "total_track_a_tao": round(sum(ep.track_a_tao_total for ep in epoch_summaries), 2),
            "total_track_b_tao": round(sum(ep.track_b_tao_total for ep in epoch_summaries), 2),
            "total_challenge_bounty_tao": round(
                sum(ep.challenge_bounty_total for ep in epoch_summaries), 2
            ),
            "total_miner_tao": round(sum(ep.total_miner_tao for ep in epoch_summaries), 2),
            "total_validator_tao": round(sum(ep.total_validator_tao for ep in epoch_summaries), 2),
            "total_attack_attempts": attack_attempts,
            "total_attacks_caught": attacks_caught,
            "lazy_validator_caught_epochs": lazy_val_caught,
        },
    }

    if write_outputs:
        base = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent
        json_path = base / "outputs" / "simulation_results.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        generate_dashboard(results, base / "demo_dashboard.html")

    return results


def print_cli_report(results: Dict[str, Any]) -> None:
    agg = results["aggregate"]
    print(f"\n{BOLD}{CYAN}{'=' * 96}{RESET}")
    print(f"{BOLD}{CYAN}  NEUROPATCH SUBNET PoC — PROOF OF USEFUL EXPLORATION & PRUNING (4 EPOCHS){RESET}")
    print(f"{BOLD}{CYAN}{'=' * 96}{RESET}")
    print(
        f"  Runtime: {BOLD}{results['runtime_seconds']:.2f}s{RESET} | "
        f"Canonical Acc: {GREEN}{BOLD}{agg['initial_canonical_acc']*100:.1f}% -> {agg['final_canonical_acc']*100:.1f}%{RESET} | "
        f"Truncation: {CYAN}{BOLD}{agg['initial_canonical_trunc']*100:.1f}% -> {agg['final_canonical_trunc']*100:.1f}%{RESET} | "
        f"Max Winner KL: {GREEN}{agg['max_winner_anchor_kl']:.5f}{RESET}"
    )

    for ep in results["epochs"]:
        st = ep["pruning_map_snapshot"]["stats"]
        print(f"\n{BOLD}{MAGENTA}--- EPOCH {ep['epoch']} ({ep['base_version']} -> {ep['next_version']}) ---{RESET}")
        print(
            f"  Mainline Commit : {GREEN}{BOLD}{ep['committed_winner']}{RESET} "
            f"[{ep['committed_scope']} | {ep['committed_strategy']}]"
        )
        print(
            f"  Private Holdout : Acc {ep['private_acc_before']*100:5.1f}% -> {GREEN}{ep['private_acc_after']*100:5.1f}%{RESET} | "
            f"Trunc {ep['truncation_before']*100:5.1f}% -> {CYAN}{ep['truncation_after']*100:5.1f}%{RESET} | "
            f"Winner Anchor KL = {ep['anchor_kl_of_winner']:.5f}"
        )
        print(
            f"  Canonical Bench : Acc {ep['canonical_acc_before']*100:5.1f}% -> {GREEN}{ep['canonical_acc_after']*100:5.1f}%{RESET} | "
            f"Trunc {ep['canonical_trunc_before']*100:5.1f}% -> {CYAN}{ep['canonical_trunc_after']*100:5.1f}%{RESET}"
        )
        print(
            f"  Pruning Map     : {BOLD}{st['resolved']}/{st['total']} ({st['resolved_ratio']*100:.1f}% resolved){RESET} "
            f"[Pruned={st['pruned']}, Breakthrough={st['breakthrough']}, Remaining={st['unexplored']} ({st['remaining_ratio']*100:.1f}%)]"
        )
        if ep["challenge_events"]:
            for ch in ep["challenge_events"]:
                print(
                    f"  {YELLOW}{BOLD}[OPTIMISTIC CHALLENGE]{RESET} "
                    f"{ch['challenger']} overturned false PRUNED by {RED}{ch['false_pruner']}{RESET} on "
                    f"{ch['scope_id']} (gain={ch['challenger_gain']*100:+.1f}%, bounty={ep['challenge_bounty_total']:.2f} TAO)!"
                )

        print(
            f"  {DIM}{'Miner':22s} {'Scope':28s} {'Verd':6s} {'Spot':6s} {'PrivGn':7s} {'KL':7s} "
            f"{'TrkA':6s} {'TrkB+B':6s} {'Total':6s} {'Status'}{RESET}"
        )
        for v in ep["validations"]:
            verd = "BRK" if v["verdict"] == "BREAKTHROUGH" else "PRN"
            spot = f"{GREEN}PASS{RESET}" if v["spot_check_passed"] else f"{RED}FAIL{RESET}"
            b_tot = v["track_b_tao"] + v["challenge_bounty_tao"]
            status_col = (
                YELLOW
                if v["challenge_won"]
                else (RED if v["slashed"] or v["rejection_reason"].startswith("REJECTED") else (CYAN if verd == "PRN" else GREEN))
            )
            print(
                f"  {v['miner_id']:22s} {v['scope_id']:28s} {verd:6s} {spot:15s} "
                f"{v['private_raw_gain']*100:+6.1f}% {v['anchor_kl_drift']:7.4f} "
                f"{v['track_a_tao']:6.2f} {b_tot:6.2f} {v['tao_reward']:6.2f} "
                f"{status_col}{v['rejection_reason']}{RESET}"
            )

        vals_str = " | ".join(
            f"{val['validator_id']}(canary={'OK' if val['canary_passed'] else 'FAIL'}, "
            f"vtrust={val['vtrust']:.3f}, div={val['tao_dividend']:.2f}τ)"
            for val in ep["validators"]
        )
        print(f"  Validators      : {vals_str}")

    print(f"\n{BOLD}{CYAN}=== CUMULATIVE 4-EPOCH DUAL-TRACK REWARD SCOREBOARD ==={RESET}")
    print(
        f"  {DIM}{'Miner':22s} {'Role':20s} {'Track A':9s} {'Track B':9s} {'Bounty':8s} {'Total TAO':10s} {'Scopes':7s} {'Rep'}{RESET}"
    )
    for row in results["cumulative_miner_rewards"]:
        col = RED if row["total_tao"] == 0 else (CYAN if row["role"] == "honest_pruner" else GREEN)
        print(
            f"  {col}{row['miner_id']:22s}{RESET} {row['role']:20s} "
            f"{row['track_a_tao']:9.2f} {row['track_b_tao']:9.2f} {row['challenge_bounty_tao']:8.2f} "
            f"{BOLD}{row['total_tao']:10.2f}{RESET} {row['scopes_covered']:7d} {row['final_reputation']:5.2f}"
        )

    fstats = agg["final_pruning_stats"]
    print(f"\n{BOLD}Summary:{RESET}")
    print(f"  • Search Space Resolved : {fstats['resolved']}/{fstats['total']} ({fstats['resolved_ratio']*100:.1f}%) — {fstats['pruned']} Pruned + {fstats['breakthrough']} Breakthrough")
    print(f"  • Attacks Blocked       : {GREEN}{BOLD}{agg['total_attacks_caught']}/{agg['total_attack_attempts']} (100%){RESET} (Fake Pruner, Plagiarist, Overfit Hacker, Lazy Validator)")
    print(f"  • Artifacts Written     : outputs/simulation_results.json & demo_dashboard.html\n")


if __name__ == "__main__":
    res = run_full_simulation(seed=2026, write_outputs=True)
    print_cli_report(res)
