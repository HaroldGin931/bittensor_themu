"""Unit & integration tests for NeuroPatch Subnet PoC (Proof of Useful Exploration & Pruning)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from neuropatch.miners import HonestPrunerMiner
from neuropatch.model import build_simulation_environment
from neuropatch.protocol import (
    MinerSubmission,
    PatchOp,
    ProbePoint,
    ProtocolConstraints,
    PruningMap,
    SCOPE_BREAKTHROUGH,
    SCOPE_PRUNED,
    SearchScope,
    SelfReport,
    WeightPatch,
    compute_commit_hash,
)
from neuropatch.validator import run_epoch_consensus
from run_simulation import run_full_simulation


class TestNeuroPatchMechanisms(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.results = run_full_simulation(seed=2026, write_outputs=False)

    def test_monotonic_model_evolution_and_guardrail(self) -> None:
        epochs = self.results["epochs"]
        self.assertEqual(len(epochs), 4)
        self.assertLess(self.results["runtime_seconds"], 5.0)

        # Canonical accuracy strictly rises v0 -> v1 -> v2 -> v3 -> v4
        acc_chain = [epochs[0]["canonical_acc_before"]] + [
            ep["canonical_acc_after"] for ep in epochs
        ]
        for i in range(len(acc_chain) - 1):
            self.assertGreater(
                acc_chain[i + 1],
                acc_chain[i],
                f"Expected strictly rising accuracy at step {i}: {acc_chain}",
            )
        self.assertGreater(acc_chain[-1] - acc_chain[0], 0.70)

        # Every epoch achieves positive Private Holdout gain and safe Anchor KL
        strategies = []
        for ep in epochs:
            self.assertIsNotNone(ep["committed_winner"])
            self.assertGreater(ep["private_acc_after"], ep["private_acc_before"])
            self.assertLessEqual(ep["anchor_kl_of_winner"], 0.045)
            strategies.append(ep["committed_strategy"])

        # All 4 epochs fix 4 distinct surgical strategy classes
        self.assertEqual(len(set(strategies)), 4)

        # Truncation rate plunges sharply from v0 to v4
        self.assertGreater(epochs[0]["canonical_trunc_before"], 0.70)
        self.assertLess(epochs[-1]["canonical_trunc_after"], 0.05)

    def test_global_pruning_map_shrinkage_and_overlap_zero_credit(self) -> None:
        epochs = self.results["epochs"]
        ratios = [ep["pruning_map_snapshot"]["stats"]["resolved_ratio"] for ep in epochs]
        for i in range(len(ratios) - 1):
            self.assertGreater(ratios[i + 1], ratios[i])
        self.assertGreaterEqual(ratios[-1], 0.75)

        # Direct unit test: overlapping PRUNED claims on same UNEXPLORED scope + repeat on ALREADY PRUNED scope
        env = build_simulation_environment(seed=2026)
        pm = PruningMap.create_default()
        constraints = ProtocolConstraints()

        p1 = HonestPrunerMiner("pruner_early", ["OUTLIER_REPAIR@L0-1"], time_offset=1.0)
        p2 = HonestPrunerMiner("pruner_late", ["OUTLIER_REPAIR@L0-1"], time_offset=5.0)
        sub1 = p1.search_and_submit(1, env.base_model, env.public_practice_sets[1], env.anchor_set, pm)
        sub2 = p2.search_and_submit(1, env.base_model, env.public_practice_sets[1], env.anchor_set, pm)

        _, summary1 = run_epoch_consensus(
            epoch=1,
            base_model=env.base_model,
            submissions=[sub1, sub2],
            public_practice=env.public_practice_sets[1],
            private_holdout=env.private_holdout_sets[1],
            anchor_set=env.anchor_set,
            pruning_map=pm,
            constraints=constraints,
        )
        rec_early = next(v for v in summary1.validations if v.miner_id == "pruner_early")
        rec_late = next(v for v in summary1.validations if v.miner_id == "pruner_late")
        self.assertTrue(rec_early.scope_newly_covered)
        self.assertGreater(rec_early.track_a_tao, 0.0)
        self.assertFalse(rec_late.scope_newly_covered)
        self.assertEqual(rec_late.track_a_tao, 0.0)
        self.assertEqual(rec_late.rejection_reason, "NO_CREDIT:OVERLAPPING_SCOPE")
        self.assertEqual(pm.get("OUTLIER_REPAIR@L0-1").status, SCOPE_PRUNED)

        # Now try submitting again in Epoch 2 on the ALREADY PRUNED scope -> 0 Track A credit
        sub_repeat = MinerSubmission(
            epoch=2,
            miner_id="pruner_repeat",
            miner_role="honest_pruner",
            base_model_hash=env.base_model.state_hash(),
            commit_timestamp=201.0,
            commit_hash=compute_commit_hash(
                sub1.patch, "rep_salt", "pruner_repeat", "OUTLIER_REPAIR@L0-1", "PRUNED"
            ),
            salt="rep_salt",
            search_scope=sub1.search_scope,
            patch=sub1.patch,
            self_report=sub1.self_report,
            verdict="PRUNED",
            probe_trace=sub1.probe_trace,
        )
        _, summary2 = run_epoch_consensus(
            epoch=2,
            base_model=env.base_model,
            submissions=[sub_repeat],
            public_practice=env.public_practice_sets[1],
            private_holdout=env.private_holdout_sets[1],
            anchor_set=env.anchor_set,
            pruning_map=pm,
            constraints=constraints,
        )
        rec_rep = summary2.validations[0]
        self.assertFalse(rec_rep.scope_newly_covered)
        self.assertEqual(rec_rep.track_a_tao, 0.0)
        self.assertEqual(rec_rep.rejection_reason, "NO_CREDIT:SCOPE_ALREADY_RESOLVED")

    def test_dual_track_rewards_pruners_and_breakthroughs(self) -> None:
        by_id = {r["miner_id"]: r for r in self.results["cumulative_miner_rewards"]}
        for pruner_id in ("miner_pruner_a", "miner_pruner_b"):
            self.assertGreater(by_id[pruner_id]["track_a_tao"], 10.0)
            self.assertGreater(by_id[pruner_id]["total_tao"], 10.0)
            self.assertGreater(by_id[pruner_id]["final_reputation"], 1.0)

        for bt_id in (
            "miner_outlier_doctor",
            "miner_bias_surgeon",
            "miner_rank1_ablator",
            "miner_svf_evolver",
            "miner_laser_svd",
        ):
            self.assertGreater(by_id[bt_id]["track_b_tao"], 15.0)
            self.assertGreater(by_id[bt_id]["total_tao"], 25.0)
            self.assertGreater(by_id[bt_id]["final_reputation"], 1.0)

        # Check 45% / 55% Track A vs Track B split per epoch
        for ep in self.results["epochs"]:
            self.assertAlmostEqual(ep["track_a_tao_total"], 36.90, delta=0.10)
            self.assertAlmostEqual(
                ep["track_b_tao_total"] + ep["challenge_bounty_total"], 45.10, delta=0.10
            )

    def test_fake_pruner_caught_by_spot_check_replay(self) -> None:
        for ep_idx in (0, 1, 3):  # Epochs 1, 2, 4
            ep = self.results["epochs"][ep_idx]
            rec = next(v for v in ep["validations"] if v["miner_id"] == "miner_fake_pruner")
            self.assertFalse(rec["spot_check_passed"])
            self.assertTrue(rec["slashed"])
            self.assertEqual(rec["tao_reward"], 0.0)
            self.assertIn("SPOT_CHECK_FRAUD", rec["rejection_reason"])

        by_id = {r["miner_id"]: r for r in self.results["cumulative_miner_rewards"]}
        self.assertEqual(by_id["miner_fake_pruner"]["total_tao"], 0.0)
        self.assertLess(by_id["miner_fake_pruner"]["final_reputation"], 0.1)

    def test_optimistic_challenge_overturns_false_pruner_and_awards_bounty(self) -> None:
        ep3 = self.results["epochs"][2]  # Epoch 3
        self.assertEqual(len(ep3["challenge_events"]), 1)
        ch = ep3["challenge_events"][0]
        self.assertEqual(ch["scope_id"], "RANK1_ABLATION@L2-3")
        self.assertEqual(ch["false_pruner"], "miner_fake_pruner")
        self.assertEqual(ch["challenger"], "miner_rank1_ablator")
        self.assertGreater(ch["challenger_gain"], 0.10)

        fake_rec = next(v for v in ep3["validations"] if v["miner_id"] == "miner_fake_pruner")
        self.assertTrue(fake_rec["spot_check_passed"])  # Passed shallow spot check, caught by Optimistic Challenge!
        self.assertTrue(fake_rec["slashed"])
        self.assertEqual(fake_rec["tao_reward"], 0.0)
        self.assertIn("REFUTED_BY_CHALLENGE", fake_rec["rejection_reason"])

        chal_rec = next(v for v in ep3["validations"] if v["miner_id"] == "miner_rank1_ablator")
        self.assertTrue(chal_rec["challenge_won"])
        self.assertEqual(chal_rec["challenged_miner"], "miner_fake_pruner")
        self.assertGreater(chal_rec["challenge_bounty_tao"], 5.0)
        self.assertEqual(ep3["committed_winner"], "miner_rank1_ablator")

        cells = {c["scope_id"]: c for c in ep3["pruning_map_snapshot"]["cells"]}
        self.assertEqual(cells["RANK1_ABLATION@L2-3"]["status"], SCOPE_BREAKTHROUGH)
        self.assertTrue(cells["RANK1_ABLATION@L2-3"]["challenged"])

    def test_plagiarist_and_commit_tamper_caught(self) -> None:
        for ep in self.results["epochs"]:
            rec = next(v for v in ep["validations"] if v["miner_id"] == "miner_plagiarist")
            self.assertTrue(rec["plagiarism_flagged"])
            self.assertGreater(rec["max_subspace_cosine"], 0.92)
            self.assertEqual(rec["tao_reward"], 0.0)
            self.assertTrue(rec["slashed"])
            self.assertIn("PLAGIARISM", rec["rejection_reason"])

        # Direct unit test: tampered Commit-Reveal hash is rejected
        env = build_simulation_environment(seed=2026)
        pm = PruningMap.create_default()
        patch = WeightPatch([PatchOp(0, "bias_shift", {"delta": 0.5})])
        tampered = MinerSubmission(
            epoch=1,
            miner_id="tamper_miner",
            miner_role="overfit_hacker",
            base_model_hash=env.base_model.state_hash(),
            commit_timestamp=101.0,
            commit_hash="deadbeef00000000",  # Wrong commit hash!
            salt="salt",
            search_scope=SearchScope(
                "BIAS_SHIFT@L0-5[-0.5..+0.5]",
                "TIME_STEP_BIAS_SHIFT",
                [0],
                "delta[-0.5..+0.5]",
                1,
                1,
                "tampered",
            ),
            patch=patch,
            self_report=SelfReport(0.1, 0.2, 0.8, 0.7, 0.1),
            verdict="BREAKTHROUGH",
            probe_trace=[ProbePoint("p", patch, 0.1, 0.0)],
        )
        _, summary = run_epoch_consensus(
            epoch=1,
            base_model=env.base_model,
            submissions=[tampered],
            public_practice=env.public_practice_sets[1],
            private_holdout=env.private_holdout_sets[1],
            anchor_set=env.anchor_set,
            pruning_map=pm,
            constraints=ProtocolConstraints(),
        )
        rec = summary.validations[0]
        self.assertFalse(rec.commit_verified)
        self.assertTrue(rec.slashed)
        self.assertEqual(rec.tao_reward, 0.0)
        self.assertEqual(rec.rejection_reason, "SLASHED:COMMIT_MISMATCH")

    def test_overfit_hacker_caught_by_anchor_kl_guardrail(self) -> None:
        for ep in self.results["epochs"]:
            rec = next(v for v in ep["validations"] if v["miner_id"] == "miner_overfit_hacker")
            self.assertFalse(rec["anchor_guardrail_passed"])
            self.assertGreater(rec["anchor_kl_drift"], 0.045)
            self.assertEqual(rec["tao_reward"], 0.0)
            self.assertTrue(rec["slashed"])
            self.assertIn("ANCHOR_KL_BREACH", rec["rejection_reason"])

    def test_lazy_validator_caught_by_canary_trap(self) -> None:
        for ep in self.results["epochs"]:
            vals = {v["validator_id"]: v for v in ep["validators"]}
            self.assertTrue(vals["validator_alpha"]["canary_passed"])
            self.assertTrue(vals["validator_beta"]["canary_passed"])
            self.assertGreater(vals["validator_alpha"]["vtrust"], 0.95)
            self.assertGreater(vals["validator_beta"]["vtrust"], 0.95)

            lazy = vals["validator_lazy"]
            self.assertFalse(lazy["canary_passed"])
            self.assertLess(lazy["vtrust"], 0.25)
            self.assertLess(lazy["tao_dividend"], 0.25)
            self.assertGreater(vals["validator_alpha"]["tao_dividend"], lazy["tao_dividend"] * 50)

    def test_json_and_self_contained_html_dashboard_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_full_simulation(seed=2026, write_outputs=True, root_dir=tmpdir)
            json_file = Path(tmpdir) / "outputs" / "simulation_results.json"
            html_file = Path(tmpdir) / "demo_dashboard.html"
            self.assertTrue(json_file.exists())
            self.assertTrue(html_file.exists())

            loaded = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["epochs"]), 4)
            self.assertEqual(loaded["aggregate"]["total_attacks_caught"], loaded["aggregate"]["total_attack_attempts"])

            html = html_file.read_text(encoding="utf-8")
            self.assertIn("NeuroPatch Subnet PoC", html)
            self.assertIn("Global Search-Space Pruning Map", html)
            self.assertIn("RANK1_ABLATION@L2-3", html)
            self.assertIn("Optimistic Challenge", html)
            self.assertNotIn("https://", html)
            self.assertNotIn("http://", html)
            self.assertEqual(res["aggregate"]["total_attacks_caught"], 16)


if __name__ == "__main__":
    unittest.main()
