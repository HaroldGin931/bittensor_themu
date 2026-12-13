# NeuroPatch — Decentralized Gradient-Free Weight Evolution Subnet (PoI AI Ideathon)

> **Track 1: Build a Subnet** | **Proof of Useful Exploration & Pruning (PoUE)**  
> A Bittensor subnet design + zero-dependency runnable PoC where idle, heterogeneous compute searches finite gradient-free weight-surgery scopes — **verified breakthroughs evolve the canonical model ($W_t \to W_{t+1}$), and verified dead-ends prune the global search space ($\mathcal{M}_t$)**.

---

## Key Documents & Live Demo Artifacts

| Artifact | Purpose |
| :--- | :--- |
| [PROPOSAL.md](./PROPOSAL.md) | Complete 6-module Ideathon Proposal + Glossary Appendix |
| [DECK.md](./DECK.md) | 6-slide Presentation Outline (official template) |
| [deck.html](./deck.html) | Fullscreen standalone 6-slide interactive HTML presentation (`← / →` keys) |
| [demo_dashboard.html](./demo_dashboard.html) | Interactive dark-mode PoC Simulation Dashboard (real run outputs) |
| [PITCH_SCRIPT.md](./PITCH_SCRIPT.md) | 3m30s live pitch script + judge Q&A cheat sheet |
| [run_simulation.py](./run_simulation.py) | One-command runnable 4-Epoch Subnet PoC (pure Python 3.9+, zero `pip install`) |

---

## Why NeuroPatch vs. Existing Decentralized Training Subnets?

1. **Orders-of-Magnitude Lower Compute & Bandwidth**: Forward-pass-only search + KB-scale `WeightPatch` & `SearchScope` submissions instead of multi-GB gradient/checkpoint synchronization.
2. **No Heavy Ecosystem Lock-In, Idle-Compute Friendly**: Modifying weights & running test inference works across architectures (LLMs, ResNet, etc.) and heterogeneous hardware (consumer GPUs, Apple Silicon, edge nodes). Short, stateless Scope jobs do not require 24/7 cluster uptime.
3. **Zero Wasted Exploration (Dual-Track Incentives)**: Inspired by distributed scientific search (Goldbach interval checks, Folding@home), verified negative trials earn from the **45% Exploration & Pruning Pool** and permanently prune dead-end Scopes, while verified positive patches compete for the **55% Breakthrough Pool** and mainline commits.

---

## Quickstart (Zero Dependencies)

```bash
# Run the 4-Epoch Subnet PoC (~2.5s) and regenerate outputs/simulation_results.json + demo_dashboard.html
python3 run_simulation.py

# Run all 9 mechanism & anti-cheating unit tests
python3 -m unittest discover -s tests -v

# Open interactive dashboard & 6-slide deck in browser (macOS)
open demo_dashboard.html
open deck.html
```

---

## Observed PoC Results (`python3 run_simulation.py`)

* **Canonical Model Evolution (`v0 → v4`)**: Accuracy **9.0% → 34.5% → 67.5% → 86.5% → 92.0%**; Truncation Rate **85.0% → 2.0%**; Max Winner Anchor KL **0.00078** (`< 0.045` guardrail).
* **Global Search-Space Pruning (20 Scopes)**: Resolved/pruned **0% → 30% → 60% → 75% → 95%** (5% remaining); dedicated honest pruners earned **22.93 τ** and **13.61 τ**.
* **Adversarial Defense (16/16 Caught — 100%)**:
  * `miner_fake_pruner` (`0.00 τ`): Caught by **Spot-Check Replay** (Ep 1, 2, 4) and overturned by **Optimistic Challenge** in Ep 3 (`+8.12 τ` Challenge Bounty awarded to `miner_rank1_ablator`).
  * `miner_plagiarist` (`0.00 τ`): Caught all 4 epochs by **Commit-Reveal + Subspace Cosine Dedup** (`cos = 1.000 > 0.92`).
  * `miner_overfit_hacker` (`0.00 τ`): Caught all 4 epochs by **Anchor KL Guardrail** (`0.138–0.460 > 0.045`).
  * `validator_lazy`: Caught all 4 epochs by **Canary Poison Trap** (`vtrust` slashed to `0.076–0.121`, dividends `0.03–0.07 τ` vs `7.85–10.11 τ` honest).

---

## Repository Structure

```text
.
├── PROPOSAL.md                 # 6-module Ideathon Proposal + Glossary Appendix
├── DECK.md                     # 6-slide presentation text
├── deck.html                   # Standalone interactive 6-slide HTML pitch deck
├── PITCH_SCRIPT.md             # 3m30s live pitch script & judge Q&A
├── demo_dashboard.html         # Generated interactive PoC visualization dashboard
├── run_simulation.py           # Main 4-epoch Subnet simulation entrypoint
├── neuropatch/
│   ├── linalg.py               # Pure-Python linear algebra, SVD, Rank-1 ortho, KL
│   ├── model.py                # 6-layer Hybrid Gated-Decay + MLP network & datasets
│   ├── protocol.py             # PruningMap, SearchScope, ProbeTrace, WeightPatch, Commit-Reveal
│   ├── miners.py               # 5 Breakthrough + 2 Pruner + 3 Adversarial miners
│   ├── validator.py            # Sandbox verifier, Spot-Check, Optimistic Challenge, Yuma Consensus
│   └── dashboard.py            # Self-contained HTML dashboard builder
├── tests/
│   └── test_mechanisms.py      # 9 unit tests verifying all incentive & defense properties
└── outputs/
    └── simulation_results.json # Full machine-readable 4-epoch ledger
```
