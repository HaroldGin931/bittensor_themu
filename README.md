# NeuroPatch — Decentralized Gradient-Free Weight Evolution Subnet (PoI AI Ideathon)

> **Track 1: Build a Subnet** | **Proof of Useful Exploration & Pruning (PoUE)**  
> A Bittensor subnet design + zero-dependency runnable PoC where idle, heterogeneous compute searches finite gradient-free weight-surgery scopes — **verified breakthroughs evolve the canonical model ($W_t \to W_{t+1}$), and verified dead-ends prune the global search space ($\mathcal{M}_t$)**.

---

## Key Documents & Live Demo Artifacts

| Artifact | Purpose |
| :--- | :--- |
| [PROPOSAL.md](./PROPOSAL.md) | Complete 6-module Ideathon Proposal + Glossary Appendix |
| [DECK.md](./DECK.md) | 7-slide Presentation Outline (with Mermaid Flowchart & Glossary Appendix) |
| [deck.html](./deck.html) | Standalone 7-slide static HTML Deck (Slide / Scroll / 16:9 PDF export; deployed via GitHub Pages) |
| Live GitHub Pages Deck | `https://haroldgin931.github.io/bittensor_themu/` (auto-deployed from `deck.html` via `.github/workflows/pages.yml`) |
| [demo_dashboard.html](./demo_dashboard.html) | Interactive dark-mode PoC Simulation Dashboard (real run outputs) |
| [PITCH_SCRIPT.md](./PITCH_SCRIPT.md) | 3m30s live pitch script + judge Q&A cheat sheet |
| [run_simulation.py](./run_simulation.py) | One-command runnable 4-Epoch Subnet PoC (pure Python 3.9+, zero `pip install`) |
| [contracts/NeuroPatchRegistry.sol](./contracts/NeuroPatchRegistry.sol) | Self-contained Solidity `^0.8.24` on-chain PoUE & PruningMap registry (Bittensor EVM Testnet, Chain ID 945) |
| [deploy/deploy_testnet_subnet.sh](./deploy/deploy_testnet_subnet.sh) | End-to-end Bittensor Testnet (`--subtensor.network test`) subnet deployment script via `btcli` |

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

## Bittensor Testnet Deployment Guide & On-Chain Info

NeuroPatch is designed to deploy natively on **Bittensor Testnet (Subtensor)** via `btcli` and/or anchor its `PruningMap` & canonical model hash (`W_t -> W_{t+1}`) on **Bittensor EVM Testnet (Chain ID 945)** via [`contracts/NeuroPatchRegistry.sol`](./contracts/NeuroPatchRegistry.sol).

### Testnet Network Parameters

| Parameter | Value |
| :--- | :--- |
| **Native Subtensor Testnet Endpoint** | `wss://test.finney.opentensor.ai:443` (`--subtensor.network test`) |
| **Bittensor EVM Testnet RPC** | `https://test.chain.opentensor.ai` |
| **EVM Chain ID** | `945` (`0x3b1`) |
| **Currency Symbol** | `TAO` |
| **EVM Testnet Explorer** | `https://evm-testscan.dev.opentensor.ai` |

### Option A: Deploy Native Bittensor Testnet Subnet (`btcli`)

Use the included [`./deploy/deploy_testnet_subnet.sh`](./deploy/deploy_testnet_subnet.sh) script (defaults to safe `DRY_RUN=1` preview mode; pass `--execute` or `DRY_RUN=0` to run live):

```bash
# Preview every exact btcli command (safe dry-run)
./deploy/deploy_testnet_subnet.sh

# Execute live against Bittensor Testnet (--subtensor.network test)
WALLET_NAME=neuropatch_owner NETWORK=test ./deploy/deploy_testnet_subnet.sh --execute
```

Step-by-step equivalent commands:

```bash
# 1. Install bittensor-cli
uv tool install bittensor-cli          # or: pip install bittensor-cli

# 2. Create owner coldkey + miner & validator hotkeys
btcli wallet new_coldkey --wallet.name neuropatch_owner
btcli wallet new_hotkey  --wallet.name neuropatch_owner --wallet.hotkey neuropatch_miner
btcli wallet new_hotkey  --wallet.name neuropatch_owner --wallet.hotkey neuropatch_validator

# 3. Check Testnet TAO balance
btcli wallet balance --wallet.name neuropatch_owner --subtensor.network test

# 4. Register NeuroPatch subnet on Bittensor Testnet
btcli subnet create --wallet.name neuropatch_owner --subtensor.network test

# 5. Register miner & validator hotkeys on the assigned <NETUID>
btcli subnet register --netuid <NETUID> --wallet.name neuropatch_owner --wallet.hotkey neuropatch_miner --subtensor.network test
btcli subnet register --netuid <NETUID> --wallet.name neuropatch_owner --wallet.hotkey neuropatch_validator --subtensor.network test

# 6. Verify subnet status on-chain
btcli subnet list --subtensor.network test
```

> **Acquiring Testnet TAO**: At submission time, the legacy web faucet (`https://faucet.bittensor.com/`) returns **HTTP 404**. Fund your Testnet coldkey using the official Bittensor Discord community Testnet faucet channels, Taostats Testnet resources, or by running a local `pow-faucet` / local subtensor node before executing `btcli subnet create`.

### Option B: Deploy `NeuroPatchRegistry.sol` on Bittensor EVM Testnet (Chain ID 945)

[`contracts/NeuroPatchRegistry.sol`](./contracts/NeuroPatchRegistry.sol) is a self-contained Solidity `^0.8.24` contract with **zero external imports** (no OpenZeppelin dependency) implementing `currentEpoch`, `mainlineVersion`, `mainlineWeightHash`, `pruningMap`, `commitPatch`, `recordPrunedScope`, and `commitBreakthroughAndEvolve` (including `OptimisticChallengeWon` overturning a previously `PRUNED` scope).

#### 1-Minute Deployment via Remix IDE

1. **Add Bittensor EVM Testnet to MetaMask**:
   * **Network Name**: `Bittensor EVM Testnet`
   * **RPC URL**: `https://test.chain.opentensor.ai`
   * **Chain ID**: `945`
   * **Currency Symbol**: `TAO`
   * **Block Explorer URL**: `https://evm-testscan.dev.opentensor.ai`
2. Open [Remix IDE](https://remix.ethereum.org/), create `NeuroPatchRegistry.sol`, and paste [`./contracts/NeuroPatchRegistry.sol`](./contracts/NeuroPatchRegistry.sol).
3. In **Solidity Compiler**, select compiler version **`0.8.24`** and click **Compile NeuroPatchRegistry.sol**.
4. In **Deploy & Run Transactions**, select **Environment → Injected Provider - MetaMask** (connected to Chain ID `945`), pass a `bytes32` genesis weight hash (or `0x0000000000000000000000000000000000000000000000000000000000000000` to use the built-in `keccak256("neuropatch-v0")` default), and click **Deploy**.

#### Alternative: Deployment via Hardhat

Configure a custom network in `hardhat.config.ts` pointing to `url: "https://test.chain.opentensor.ai"` and `chainId: 945` with a funded Testnet EVM private key, place `contracts/NeuroPatchRegistry.sol` in `contracts/`, compile with Solidity `0.8.24`, and deploy with `npx hardhat run scripts/deploy.ts --network bittensorTestnet`.

### Testnet Deployment Status & Addresses

> **Status**: `Pending Testnet TAO Faucet (faucet.bittensor.com returned HTTP 404 at submission time)`  
> No synthetic or unverified on-chain identifiers are listed below; fields will be populated immediately upon receiving Testnet TAO and broadcasting live transactions.

| Field | Value |
| :--- | :--- |
| **Deployment Status** | Pending Testnet TAO Faucet (`faucet.bittensor.com` returned HTTP 404 at submission time) |
| **Testnet EVM Deployer Wallet (Chain ID 945)** | `0x9Fb86aB07396e81f793D762B045a60d9D46cDEA8` (fresh test wallet generated locally; private key kept in `.gitignore`d `.env.testnet`) |
| **Testnet Subnet NetUID** | `TBD (pending btcli subnet create --subtensor.network test)` |
| **NeuroPatchRegistry Contract Address** | `TBD (pending Bittensor EVM Testnet Chain ID 945 deploy)` |
| **Deploy Tx Hash** | `TBD` |
| **Explorer Link** | `https://evm-testscan.dev.opentensor.ai` (address link TBD after deploy) |

---

## Repository Structure

```text
.
├── .github/workflows/pages.yml # Auto-publishes deck.html & demo_dashboard.html to GitHub Pages
├── PROPOSAL.md                 # 6-module Ideathon Proposal + Glossary Appendix
├── DECK.md                     # 7-slide presentation text (with Flowchart & Glossary Appendix)
├── deck.html                   # Standalone 7-slide static HTML pitch deck (source for GitHub Pages)
├── PITCH_SCRIPT.md             # 3m30s live pitch script & judge Q&A
├── demo_dashboard.html         # Generated interactive PoC visualization dashboard
├── run_simulation.py           # Main 4-epoch Subnet simulation entrypoint
├── contracts/
│   └── NeuroPatchRegistry.sol  # Self-contained Solidity ^0.8.24 PoUE & PruningMap contract (Chain ID 945)
├── deploy/
│   └── deploy_testnet_subnet.sh # Executable btcli Bittensor Testnet subnet deployment script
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
