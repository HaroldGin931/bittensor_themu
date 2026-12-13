#!/usr/bin/env bash
# ==============================================================================
# NeuroPatch — Bittensor Testnet Subnet Deployment Script (btcli)
# ==============================================================================
# Targets the official Bittensor Testnet:
#   - Network flag : --subtensor.network test
#   - WebSocket RPC: wss://test.finney.opentensor.ai:443
#
# Safe by default: runs in DRY_RUN=1 mode (prints exact commands without
# creating wallets or submitting transactions). Pass --execute or DRY_RUN=0
# to run live commands once your coldkey is funded with Testnet TAO.
#
# Usage:
#   ./deploy/deploy_testnet_subnet.sh                    # Dry-run preview
#   DRY_RUN=0 ./deploy/deploy_testnet_subnet.sh          # Live execution
#   ./deploy/deploy_testnet_subnet.sh --execute          # Live execution
#   WALLET_NAME=my_owner NETUID=42 ./deploy/deploy_testnet_subnet.sh --execute
#
# Environment variable overrides:
#   WALLET_NAME       Owner coldkey name           (default: neuropatch_owner)
#   MINER_HOTKEY      Miner hotkey name            (default: neuropatch_miner)
#   VALIDATOR_HOTKEY  Validator hotkey name        (default: neuropatch_validator)
#   NETWORK           Subtensor network            (default: test)
#   CHAIN_ENDPOINT    Subtensor WebSocket endpoint (default: wss://test.finney.opentensor.ai:443)
#   NETUID            Existing Testnet NetUID to register hotkeys on (optional)
#   DRY_RUN           1 = print only, 0 = execute  (default: 1)
# ==============================================================================

set -euo pipefail

WALLET_NAME="${WALLET_NAME:-neuropatch_owner}"
MINER_HOTKEY="${MINER_HOTKEY:-neuropatch_miner}"
VALIDATOR_HOTKEY="${VALIDATOR_HOTKEY:-neuropatch_validator}"
NETWORK="${NETWORK:-test}"
CHAIN_ENDPOINT="${CHAIN_ENDPOINT:-wss://test.finney.opentensor.ai:443}"
NETUID="${NETUID:-}"
DRY_RUN="${DRY_RUN:-1}"

for arg in "$@"; do
  case "$arg" in
    --execute)
      DRY_RUN=0
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      sed -n '2,28p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --dry-run, --execute, or --help)" >&2
      exit 1
      ;;
  esac
done

run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "0" ]]; then
    "$@"
  fi
}

echo "=================================================================="
echo " NeuroPatch Bittensor Testnet Deployment"
echo "------------------------------------------------------------------"
echo " Mode            : $([[ "$DRY_RUN" == "0" ]] && echo "LIVE EXECUTION" || echo "DRY-RUN (set DRY_RUN=0 or pass --execute to run)")"
echo " Network         : ${NETWORK} (${CHAIN_ENDPOINT})"
echo " Wallet Coldkey  : ${WALLET_NAME}"
echo " Miner Hotkey    : ${MINER_HOTKEY}"
echo " Validator Hotkey: ${VALIDATOR_HOTKEY}"
echo " Target NetUID   : ${NETUID:-<assigned by subnet create>}"
echo "=================================================================="
echo ""

echo "[1/6] Install bittensor-cli (btcli)"
if command -v btcli >/dev/null 2>&1; then
  echo "  -> btcli already installed: $(btcli --version 2>/dev/null || echo 'found in PATH')"
elif command -v uv >/dev/null 2>&1; then
  run_cmd uv tool install bittensor-cli
else
  run_cmd pip install bittensor-cli
fi
echo ""

echo "[2/6] Create owner coldkey, miner hotkey, and validator hotkey"
run_cmd btcli wallet new_coldkey --wallet.name "$WALLET_NAME"
run_cmd btcli wallet new_hotkey --wallet.name "$WALLET_NAME" --wallet.hotkey "$MINER_HOTKEY"
run_cmd btcli wallet new_hotkey --wallet.name "$WALLET_NAME" --wallet.hotkey "$VALIDATOR_HOTKEY"
echo ""

echo "[3/6] Check Testnet TAO balance"
echo "  Note: https://faucet.bittensor.com/ currently returns HTTP 404."
echo "  Acquire Testnet TAO via Bittensor Discord community faucets, Taostats Testnet tools,"
echo "  or local pow-faucet before registering a subnet."
run_cmd btcli wallet balance --wallet.name "$WALLET_NAME" --subtensor.network "$NETWORK"
echo ""

echo "[4/6] Register NeuroPatch subnet on Bittensor Testnet"
if [[ -z "$NETUID" ]]; then
  run_cmd btcli subnet create --wallet.name "$WALLET_NAME" --subtensor.network "$NETWORK"
  echo "  -> Record the newly assigned <NETUID> and export NETUID=<NETUID> before step 5 if running live."
else
  echo "  -> Using pre-specified NETUID=${NETUID} (skipping subnet create)."
fi
echo ""

TARGET_NETUID="${NETUID:-<NETUID>}"
echo "[5/6] Register miner & validator hotkeys on NetUID ${TARGET_NETUID}"
if [[ "$DRY_RUN" == "0" && -z "$NETUID" ]]; then
  read -r -p "Enter the newly created Testnet NETUID to register hotkeys: " NETUID
  TARGET_NETUID="$NETUID"
fi
run_cmd btcli subnet register --netuid "$TARGET_NETUID" --wallet.name "$WALLET_NAME" --wallet.hotkey "$MINER_HOTKEY" --subtensor.network "$NETWORK"
run_cmd btcli subnet register --netuid "$TARGET_NETUID" --wallet.name "$WALLET_NAME" --wallet.hotkey "$VALIDATOR_HOTKEY" --subtensor.network "$NETWORK"
echo ""

echo "[6/6] Verify Testnet subnet status"
run_cmd btcli subnet list --subtensor.network "$NETWORK"
if [[ "$TARGET_NETUID" != "<NETUID>" ]]; then
  run_cmd btcli subnet metagraph --netuid "$TARGET_NETUID" --subtensor.network "$NETWORK"
fi
echo ""
echo "Done. Update the Testnet Deployment Status table in README.md with your live NetUID and tx hashes."
