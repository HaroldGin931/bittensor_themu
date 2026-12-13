// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title NeuroPatchRegistry
 * @notice On-chain state registry for the NeuroPatch Proof-of-Useful-Exploration (PoUE)
 *         Bittensor subnet on Bittensor EVM Testnet (Chain ID 945,
 *         RPC: https://test.chain.opentensor.ai).
 * @dev Self-contained with zero external imports for 1-click compilation in Remix, Hardhat, or Foundry.
 */
contract NeuroPatchRegistry {
    enum ScopeStatus {
        UNEXPLORED,
        PRUNED,
        BREAKTHROUGH
    }

    struct ScopeRecord {
        ScopeStatus status;
        address reporter;
        bytes32 commitHash;
        uint256 verifiedGainBps;
        uint256 anchorKlBps;
    }

    /// @notice Maximum tolerated Anchor KL divergence in basis points (450 bps = 0.045 KL).
    uint256 public constant MAX_ANCHOR_KL_BPS = 450;

    address public owner;
    uint256 public currentEpoch;
    uint256 public mainlineVersion;
    bytes32 public mainlineWeightHash;

    mapping(address => bool) public authorizedValidators;
    mapping(bytes32 => ScopeRecord) public pruningMap;
    mapping(uint256 => mapping(address => mapping(bytes32 => bytes32))) public epochCommits;

    error Unauthorized();
    error ZeroAddress();
    error EmptyHash();
    error AnchorKlExceeded(uint256 anchorKlBps, uint256 maxAllowedBps);
    error ScopeAlreadyResolved(bytes32 scopeId);
    error ChallengeRequiresPrunedScope(bytes32 scopeId);

    event ValidatorUpdated(address indexed validator, bool authorized);
    event PatchCommitted(uint256 indexed epoch, bytes32 indexed scopeId, address indexed miner, bytes32 commitHash);
    event ScopePruned(uint256 indexed epoch, bytes32 indexed scopeId, address indexed miner, bytes32 probeDigest);
    event OptimisticChallengeWon(
        uint256 indexed epoch,
        bytes32 indexed scopeId,
        address indexed challenger,
        address overturnedReporter,
        uint256 gainBps
    );
    event MainlineEvolved(
        uint256 indexed newEpoch,
        uint256 indexed newVersion,
        bytes32 indexed scopeId,
        address winner,
        bytes32 newWeightHash,
        uint256 gainBps,
        uint256 anchorKlBps
    );

    modifier onlyOwner() {
        if (msg.sender != owner) revert Unauthorized();
        _;
    }

    modifier onlyValidator() {
        if (msg.sender != owner && !authorizedValidators[msg.sender]) revert Unauthorized();
        _;
    }

    /// @param genesisWeightHash Initial hash of W_0 (defaults to keccak256("neuropatch-v0") if zero).
    constructor(bytes32 genesisWeightHash) {
        owner = msg.sender;
        authorizedValidators[msg.sender] = true;
        currentEpoch = 1;
        mainlineVersion = 0;
        mainlineWeightHash = genesisWeightHash == bytes32(0) ? keccak256("neuropatch-v0") : genesisWeightHash;
    }

    /// @notice Authorize or revoke a subnet validator address.
    function setValidator(address validator, bool authorized) external onlyOwner {
        if (validator == address(0)) revert ZeroAddress();
        authorizedValidators[validator] = authorized;
        emit ValidatorUpdated(validator, authorized);
    }

    /// @notice Commit a blinded patch or probe digest before reveal to prevent plagiarism.
    function commitPatch(bytes32 scopeId, bytes32 commitHash) external {
        if (scopeId == bytes32(0) || commitHash == bytes32(0)) revert EmptyHash();
        epochCommits[currentEpoch][msg.sender][scopeId] = commitHash;
        emit PatchCommitted(currentEpoch, scopeId, msg.sender, commitHash);
    }

    /// @notice Record a verified dead-end SearchScope on the global PruningMap (M_t).
    function recordPrunedScope(bytes32 scopeId, address miner, bytes32 probeDigest) external onlyValidator {
        if (miner == address(0)) revert ZeroAddress();
        if (scopeId == bytes32(0) || probeDigest == bytes32(0)) revert EmptyHash();
        if (pruningMap[scopeId].status != ScopeStatus.UNEXPLORED) revert ScopeAlreadyResolved(scopeId);

        pruningMap[scopeId] = ScopeRecord({
            status: ScopeStatus.PRUNED,
            reporter: miner,
            commitHash: probeDigest,
            verifiedGainBps: 0,
            anchorKlBps: 0
        });
        emit ScopePruned(currentEpoch, scopeId, miner, probeDigest);
    }

    /// @notice Commit a verified breakthrough (or winning Optimistic Challenge) and evolve W_t -> W_{t+1}.
    function commitBreakthroughAndEvolve(
        bytes32 scopeId,
        address miner,
        bytes32 newWeightHash,
        uint256 gainBps,
        uint256 anchorKlBps,
        bool isOptimisticChallenge
    ) external onlyValidator {
        if (miner == address(0)) revert ZeroAddress();
        if (scopeId == bytes32(0) || newWeightHash == bytes32(0)) revert EmptyHash();
        if (anchorKlBps > MAX_ANCHOR_KL_BPS) revert AnchorKlExceeded(anchorKlBps, MAX_ANCHOR_KL_BPS);

        ScopeRecord storage existing = pruningMap[scopeId];
        if (isOptimisticChallenge) {
            if (existing.status != ScopeStatus.PRUNED) revert ChallengeRequiresPrunedScope(scopeId);
            emit OptimisticChallengeWon(currentEpoch, scopeId, miner, existing.reporter, gainBps);
        } else {
            if (existing.status != ScopeStatus.UNEXPLORED) revert ScopeAlreadyResolved(scopeId);
        }

        bytes32 committed = epochCommits[currentEpoch][miner][scopeId];
        pruningMap[scopeId] = ScopeRecord({
            status: ScopeStatus.BREAKTHROUGH,
            reporter: miner,
            commitHash: committed == bytes32(0) ? newWeightHash : committed,
            verifiedGainBps: gainBps,
            anchorKlBps: anchorKlBps
        });

        mainlineWeightHash = newWeightHash;
        mainlineVersion += 1;
        currentEpoch += 1;

        emit MainlineEvolved(currentEpoch, mainlineVersion, scopeId, miner, newWeightHash, gainBps, anchorKlBps);
    }

    /// @notice Read full scope status and metadata for a given SearchScope ID.
    function getScopeRecord(bytes32 scopeId) external view returns (ScopeRecord memory) {
        return pruningMap[scopeId];
    }
}
