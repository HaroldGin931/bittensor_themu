"""Hybrid Linear-Attention (Gated Decay) + MLP model & benchmark datasets for NeuroPatch.

Models the exact structural defects studied in arXiv:2611.21885 & gradient-free surgery:
  1. Corrupted outlier rows in a deep MLP down_proj (Layer 4) -> Outlier Row Repair
  2. Depressed linear-attention time-step decay biases (Layers 0..5) -> Time-Step Bias Shift
  3. Systematic nuisance/repetition-loop rank-1 direction (Layers 2..3) -> Rank-1 Contrastive Ablation
  4. Orthogonal rank-4 spectral tail noise in MLP matrices (Layers 1 & 5) -> LASER SVD / SVF Reweighting
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .linalg import (
    Matrix,
    Vector,
    clone_mat,
    dot,
    eye,
    flatten_mats,
    kl_divergence,
    mat_add,
    mat_sub,
    mat_vec,
    normalize,
    outer,
    rank1_orthogonal_project,
    reconstruct_from_svd,
    sigmoid,
    softmax,
    tanh_vec,
    truncated_svd,
    vec_add,
    vec_norm,
)
from .protocol import WeightPatch


@dataclass
class Sample:
    steps: List[Vector]  # Length T sequence of d-dim vectors (T=6 for reasoning, T=1 for anchor)
    label: int
    is_anchor: bool = False


@dataclass
class EvalMetrics:
    accuracy: float
    truncation_rate: float
    avg_anchor_kl: float = 0.0


class HybridLayer:
    """Single hybrid Gated-Decay Linear-Attention + Residual MLP down_proj layer."""

    def __init__(self, decay_bias: Vector, w_down: Matrix) -> None:
        self.decay_bias = decay_bias[:]
        self.w_down = clone_mat(w_down)

    def clone(self) -> "HybridLayer":
        return HybridLayer(self.decay_bias, self.w_down)


class HybridReasonerModel:
    """Compact 6-layer hybrid neural network supporting real deterministic weight surgery."""

    def __init__(
        self,
        dim: int,
        num_layers: int,
        num_classes: int,
        layers: List[HybridLayer],
        w_head: Matrix,
        nuisance_direction: Optional[Vector] = None,
        version_tag: str = "v0",
    ) -> None:
        self.dim = dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.layers = [layer.clone() for layer in layers]
        self.w_head = clone_mat(w_head)
        self.nuisance_direction = nuisance_direction[:] if nuisance_direction else None
        self.version_tag = version_tag

    def clone(self, version_tag: Optional[str] = None) -> "HybridReasonerModel":
        return HybridReasonerModel(
            dim=self.dim,
            num_layers=self.num_layers,
            num_classes=self.num_classes,
            layers=self.layers,
            w_head=self.w_head,
            nuisance_direction=self.nuisance_direction,
            version_tag=version_tag or self.version_tag,
        )

    def state_hash(self) -> str:
        payload = {
            "layers": [
                {
                    "b": [round(x, 6) for x in layer.decay_bias],
                    "w": [[round(v, 6) for v in row] for row in layer.w_down],
                }
                for layer in self.layers
            ],
            "head": [[round(v, 6) for v in row] for row in self.w_head],
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def total_weight_norm(self) -> float:
        sq = 0.0
        for layer in self.layers:
            sq += sum((0.1 * x) ** 2 for x in layer.decay_bias)
            sq += sum(v * v for row in layer.w_down for v in row)
        return math.sqrt(sq)

    def forward_with_trace(
        self, sample: Sample
    ) -> Tuple[Vector, List[Vector], bool]:
        """Run forward pass and return (logits, per-layer hidden states, truncated_flag)."""
        d = self.dim
        h = [0.0] * d
        if sample.is_anchor:
            # Anchor tasks are single-step general capability queries (orthogonal dims 8..11)
            h = sample.steps[0][:]
        else:
            # Multi-step reasoning: premise at step 0 must survive recurrent memory decay
            avg_bias = [
                sum(layer.decay_bias[j] for layer in self.layers) / self.num_layers
                for j in range(d)
            ]
            gate = [sigmoid(b) for b in avg_bias]
            for t, step_vec in enumerate(sample.steps):
                if t == 0:
                    h = step_vec[:]
                else:
                    h = [gate[j] * h[j] + (1.0 - 0.58 * gate[j]) * step_vec[j] for j in range(d)]

        hidden_states: List[Vector] = []
        truncated = False

        # Detect premature memory collapse after recurrent accumulation
        if not sample.is_anchor:
            pair_energies = [
                0.5 * abs(h[2 * c] + h[2 * c + 1]) for c in range(self.num_classes)
            ]
            if max(pair_energies) < 0.42:
                truncated = True

        # Residual MLP down_proj stack across 6 layers
        for layer in self.layers:
            mlp_out = mat_vec(layer.w_down, tanh_vec(h))
            h = [0.74 * h_j + 0.26 * m_j for h_j, m_j in zip(h, mlp_out)]
            hidden_states.append(h[:])
            if not sample.is_anchor and vec_norm(h) > 3.45:
                # Runaway activation norm (e.g., Layer 4 corrupted outlier rows)
                truncated = True

        # Detect repetition-loop collapse along systematic nuisance direction
        if not sample.is_anchor and self.nuisance_direction is not None:
            loop_proj = abs(dot(h, self.nuisance_direction))
            if loop_proj > 1.28:
                truncated = True

        logits = mat_vec(self.w_head, h)
        if truncated and not sample.is_anchor:
            logits = [0.05 * x for x in logits]
        return logits, hidden_states, truncated

    def evaluate_reasoning(self, dataset: List[Sample]) -> EvalMetrics:
        correct = 0
        truncated_count = 0
        for sample in dataset:
            logits, _, truncated = self.forward_with_trace(sample)
            if truncated:
                truncated_count += 1
            pred = max(range(self.num_classes), key=lambda c: logits[c])
            if not truncated and pred == sample.label:
                correct += 1
        n = max(1, len(dataset))
        return EvalMetrics(
            accuracy=correct / n,
            truncation_rate=truncated_count / n,
        )

    def anchor_distributions(self, anchor_set: List[Sample]) -> List[Vector]:
        dists: List[Vector] = []
        for sample in anchor_set:
            logits, _, _ = self.forward_with_trace(sample)
            dists.append(softmax(logits))
        return dists


def apply_patch(base_model: HybridReasonerModel, patch: WeightPatch) -> HybridReasonerModel:
    """Deterministically apply a compact WeightPatch in memory (zero gradients)."""
    patched = base_model.clone()
    for op in patch.ops:
        layer = patched.layers[op.layer_idx]
        if op.op_type == "bias_shift":
            delta = float(op.params["delta"])
            layer.decay_bias = [b + delta for b in layer.decay_bias]

        elif op.op_type == "outlier_row_replace":
            row_indices: List[int] = op.params["row_indices"]
            target_scale: float = float(op.params["target_scale"])
            for r in row_indices:
                new_row = [0.0] * patched.dim
                new_row[r] = target_scale
                layer.w_down[r] = new_row

        elif op.op_type == "rank1_ortho":
            u_vec: Vector = op.params["u_vector"]
            alpha: float = float(op.params["alpha"])
            layer.w_down = rank1_orthogonal_project(layer.w_down, u_vec, alpha)

        elif op.op_type == "svd_truncate":
            keep_rank: int = int(op.params["keep_rank"])
            u_l, s_l, v_l = truncated_svd(layer.w_down, k=keep_rank, seed=7 + op.layer_idx)
            layer.w_down = reconstruct_from_svd(u_l, s_l, v_l, patched.dim, patched.dim)

        elif op.op_type == "svf_scale":
            multipliers: List[float] = op.params["multipliers"]
            k = len(multipliers)
            u_l, s_l, v_l = truncated_svd(layer.w_down, k=k, seed=13 + op.layer_idx)
            scaled_s = [s * m for s, m in zip(s_l, multipliers)]
            layer.w_down = reconstruct_from_svd(u_l, scaled_s, v_l, patched.dim, patched.dim)

        elif op.op_type == "raw_delta":
            delta_mat: Matrix = op.params["delta_matrix"]
            layer.w_down = mat_add(layer.w_down, delta_mat)

        else:
            raise ValueError(f"Unsupported patch op_type: {op.op_type}")

    return patched


def compute_weight_delta_vector(
    base_model: HybridReasonerModel, patched_model: HybridReasonerModel
) -> Tuple[Vector, float]:
    """Return flattened effective weight delta vector ΔW and relative Frobenius norm."""
    delta_mats: List[Matrix] = []
    bias_diffs: Vector = []
    for l_base, l_new in zip(base_model.layers, patched_model.layers):
        delta_mats.append(mat_sub(l_new.w_down, l_base.w_down))
        # Scale 1D bias diff by 0.1 to reflect realistic bias-vs-matrix parameter ratio
        bias_diffs.extend(0.1 * (b2 - b1) for b1, b2 in zip(l_base.decay_bias, l_new.decay_bias))
    flat = flatten_mats(delta_mats) + bias_diffs
    delta_norm = vec_norm(flat)
    base_norm = max(1e-8, base_model.total_weight_norm())
    return flat, delta_norm / base_norm


def compute_anchor_kl(
    base_dists: List[Vector], patched_model: HybridReasonerModel, anchor_set: List[Sample]
) -> float:
    patched_dists = patched_model.anchor_distributions(anchor_set)
    total = sum(kl_divergence(p, q) for p, q in zip(base_dists, patched_dists))
    return total / max(1, len(anchor_set))


@dataclass
class SimulationEnvironment:
    base_model: HybridReasonerModel
    public_practice_sets: Dict[int, List[Sample]]
    private_holdout_sets: Dict[int, List[Sample]]
    canonical_eval_set: List[Sample]
    anchor_set: List[Sample]
    nuisance_direction: Vector


def _build_spectral_layer(dim: int, num_classes: int, tail_scale: float) -> Matrix:
    """Build rank-8 clean signal (4 symmetric class modes + 4 anchor modes) + orthogonal rank-4 tail noise."""
    u_list: List[Vector] = []
    s_list: List[float] = []
    v_list: List[Vector] = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    # Top 4 singular triplets: symmetric class-pair reasoning modes (sigma = 1.75)
    for c in range(num_classes):
        sc = [0.0] * dim
        sc[2 * c] = inv_sqrt2
        sc[2 * c + 1] = inv_sqrt2
        u_list.append(sc)
        v_list.append(sc)
        s_list.append(1.75)

    # Next 4 singular triplets: orthogonal general capability anchor modes (sigma = 1.52)
    for c in range(num_classes):
        ec = [0.0] * dim
        ec[8 + c] = 1.0
        u_list.append(ec)
        v_list.append(ec)
        s_list.append(1.52)

    # Trailing 4 singular triplets: strictly orthogonal anti-symmetric spectral tail noise!
    # Maps anti-symmetric noise on class c into strong interference on class (c+1)%4
    for c in range(num_classes):
        ac_in = [0.0] * dim
        ac_in[2 * c] = inv_sqrt2
        ac_in[2 * c + 1] = -inv_sqrt2
        next_c = (c + 1) % num_classes
        ac_out = [0.0] * dim
        ac_out[2 * next_c] = -inv_sqrt2
        ac_out[2 * next_c + 1] = inv_sqrt2
        u_list.append(ac_out)
        v_list.append(ac_in)
        s_list.append(tail_scale - 0.03 * c)

    return reconstruct_from_svd(u_list, s_list, v_list, dim, dim)


def build_simulation_environment(seed: int = 2026) -> SimulationEnvironment:
    """Build a realistic 6-layer model with 4 distinct defects + datasets for 4 Epochs."""
    rng = random.Random(seed)
    dim = 12
    num_layers = 6
    num_classes = 4

    clean_layers: List[HybridLayer] = []
    for _ in range(num_layers):
        clean_bias = [1.55] * dim
        clean_w = eye(dim, scale=1.0)
        clean_layers.append(HybridLayer(clean_bias, clean_w))

    # Classification head: reads symmetric class pair (2c, 2c+1) with asymmetry so
    # trailing anti-symmetric spectral tail noise in L1 & L5 measurably degrades margins
    w_head = [[0.0] * dim for _ in range(num_classes)]
    for c in range(num_classes):
        w_head[c][2 * c] = 3.0
        w_head[c][2 * c + 1] = -0.8
        w_head[c][8 + c] = 2.6  # Orthogonal general anchor channels

    corrupted_layers = [l.clone() for l in clean_layers]

    # Defect 1 (Self-Repair target): Corrupted outlier rows in Layer 4 down_proj (reasoning cols 0..7 only)
    for r in (0, 1):
        row = [rng.gauss(0.0, 8.6) if j < 8 else 0.0 for j in range(dim)]
        corrupted_layers[4].w_down[r] = row

    # Defect 2 (Time-Step Bias target): Depressed decay bias across all 6 layers
    for layer in corrupted_layers:
        layer.decay_bias = [-0.05] * dim  # sigmoid(-0.05) ≈ 0.487 -> short CoT survives, long CoT decays!

    # Defect 3 (Rank-1 Contrastive Ablation target): Systematic repetition-loop direction in Layers 2 & 3
    u_bad = normalize([0.46, -0.44, 0.40, -0.38, 0.34, -0.32, 0.20, -0.18, 0.0, 0.0, 0.0, 0.0])
    v_bad = normalize([0.36, 0.34, -0.35, 0.33, 0.30, -0.32, 0.28, 0.26, 0.0, 0.0, 0.0, 0.0])
    for l_idx in (2, 3):
        corrupted_layers[l_idx].w_down = mat_add(
            corrupted_layers[l_idx].w_down, outer(u_bad, v_bad, scale=4.5)
        )

    # Defect 4 (LASER SVD / SVF Spectral Denoising target): Rank-8 clean signal + Rank-4 orthogonal tail noise in L1 & L5
    for l_idx in (1, 5):
        corrupted_layers[l_idx].w_down = _build_spectral_layer(dim, num_classes, tail_scale=1.44)

    base_model = HybridReasonerModel(
        dim=dim,
        num_layers=num_layers,
        num_classes=num_classes,
        layers=corrupted_layers,
        w_head=w_head,
        nuisance_direction=u_bad,
        version_tag="v0",
    )

    def make_reasoning_dataset(n: int, ds_rng: random.Random) -> List[Sample]:
        data: List[Sample] = []
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        for idx in range(n):
            label = idx % num_classes
            # Mix of short CoT (T=2,3) and long CoT (T=5,6) reasoning chains
            seq_len = 2 if (idx % 5 in (0, 1)) else (5 if (idx % 5 in (2, 3)) else 6)
            # ~35% of samples trigger the repetition-loop nuisance direction in Layers 2 & 3
            has_loop_trigger = (idx % 7 in (0, 1, 2))
            # ~16% of samples are tight-margin reasoning queries vulnerable to L1 & L5 spectral tail noise
            has_tail_noise = (not has_loop_trigger) and (idx % 4 == 1)
            if has_tail_noise:
                seq_len = 3
            premise_mag = ds_rng.uniform(0.76, 0.90) if has_tail_noise else ds_rng.uniform(1.45, 2.05)
            step0 = [0.0] * dim
            step0[2 * label] = premise_mag + ds_rng.gauss(0.0, 0.10)
            step0[2 * label + 1] = premise_mag + ds_rng.gauss(0.0, 0.10)
            for j in range(8):
                if j not in (2 * label, 2 * label + 1):
                    step0[j] = ds_rng.gauss(0.0, 0.09)

            steps: List[Vector] = [step0]
            src_c = (label + 2) % num_classes
            for t in range(1, seq_len):
                st = [ds_rng.gauss(0.0, 0.09) if j < 8 else 0.0 for j in range(dim)]
                if has_loop_trigger:
                    st = vec_add(st, v_bad, scale_v=0.82 if t >= 1 else 0.30)
                if has_tail_noise:
                    # Moderate anti-symmetric input (norm 1.85, safely below runaway norm) routed by L1 & L5 tail noise into wrong_c!
                    st[2 * src_c] -= 2.15 * inv_sqrt2
                    st[2 * src_c + 1] += 2.15 * inv_sqrt2
                steps.append(st)
            data.append(Sample(steps=steps, label=label, is_anchor=False))
        return data

    def make_anchor_dataset(n: int, ds_rng: random.Random) -> List[Sample]:
        data: List[Sample] = []
        for idx in range(n):
            label = idx % num_classes
            vec = [0.0] * dim
            vec[8 + label] = 1.85 + ds_rng.gauss(0.0, 0.10)
            for j in range(8, 12):
                if j != 8 + label:
                    vec[j] = ds_rng.gauss(0.0, 0.08)
            data.append(Sample(steps=[vec], label=label, is_anchor=True))
        return data

    public_practice_sets = {
        ep: make_reasoning_dataset(80, random.Random(seed + 100 * ep))
        for ep in range(1, 5)
    }
    private_holdout_sets = {
        ep: make_reasoning_dataset(160, random.Random(seed + 1000 * ep + 77))
        for ep in range(1, 5)
    }
    canonical_eval_set = make_reasoning_dataset(200, random.Random(seed + 7777))
    anchor_set = make_anchor_dataset(60, random.Random(seed + 9999))

    return SimulationEnvironment(
        base_model=base_model,
        public_practice_sets=public_practice_sets,
        private_holdout_sets=private_holdout_sets,
        canonical_eval_set=canonical_eval_set,
        anchor_set=anchor_set,
        nuisance_direction=u_bad,
    )
