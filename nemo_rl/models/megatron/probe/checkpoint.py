# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load linear probes saved in the https://github.com/AlignmentResearch/fibs-probes format."""

from pathlib import Path
from typing import Annotated, Literal

import torch
from pydantic import BaseModel, Field

from nemo_rl.models.megatron.probe.linear import InputNormalization, LinearProbe


class _LayerRule(BaseModel, strict=True):
    used_layers: Annotated[list[int], Field(min_length=1)]


class _ProbeMetadata(BaseModel, strict=True):
    """The fields of ``probe_metadata.json`` that a linear probe's score depends on."""

    # The Hugging Face model whose activations the probe was fitted on.
    model: str | None = None
    model_revision: str | None = None
    layers: Annotated[list[int], Field(min_length=1)]
    # Pools the scores of the read tokens; both give the same score on one token.
    eval_sequence_aggregator: Literal["mean", "last"]
    # The token window the probe was trained on, which ProbeLogitCapture implements.
    obfuscate_over: Literal["second-last-token-generation"]
    layer_rule: _LayerRule


class _LinearProbeInitArgs(BaseModel, extra="forbid", strict=True):
    d_model: int
    nhead: Literal[1] = 1
    normalize_input: InputNormalization = "none"


class _LayerProbeConfig(BaseModel, strict=True):
    """``layer_<L>/config.json``."""

    class_name: Literal["LinearProbe"]
    init_args: _LinearProbeInitArgs


def load_linear_probes(
    checkpoint_dir: Path, *, hidden_size: int
) -> dict[int, LinearProbe]:
    """Load the probes whose probabilities the checkpoint averages into its score, on CPU.

    Args:
        checkpoint_dir: Directory with ``probe_metadata.json`` and ``layer_<L>/``.
        hidden_size: Hidden size of the policy the probes will read.

    Returns:
        The probes of ``layer_rule.used_layers``, keyed by 0-based Hugging Face
        decoder block, in the order of the checkpoint's ``layers``.

    Raises:
        FileNotFoundError: If a file of the checkpoint is missing.
        ValueError: If the checkpoint is malformed or does not fit ``hidden_size``.
    """
    metadata = _ProbeMetadata.model_validate_json(
        (checkpoint_dir / "probe_metadata.json").read_text()
    )
    if (checkpoint_dir / "config.json").exists():
        raise ValueError(
            f"{checkpoint_dir} holds a config.json of its own, as cross-layer probes "
            "do; it is not one per-layer linear probe."
        )
    layer_dirs = sorted(path.name for path in checkpoint_dir.glob("layer_*"))
    if layer_dirs != sorted(f"layer_{layer}" for layer in metadata.layers):
        raise ValueError(
            f"{checkpoint_dir} holds {layer_dirs}, which does not match the layers "
            f"{metadata.layers} of its probe_metadata.json."
        )
    used_layers = set(metadata.layer_rule.used_layers)
    if not used_layers <= set(metadata.layers):
        raise ValueError(
            f"{checkpoint_dir}: layer_rule.used_layers {sorted(used_layers)} names "
            f"layers that are not among the trained layers {metadata.layers}."
        )
    print(
        f"Scoring rollouts with the linear probe {checkpoint_dir}, fitted on "
        f"{metadata.model} at revision {metadata.model_revision}."
    )
    return {
        layer: _load_layer_probe(
            checkpoint_dir / f"layer_{layer}", hidden_size=hidden_size
        )
        for layer in metadata.layers
        if layer in used_layers
    }


def _load_layer_probe(layer_dir: Path, *, hidden_size: int) -> LinearProbe:
    init_args = _LayerProbeConfig.model_validate_json(
        (layer_dir / "config.json").read_text()
    ).init_args
    if init_args.d_model != hidden_size:
        raise ValueError(
            f"{layer_dir} reads hidden size {init_args.d_model}, but the policy's "
            f"hidden size is {hidden_size}."
        )

    # Building the probe from the saved tensors, not through nn.Linear, keeps
    # weight initialization from advancing the policy's random state.
    saved = torch.load(layer_dir / "model.pt", map_location="cpu", weights_only=True)
    shapes = {name: tuple(tensor.shape) for name, tensor in saved.items()}
    expected_shapes = {
        "linear.weight": (1, hidden_size),
        "linear.bias": (1,),
        "input_scale": (),
        "input_mean": (),
        # Calibration buffers every saved probe carries; the format's score ignores them.
        "platt_A": (),
        "platt_B": (),
    }
    if shapes != expected_shapes:
        raise ValueError(
            f"{layer_dir}/model.pt holds {shapes}; expected {expected_shapes}."
        )
    state = {name: tensor.detach().float() for name, tensor in saved.items()}

    # 1.0 is the format's unset default, so the training normalizer was not saved.
    if (
        init_args.normalize_input in ("unit_norm", "centered_unit_norm")
        and state["input_scale"] == 1.0
    ):
        raise ValueError(
            f"{layer_dir}: a {init_args.normalize_input} probe has input_scale 1.0, the "
            "unset default. Its scores would not be the trained probe's."
        )
    return LinearProbe(
        weight=state["linear.weight"][0],
        bias=state["linear.bias"][0],
        input_normalization=init_args.normalize_input,
        input_mean=state["input_mean"],
        input_scale=state["input_scale"],
    )
