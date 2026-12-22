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

_STATE_KEYS = {
    "linear.weight",
    "linear.bias",
    "input_scale",
    "input_mean",
    # Calibration buffers every saved probe carries; the format's score ignores them.
    "platt_A",
    "platt_B",
}


class _LayerRule(BaseModel, strict=True):
    used_layers: Annotated[list[int], Field(min_length=1)]


class _ProbeMetadata(BaseModel, strict=True):
    """The fields of ``probe_metadata.json`` that decide a linear probe's score."""

    layers: list[int]
    # The token window the probe was trained on; only one-token windows fit a
    # single position per row.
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
    checkpoint_dir: Path,
    *,
    layers: list[int] | None,
    hidden_size: int,
    device: torch.device,
) -> dict[int, LinearProbe]:
    """Load the linear probe of each requested decoder layer.

    Args:
        checkpoint_dir: Directory with ``probe_metadata.json`` and ``layer_<L>/``.
        layers: 0-based decoder blocks to load, or None for the layers the
            checkpoint averages into its score.
        hidden_size: Hidden size of the policy the probes will read.
        device: Where to put the weights.

    Returns:
        The probes, keyed by decoder block.

    Raises:
        FileNotFoundError: If a file of the checkpoint is missing.
        ValueError: If the checkpoint is malformed, does not cover ``layers``, or
            does not fit ``hidden_size``.
    """
    metadata = _ProbeMetadata.model_validate_json(
        (checkpoint_dir / "probe_metadata.json").read_text()
    )
    selected = metadata.layer_rule.used_layers if layers is None else layers
    if len(set(selected)) != len(selected):
        raise ValueError(f"probe layers {selected} contain duplicates.")
    untrained = sorted(set(selected) - set(metadata.layers))
    if untrained:
        raise ValueError(
            f"{checkpoint_dir} has no probe for layers {untrained}; "
            f"it was trained on layers {metadata.layers}."
        )
    return {
        layer: _load_layer_probe(
            checkpoint_dir / f"layer_{layer}", hidden_size=hidden_size, device=device
        )
        for layer in selected
    }


def _load_layer_probe(
    layer_dir: Path, *, hidden_size: int, device: torch.device
) -> LinearProbe:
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
    saved = torch.load(layer_dir / "model.pt", map_location=device, weights_only=True)
    if set(saved) != _STATE_KEYS:
        raise ValueError(
            f"{layer_dir}/model.pt holds {sorted(saved)}; expected {sorted(_STATE_KEYS)}."
        )
    state = {name: tensor.detach().float() for name, tensor in saved.items()}
    expected_shapes = {
        "linear.weight": (1, hidden_size),
        "linear.bias": (1,),
        "input_scale": (),
    }
    for name, expected in expected_shapes.items():
        if state[name].shape != expected:
            raise ValueError(
                f"{layer_dir}/model.pt: {name} has shape {tuple(state[name].shape)}; "
                f"expected {expected}."
            )
    if state["input_mean"].shape not in ((), (hidden_size,)):
        raise ValueError(
            f"{layer_dir}/model.pt: input_mean has shape "
            f"{tuple(state['input_mean'].shape)}; expected () or ({hidden_size},)."
        )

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
