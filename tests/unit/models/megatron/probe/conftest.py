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

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch

HIDDEN_SIZE = 4


def write_layer_probe(
    checkpoint_dir: Path,
    layer: int,
    *,
    normalize_input: str,
    hidden_size: int = HIDDEN_SIZE,
    **state: Any,
) -> None:
    """Write ``layer_<L>/``; ``state`` overrides tensors of the saved state dict."""
    layer_dir = checkpoint_dir / f"layer_{layer}"
    layer_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "class_name": "LinearProbe",
        "init_args": {
            "d_model": hidden_size,
            "nhead": 1,
            "normalize_input": normalize_input,
        },
    }
    (layer_dir / "config.json").write_text(json.dumps(config))
    generator = torch.Generator().manual_seed(layer)
    tensors = {
        "linear.weight": torch.randn(1, hidden_size, generator=generator),
        "linear.bias": torch.randn(1, generator=generator),
        "input_scale": torch.tensor(2.0),
        "input_mean": torch.tensor(0.0),
        "platt_A": torch.tensor(1.0),
        "platt_B": torch.tensor(0.0),
    }
    torch.save(tensors | state, layer_dir / "model.pt")


def write_probe_checkpoint(
    checkpoint_dir: Path,
    trained_layers: tuple[int, ...] = (1, 3),
    normalize_input: str = "unit_norm",
    hidden_size: int = HIDDEN_SIZE,
    **metadata: Any,
) -> Path:
    """Write a linear probe checkpoint; ``metadata`` overrides its metadata file."""
    fields = {
        "layers": list(trained_layers),
        "eval_sequence_aggregator": "mean",
        "obfuscate_over": "second-last-token-generation",
        "layer_rule": {"used_layers": list(trained_layers)},
    } | metadata
    (checkpoint_dir / "probe_metadata.json").write_text(json.dumps(fields))
    for layer in trained_layers:
        write_layer_probe(
            checkpoint_dir,
            layer,
            normalize_input=normalize_input,
            hidden_size=hidden_size,
        )
    return checkpoint_dir


@pytest.fixture
def make_probe_checkpoint(tmp_path: Path) -> Callable[..., Path]:
    """``write_probe_checkpoint`` into this test's temporary directory."""
    return partial(write_probe_checkpoint, tmp_path)
