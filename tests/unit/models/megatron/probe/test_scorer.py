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

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, PretrainedConfig, Qwen3_5TextConfig

from tests.unit.models.megatron.probe.conftest import HIDDEN_SIZE

pytestmark = pytest.mark.mcore

SCORER = "nemo_rl.models.megatron.probe.scorer"
SEQ_LENGTH = 5
POSITIONS = [3, 1, 0, 2]


class _DecoderLayer(nn.Module):
    def __init__(self, layer_number: int):
        super().__init__()
        self.layer_number = layer_number

    def forward(self, hidden_states):
        return hidden_states * self.layer_number, None


class _Stage(nn.Module):
    """One pipeline stage's model, holding the decoder layers of the given numbers."""

    def __init__(self, layer_numbers: Sequence[int]):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.config = SimpleNamespace(hidden_size=HIDDEN_SIZE)
        self.decoder.layers = nn.ModuleList(map(_DecoderLayer, layer_numbers))

    def forward(self, hidden_states):
        for layer in self.decoder.layers:
            hidden_states, _ = layer(hidden_states)
        return hidden_states


class _TwoStageGroup:
    """Runs two pipeline stages in threads whose ``all_reduce`` waits for the other."""

    def __init__(self):
        self._barrier = threading.Barrier(2, timeout=10)
        self._tensors: list[torch.Tensor] = []

    def _all_reduce(self, tensor: torch.Tensor, group: str) -> None:
        assert group == "pp-group"
        self._tensors.append(tensor.clone())
        self._barrier.wait()
        tensor.copy_(self._tensors[-1] + self._tensors[-2])
        self._barrier.wait()

    def run(self, stage_fns: Sequence[Callable[[], Any]]) -> list[Any]:
        """Return what each stage returns, or the exception it raises."""
        with (
            patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=2),
            patch(
                f"{SCORER}.get_pipeline_model_parallel_group", return_value="pp-group"
            ),
            patch(f"{SCORER}.torch.distributed.all_reduce", self._all_reduce),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            futures = [executor.submit(stage_fn) for stage_fn in stage_fns]
            return [future.exception() or future.result() for future in futures]


@pytest.fixture(autouse=True)
def _single_stage():
    with patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=1):
        yield


@pytest.fixture
def token_mask() -> torch.Tensor:
    """Each row generates two tokens, the first one at its entry of ``POSITIONS``."""
    mask = torch.zeros(len(POSITIONS), SEQ_LENGTH)
    for row, position in enumerate(POSITIONS):
        mask[row, position : position + 2] = 1
    return mask


@pytest.fixture
def hidden_states() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(SEQ_LENGTH, len(POSITIONS), HIDDEN_SIZE, generator=generator)


def _score(
    checkpoint_dir: Path,
    model: nn.Module,
    hidden_states: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    hf_config: PretrainedConfig,
    num_micro_batches: int = 2,
) -> torch.Tensor:
    """Set up a scorer and score one batch in micro-batches of two rows."""
    from nemo_rl.models.megatron.probe.config import ProbeConfig
    from nemo_rl.models.megatron.probe.scorer import ProbeScorer

    scorer = ProbeScorer(
        ProbeConfig(enabled=True, checkpoint_dir=str(checkpoint_dir)),
        model=model,
        hf_config=hf_config,
        device=torch.device("cpu"),
    )
    with scorer.capture(
        model, token_mask=token_mask, seq_length=SEQ_LENGTH, micro_batch_size=2
    ) as capture:
        for micro_batch in hidden_states.split(2, dim=1)[:num_micro_batches]:
            model(micro_batch)
    return scorer.scores(capture)


def _expected_scores(
    checkpoint_dir: Path, hidden_states: torch.Tensor, factors: dict[int, int]
) -> torch.Tensor:
    """Mean of sigmoid(w . x / scale + b), with x the input times each layer's factor."""
    probed = hidden_states[POSITIONS, torch.arange(len(POSITIONS))]
    probabilities = []
    for layer, factor in factors.items():
        saved = torch.load(checkpoint_dir / f"layer_{layer}" / "model.pt")
        logits = (probed * factor / saved["input_scale"]) @ saved["linear.weight"][0]
        probabilities.append(torch.sigmoid(logits + saved["linear.bias"]))
    return torch.stack(probabilities).mean(dim=0)


def test_scores_one_stage(make_probe_checkpoint, hidden_states, token_mask) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))

    scores = _score(
        checkpoint_dir,
        _Stage([1, 2, 3, 4]),
        hidden_states,
        token_mask,
        hf_config=LlamaConfig(num_hidden_layers=4),
    )

    assert scores.dtype == torch.float32
    # Layers 1..n multiply the input by n!.
    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2, 3: 24})
    torch.testing.assert_close(scores, expected)


def test_scores_a_wrapped_model(
    make_probe_checkpoint, hidden_states, token_mask
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))

    with patch(f"{SCORER}.unwrap_model", side_effect=lambda model: model[0]):
        scores = _score(
            checkpoint_dir,
            nn.Sequential(_Stage([1, 2])),
            hidden_states,
            token_mask,
            hf_config=LlamaConfig(num_hidden_layers=2),
        )

    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2})
    torch.testing.assert_close(scores, expected)


@pytest.mark.parametrize(
    ("first_numbers", "last_numbers"),
    [
        ([1, 2], [3, 4]),  # one probed layer on each stage
        ([1, 2, 3, 4], [5]),  # both on the first stage, none on the last
        ([1], [2, 3, 4]),  # both on the last stage
    ],
)
def test_every_stage_gets_the_same_scores_whoever_owns_the_layers(
    make_probe_checkpoint, hidden_states, token_mask, first_numbers, last_numbers
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))
    stage_inputs = [hidden_states, _Stage(first_numbers)(hidden_states)]
    hf_config = LlamaConfig(num_hidden_layers=len(first_numbers + last_numbers))

    results = _TwoStageGroup().run(
        [
            lambda numbers=numbers, stage_input=stage_input: _score(
                checkpoint_dir,
                _Stage(numbers),
                stage_input,
                token_mask,
                hf_config=hf_config,
            )
            for numbers, stage_input in zip([first_numbers, last_numbers], stage_inputs)
        ]
    )

    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2, 3: 24})
    for scores in results:
        torch.testing.assert_close(scores, expected)


def test_reads_completed_blocks_of_a_model_with_two_layers_per_block(
    make_probe_checkpoint, hidden_states, token_mask
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(0, 2))
    # Three blocks; the last stage owns blocks 1 and 2.
    stage_inputs = [hidden_states, _Stage([1, 2])(hidden_states)]

    results = _TwoStageGroup().run(
        [
            lambda numbers=numbers, stage_input=stage_input: _score(
                checkpoint_dir,
                _Stage(numbers),
                stage_input,
                token_mask,
                hf_config=Qwen3_5TextConfig(num_hidden_layers=3),
            )
            for numbers, stage_input in zip([[1, 2], [3, 4, 5, 6]], stage_inputs)
        ]
    )

    # Block k ends at layer 2(k + 1), after a factor of (2k + 2)!.
    expected = _expected_scores(checkpoint_dir, hidden_states, {0: 2, 2: 720})
    for scores in results:
        torch.testing.assert_close(scores, expected)


@pytest.mark.parametrize(
    ("first_numbers", "last_numbers", "match"),
    [
        ([1, 2], [2, 3], r"\{2: 2, 4: 0\}"),  # layer 2 on two stages, 4 on none
        ([1, 2, 2], [4], r"\{2: 2, 4: 1\}"),  # layer 2 twice on one stage
        ([1, 2], [3], "Expected 1 Megatron layer"),  # a layer short
    ],
)
def test_setup_rejects_layers_without_exactly_one_owner(
    make_probe_checkpoint, hidden_states, token_mask, first_numbers, last_numbers, match
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))

    errors = _TwoStageGroup().run(
        [
            lambda numbers=numbers: _score(
                checkpoint_dir,
                _Stage(numbers),
                hidden_states,
                token_mask,
                hf_config=LlamaConfig(num_hidden_layers=4),
            )
            for numbers in (first_numbers, last_numbers)
        ]
    )

    for error in errors:
        with pytest.raises(ValueError, match=match):
            raise error


def test_rows_without_a_token_to_probe_are_nan(
    make_probe_checkpoint, hidden_states, token_mask
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))
    token_mask[0] = 0
    token_mask[3] = torch.tensor([1, 1, 0, 1, 0])
    # What an invalid row holds must not matter.
    hidden_states[:, 0] = float("nan")

    scores = _score(
        checkpoint_dir,
        _Stage([1, 2, 3, 4]),
        hidden_states,
        token_mask,
        hf_config=LlamaConfig(num_hidden_layers=4),
    )

    assert scores.isnan().tolist() == [True, False, False, True]
    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2, 3: 24})
    torch.testing.assert_close(scores[1:3], expected[1:3])


@pytest.mark.parametrize(
    ("num_micro_batches", "match"), [(0, r"2: \[0\]"), (1, r"2: \[0, 1\]")]
)
def test_rejects_rows_no_hook_scored(
    make_probe_checkpoint, hidden_states, token_mask, num_micro_batches, match
) -> None:
    with pytest.raises(RuntimeError, match=match):
        _score(
            make_probe_checkpoint(trained_layers=(1, 3)),
            _Stage([1, 2, 3, 4]),
            hidden_states,
            token_mask,
            hf_config=LlamaConfig(num_hidden_layers=4),
            num_micro_batches=num_micro_batches,
        )


@pytest.mark.parametrize("value", [float("nan"), 0.0])
def test_rejects_a_valid_row_without_a_finite_logit(
    make_probe_checkpoint, hidden_states, token_mask, value
) -> None:
    hidden_states[POSITIONS[2], 2] = value

    with pytest.raises(ValueError, match="not finite"):
        _score(
            make_probe_checkpoint(trained_layers=(1, 3)),
            _Stage([1, 2, 3, 4]),
            hidden_states,
            token_mask,
            hf_config=LlamaConfig(num_hidden_layers=4),
        )
