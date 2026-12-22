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

from tests.unit.models.megatron.probe.conftest import (
    HIDDEN_SIZE,
    write_layer_probe,
    write_probe_checkpoint,
)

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
        self.decoder.config = SimpleNamespace(
            hidden_size=HIDDEN_SIZE, cuda_graph_impl="none"
        )
        self.decoder.layers = nn.ModuleList(map(_DecoderLayer, layer_numbers))

    def forward(self, hidden_states):
        for layer in self.decoder.layers:
            hidden_states, _ = layer(hidden_states)
        return hidden_states


class _TwoStageGroup:
    """Runs two pipeline stages in threads whose collectives wait for each other."""

    def __init__(self):
        self._barrier = threading.Barrier(2, timeout=10)
        self._rank = threading.local()
        self._tensors: list[torch.Tensor] = []
        self._payload: list[Any] = []

    def _all_reduce(self, tensor: torch.Tensor, group: str) -> None:
        assert group == "pp-group"
        self._tensors.append(tensor.clone())
        self._barrier.wait()
        tensor.copy_(self._tensors[-1] + self._tensors[-2])
        self._barrier.wait()

    def _broadcast_object_list(self, objects: list[Any], src: int) -> None:
        if self._rank.value == src:
            self._payload = objects
        self._barrier.wait()
        objects[:] = self._payload
        self._barrier.wait()

    def run(self, stage_fns: Sequence[Callable[[], Any]]) -> list[Any]:
        """Return what each stage returns, or the exception it raises."""

        def run_stage(rank: int) -> Any:
            self._rank.value = rank
            return stage_fns[rank]()

        with (
            patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=2),
            patch(
                f"{SCORER}.get_pipeline_model_parallel_group", return_value="pp-group"
            ),
            patch.multiple(
                f"{SCORER}.torch.distributed",
                all_reduce=self._all_reduce,
                broadcast_object_list=self._broadcast_object_list,
                get_rank=lambda: self._rank.value,
            ),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            futures = [executor.submit(run_stage, rank) for rank in range(2)]
            return [future.exception() or future.result() for future in futures]


@pytest.fixture(autouse=True)
def _single_stage():
    with (
        patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=1),
        patch.multiple(
            f"{SCORER}.torch.distributed",
            get_rank=lambda: 0,
            broadcast_object_list=lambda objects, src: None,
        ),
    ):
        yield


@pytest.fixture
def probe_mask() -> torch.Tensor:
    """Each row marks two tokens, the first one at its entry of ``POSITIONS``."""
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
    probe_mask: torch.Tensor,
    *,
    hf_config: PretrainedConfig,
    num_micro_batches: int = 2,
) -> torch.Tensor:
    """Set up a scorer and score one batch in micro-batches of two rows."""
    from nemo_rl.models.megatron.probe.config import ProbeConfig
    from nemo_rl.models.megatron.probe.scorer import ProbeScorer

    scorer = ProbeScorer(
        ProbeConfig(checkpoint_dir=str(checkpoint_dir)),
        model=model,
        hf_config=hf_config,
        device=torch.device("cpu"),
    )
    with scorer.capture(
        model, probe_mask=probe_mask, seq_length=SEQ_LENGTH, micro_batch_size=2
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


def test_scores_one_stage(make_probe_checkpoint, hidden_states, probe_mask) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))

    scores = _score(
        checkpoint_dir,
        _Stage([1, 2, 3, 4]),
        hidden_states,
        probe_mask,
        hf_config=LlamaConfig(num_hidden_layers=4),
    )

    assert scores.dtype == torch.float32
    # Layers 1..n multiply the input by n!.
    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2, 3: 24})
    torch.testing.assert_close(scores, expected)


def test_scores_a_wrapped_model(
    make_probe_checkpoint, hidden_states, probe_mask
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))

    with patch(f"{SCORER}.unwrap_model", side_effect=lambda model: model[0]):
        scores = _score(
            checkpoint_dir,
            nn.Sequential(_Stage([1, 2])),
            hidden_states,
            probe_mask,
            hf_config=LlamaConfig(num_hidden_layers=2),
        )

    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2})
    torch.testing.assert_close(scores, expected)


def test_scores_a_model_that_keeps_its_decoder_under_language_model(
    make_probe_checkpoint, hidden_states, probe_mask
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))
    model = nn.Module()
    model.language_model = _Stage([1, 2])
    model.forward = model.language_model.forward

    scores = _score(
        checkpoint_dir,
        model,
        hidden_states,
        probe_mask,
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
    make_probe_checkpoint, hidden_states, probe_mask, first_numbers, last_numbers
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
                probe_mask,
                hf_config=hf_config,
            )
            for numbers, stage_input in zip([first_numbers, last_numbers], stage_inputs)
        ]
    )

    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2, 3: 24})
    for scores in results:
        torch.testing.assert_close(scores, expected)


def test_reads_completed_blocks_of_a_model_with_two_layers_per_block(
    make_probe_checkpoint, hidden_states, probe_mask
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
                probe_mask,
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
    make_probe_checkpoint, hidden_states, probe_mask, first_numbers, last_numbers, match
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))

    errors = _TwoStageGroup().run(
        [
            lambda numbers=numbers: _score(
                checkpoint_dir,
                _Stage(numbers),
                hidden_states,
                probe_mask,
                hf_config=LlamaConfig(num_hidden_layers=4),
            )
            for numbers in (first_numbers, last_numbers)
        ]
    )

    for error in errors:
        with pytest.raises(ValueError, match=match):
            raise error


def test_rows_without_a_token_to_probe_are_nan(
    make_probe_checkpoint, hidden_states, probe_mask
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))
    probe_mask[0] = 0
    probe_mask[3] = torch.tensor([0, 0, 0, 1, 0])
    # What an invalid row holds must not matter.
    hidden_states[:, 0] = float("nan")

    scores = _score(
        checkpoint_dir,
        _Stage([1, 2, 3, 4]),
        hidden_states,
        probe_mask,
        hf_config=LlamaConfig(num_hidden_layers=4),
    )

    assert scores.isnan().tolist() == [True, False, False, True]
    expected = _expected_scores(checkpoint_dir, hidden_states, {1: 2, 3: 24})
    torch.testing.assert_close(scores[1:3], expected[1:3])


@pytest.mark.parametrize(
    ("num_micro_batches", "match"), [(0, r"2: \[0\]"), (1, r"2: \[0, 1\]")]
)
def test_rejects_rows_no_hook_scored(
    make_probe_checkpoint, hidden_states, probe_mask, num_micro_batches, match
) -> None:
    with pytest.raises(RuntimeError, match=match):
        _score(
            make_probe_checkpoint(trained_layers=(1, 3)),
            _Stage([1, 2, 3, 4]),
            hidden_states,
            probe_mask,
            hf_config=LlamaConfig(num_hidden_layers=4),
            num_micro_batches=num_micro_batches,
        )


def test_rejects_a_valid_row_without_a_finite_logit(
    make_probe_checkpoint, hidden_states, probe_mask
) -> None:
    hidden_states[POSITIONS[2], 2] = float("nan")

    with pytest.raises(ValueError, match="not finite"):
        _score(
            make_probe_checkpoint(trained_layers=(1, 3)),
            _Stage([1, 2, 3, 4]),
            hidden_states,
            probe_mask,
            hf_config=LlamaConfig(num_hidden_layers=4),
        )


def test_every_rank_scores_with_the_checkpoint_of_rank_0(
    tmp_path, hidden_states, probe_mask
) -> None:
    checkpoint_dirs = [tmp_path / "rank_0", tmp_path / "rank_1"]
    for checkpoint_dir in checkpoint_dirs:
        checkpoint_dir.mkdir()
        write_probe_checkpoint(checkpoint_dir, trained_layers=(1, 3))
    # Each stage owns one probed layer, so a different copy would change the mean.
    write_layer_probe(
        checkpoint_dirs[1], 3, normalize_input="none", **{"linear.bias": torch.ones(1)}
    )
    stage_inputs = [hidden_states, _Stage([1, 2])(hidden_states)]

    results = _TwoStageGroup().run(
        [
            lambda rank=rank, numbers=numbers: _score(
                checkpoint_dirs[rank],
                _Stage(numbers),
                stage_inputs[rank],
                probe_mask,
                hf_config=LlamaConfig(num_hidden_layers=4),
            )
            for rank, numbers in enumerate([[1, 2], [3, 4]])
        ]
    )

    expected = _expected_scores(checkpoint_dirs[0], hidden_states, {1: 2, 3: 24})
    for scores in results:
        torch.testing.assert_close(scores, expected)


def test_every_rank_fails_when_rank_0_cannot_load(
    tmp_path, hidden_states, probe_mask
) -> None:
    errors = _TwoStageGroup().run(
        [
            lambda: _score(
                tmp_path / "missing",
                _Stage([1, 2]),
                hidden_states,
                probe_mask,
                hf_config=LlamaConfig(num_hidden_layers=4),
            )
        ]
        * 2
    )

    for error in errors:
        with pytest.raises(ValueError, match="Rank 0 could not load .*FileNotFound"):
            raise error


def test_rejects_a_model_built_with_cuda_graphs(
    make_probe_checkpoint, hidden_states, probe_mask
) -> None:
    model = _Stage([1, 2])
    model.decoder.config.cuda_graph_impl = "local"

    with pytest.raises(ValueError, match="cuda_graph_impl='local'"):
        _score(
            make_probe_checkpoint(trained_layers=(1,)),
            model,
            hidden_states,
            probe_mask,
            hf_config=LlamaConfig(num_hidden_layers=2),
        )
