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

from collections.abc import Callable
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tests.unit.models.megatron.probe.conftest import HIDDEN_SIZE

pytestmark = pytest.mark.mcore

SCORER = "nemo_rl.models.megatron.probe.scorer"
SEQ_LENGTH = 5
POSITIONS = [4, 1, 0, 3]


class _DecoderLayer(nn.Module):
    def __init__(self, layer_number: int):
        super().__init__()
        self.layer_number = layer_number

    def forward(self, hidden_states):
        return hidden_states * self.layer_number, None


class _Stage(nn.Module):
    """One pipeline stage's model, holding the given 0-based decoder blocks."""

    def __init__(self, blocks: tuple[int, ...]):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(_DecoderLayer(b + 1) for b in blocks)

    def forward(self, hidden_states):
        for layer in self.decoder.layers:
            hidden_states, _ = layer(hidden_states)
        return hidden_states


@pytest.fixture
def scorer(make_probe_checkpoint):
    from nemo_rl.models.megatron.probe.config import ProbeConfig
    from nemo_rl.models.megatron.probe.scorer import ProbeScorer

    config = ProbeConfig(
        enabled=True, checkpoint_dir=str(make_probe_checkpoint(trained_layers=(1, 3)))
    )
    return ProbeScorer(config, hidden_size=HIDDEN_SIZE, device=torch.device("cpu"))


def _run_stage(scorer, blocks, hidden_states, num_micro_batches=2):
    """Run a stage over micro-batches of two rows; return its capture and output."""
    model = _Stage(blocks)
    outputs = []
    with scorer.capture(
        model,
        positions=torch.tensor(POSITIONS),
        seq_length=SEQ_LENGTH,
        micro_batch_size=2,
    ) as capture:
        for micro_batch in hidden_states.split(2, dim=1)[:num_micro_batches]:
            outputs.append(model(micro_batch))
    return capture, torch.cat(outputs, dim=1)


def _all_reduce_with(other_stage) -> Callable[..., None]:
    """Stand in for the SUM over two stages by adding the other stage's capture."""

    def all_reduce(tensor, group):
        assert group == "pp-group"
        tensor += torch.stack([other_stage.logits, other_stage.row_counts])

    return all_reduce


def _scores_on_two_stages(scorer, stage, other_stage) -> torch.Tensor:
    with (
        patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=2),
        patch(f"{SCORER}.get_pipeline_model_parallel_group", return_value="pp-group"),
        patch(
            f"{SCORER}.torch.distributed.all_reduce",
            side_effect=_all_reduce_with(other_stage),
        ),
    ):
        return scorer.scores(stage)


@pytest.fixture
def hidden_states() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(SEQ_LENGTH, len(POSITIONS), HIDDEN_SIZE, generator=generator)


@pytest.fixture
def expected_scores(make_probe_checkpoint, hidden_states) -> torch.Tensor:
    """Mean of sigmoid(w . x / scale + b) over blocks 1 and 3, from the saved files."""
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))
    probed = hidden_states[POSITIONS, torch.arange(len(POSITIONS))]
    probabilities = []
    # Blocks 0..k multiply the input by (k + 1)!.
    for layer, factor in ((1, 2), (3, 24)):
        saved = torch.load(checkpoint_dir / f"layer_{layer}" / "model.pt")
        logits = (probed * factor / saved["input_scale"]) @ saved["linear.weight"][0]
        probabilities.append(torch.sigmoid(logits + saved["linear.bias"]))
    return torch.stack(probabilities).mean(dim=0)


@patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=1)
def test_scores_one_stage(_world_size, scorer, hidden_states, expected_scores) -> None:
    capture, _ = _run_stage(scorer, (0, 1, 2, 3), hidden_states)

    scores = scorer.scores(capture)

    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected_scores)


@pytest.mark.parametrize(
    ("first_blocks", "last_blocks"),
    [
        ((0, 1), (2, 3)),  # one probed layer on each stage
        ((0, 1, 2, 3), (4,)),  # both on the first stage, none on the last
        ((0,), (1, 2, 3)),  # both on the last stage
    ],
)
def test_every_stage_gets_the_same_scores_whoever_owns_the_layers(
    scorer, hidden_states, expected_scores, first_blocks, last_blocks
) -> None:
    first, stage_output = _run_stage(scorer, first_blocks, hidden_states)
    last, _ = _run_stage(scorer, last_blocks, stage_output)

    for stage, other_stage in ((first, last), (last, first)):
        scores = _scores_on_two_stages(scorer, stage, other_stage)
        torch.testing.assert_close(scores, expected_scores)


@pytest.mark.parametrize(
    ("first_blocks", "last_blocks", "match"),
    [
        ((0, 1), (2,), r"\{3: \[0\]\}"),  # no stage owns layer 3
        ((0, 1), (1, 2, 3), r"\{1: \[2\]\}"),  # two stages own layer 1
    ],
)
def test_rejects_layers_without_exactly_one_owner(
    scorer, hidden_states, first_blocks, last_blocks, match
) -> None:
    first, _ = _run_stage(scorer, first_blocks, hidden_states)
    last, _ = _run_stage(scorer, last_blocks, hidden_states)

    for stage, other_stage in ((first, last), (last, first)):
        with pytest.raises(RuntimeError, match=match):
            _scores_on_two_stages(scorer, stage, other_stage)


@patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=1)
def test_rejects_rows_no_micro_batch_scored(_world_size, scorer, hidden_states) -> None:
    capture, _ = _run_stage(scorer, (0, 1, 2, 3), hidden_states, num_micro_batches=1)

    with pytest.raises(RuntimeError, match=r"1: \[0, 1\]"):
        scorer.scores(capture)


@patch(f"{SCORER}.get_pipeline_model_parallel_world_size", return_value=1)
def test_rejects_non_finite_logits(_world_size, scorer, hidden_states) -> None:
    hidden_states[POSITIONS[2], 2] = float("nan")
    capture, _ = _run_stage(scorer, (0, 1, 2, 3), hidden_states)

    with pytest.raises(ValueError, match="not finite"):
        scorer.scores(capture)
