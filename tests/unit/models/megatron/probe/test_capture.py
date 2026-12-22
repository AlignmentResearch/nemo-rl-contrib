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

import io

import pytest
import torch
from torch import nn

from nemo_rl.models.megatron.probe.capture import ProbeLogitCapture
from nemo_rl.models.megatron.probe.linear import LinearProbe

HIDDEN_SIZE = 4
SEQ_LENGTH = 6
MICRO_BATCH_SIZE = 2


class _DecoderLayer(nn.Module):
    """Adds its layer number, returning ``(hidden_states, context)`` as TransformerLayer does."""

    def __init__(self, layer_number: int, returns_tuple: bool):
        super().__init__()
        self.layer_number = layer_number
        self.returns_tuple = returns_tuple

    def forward(self, hidden_states):
        output = hidden_states + self.layer_number
        return (output, None) if self.returns_tuple else output


def _probe(seed: int) -> LinearProbe:
    generator = torch.Generator().manual_seed(seed)
    return LinearProbe(
        weight=torch.randn(HIDDEN_SIZE, generator=generator),
        bias=torch.randn((), generator=generator),
        input_normalization="none",
        input_mean=torch.tensor(0.0),
        input_scale=torch.tensor(1.0),
    )


def _capture(probes: dict[int, LinearProbe], positions: list[int]) -> ProbeLogitCapture:
    """Capture the given token of each row, by marking it and the one after it."""
    probe_mask = torch.zeros(len(positions), SEQ_LENGTH)
    for row, position in enumerate(positions):
        probe_mask[row, position : position + 2] = 1
    return ProbeLogitCapture(
        probes,
        probe_mask=probe_mask,
        seq_length=SEQ_LENGTH,
        micro_batch_size=MICRO_BATCH_SIZE,
        device=torch.device("cpu"),
    )


def _run(layers: nn.ModuleList, hidden_states: torch.Tensor) -> None:
    for layer in layers:
        output = layer(hidden_states)
        hidden_states = output[0] if isinstance(output, tuple) else output


def _num_hooks(layers: nn.ModuleList) -> int:
    return sum(len(layer._forward_hooks) for layer in layers)


@pytest.fixture
def layers() -> nn.ModuleList:
    """The second of two pipeline stages: decoder layers number 4, 5 and 6."""
    return nn.ModuleList(
        [_DecoderLayer(number, returns_tuple=number != 5) for number in (4, 5, 6)]
    )


def test_projects_each_rows_position_over_micro_batches(layers) -> None:
    probes = {5: _probe(0), 6: _probe(1), 2: _probe(2)}
    positions = [4, 0, 2, 3, 1, 4]
    # Batch-first here, so that row i of the batch is batch[i].
    batch = torch.randn(len(positions), SEQ_LENGTH, HIDDEN_SIZE)
    capture = _capture(probes, positions)

    with capture.capture_context(layers):
        for start in range(0, len(positions), MICRO_BATCH_SIZE):
            micro_batch = batch[start : start + MICRO_BATCH_SIZE]
            _run(layers, micro_batch.transpose(0, 1))

    probed = batch[torch.arange(len(positions)), positions]
    # Layer n's output has had the numbers 4..n added.
    expected = torch.stack(
        [
            probes[5].logits(probed + 4 + 5),
            probes[6].logits(probed + 4 + 5 + 6),
            torch.zeros(len(positions)),
        ]
    )
    torch.testing.assert_close(capture.logits, expected)
    assert capture.row_counts.tolist() == [[1] * 6, [1] * 6, [0] * 6]


def test_keeps_no_hidden_states() -> None:
    seq_length = 10_000
    layers = nn.ModuleList([_DecoderLayer(1, returns_tuple=True)])
    capture = ProbeLogitCapture(
        {1: _probe(0)},
        probe_mask=torch.ones(MICRO_BATCH_SIZE, seq_length),
        seq_length=seq_length,
        micro_batch_size=MICRO_BATCH_SIZE,
        device=torch.device("cpu"),
    )
    hidden_states = torch.randn(
        seq_length, MICRO_BATCH_SIZE, HIDDEN_SIZE, requires_grad=True
    )

    with capture.capture_context(layers):
        _run(layers, hidden_states)

    # Saving follows containers and views, and writes the whole storage of each tensor.
    held = io.BytesIO()
    torch.save(vars(capture), held)
    assert held.tell() < hidden_states.nbytes / 10
    assert not capture.logits.requires_grad


def test_removes_hooks_after_the_forward_and_after_an_error(layers) -> None:
    probes = {4: _probe(0), 5: _probe(1)}

    with _capture(probes, [0, 1]).capture_context(layers):
        assert _num_hooks(layers) == 2
    assert _num_hooks(layers) == 0

    with pytest.raises(RuntimeError, match="forward failed"):
        with _capture(probes, [0, 1]).capture_context(layers):
            raise RuntimeError("forward failed")
    assert _num_hooks(layers) == 0


@pytest.mark.parametrize(
    "shape",
    [
        (MICRO_BATCH_SIZE, SEQ_LENGTH, HIDDEN_SIZE),  # batch first
        (MICRO_BATCH_SIZE * SEQ_LENGTH, 1, HIDDEN_SIZE),  # packed
        (SEQ_LENGTH // 2, MICRO_BATCH_SIZE, HIDDEN_SIZE),  # sequence-parallel shard
        (SEQ_LENGTH, MICRO_BATCH_SIZE, 2 * HIDDEN_SIZE),  # widened residual stream
    ],
)
def test_rejects_other_hidden_state_layouts(layers, shape) -> None:
    with pytest.raises(ValueError, match="unpacked"):
        with _capture({5: _probe(0)}, [0, 1]).capture_context(layers):
            _run(layers, torch.zeros(shape))


def test_reads_the_second_last_marked_token() -> None:
    hidden_states = torch.arange(SEQ_LENGTH * HIDDEN_SIZE, dtype=torch.float32)
    hidden_states = hidden_states.view(SEQ_LENGTH, 1, HIDDEN_SIZE).expand(-1, 2, -1)
    probe_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 0],  # reads index 3
            [1, 1, 0, 0, 0, 0],  # starts the row, reads index 0
            [0, 0, 0, 0, 1, 1],  # ends the row, reads index 4
            [0, 0, 0, 0, 0, 1],  # one token
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    layers = nn.ModuleList([_DecoderLayer(1, returns_tuple=False)])
    capture = ProbeLogitCapture(
        {1: _probe(0)},
        probe_mask=probe_mask,
        seq_length=SEQ_LENGTH,
        micro_batch_size=MICRO_BATCH_SIZE,
        device=torch.device("cpu"),
    )

    with capture.capture_context(layers):
        for _ in range(3):
            _run(layers, hidden_states)

    assert capture.is_valid.tolist() == [True, True, True, False, False, False]
    expected = _probe(0).logits(hidden_states[[3, 0, 4], 0] + 1)
    torch.testing.assert_close(capture.logits[0, :3], expected)


def test_counts_both_layers_that_share_a_number() -> None:
    layers = nn.ModuleList([_DecoderLayer(5, returns_tuple=False) for _ in range(2)])
    capture = _capture({5: _probe(0)}, [0, 1])

    with capture.capture_context(layers):
        _run(layers, torch.ones(SEQ_LENGTH, MICRO_BATCH_SIZE, HIDDEN_SIZE))

    assert capture.row_counts.tolist() == [[2, 2]]
