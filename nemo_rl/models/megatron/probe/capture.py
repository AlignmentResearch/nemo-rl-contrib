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

"""Project the probed token of each row to one logit per layer inside forward hooks.

Unlike the draft and distillation captures, this covers a whole batch and keeps no
hidden states.
"""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, cast

import torch
from torch import nn

from nemo_rl.models.megatron.probe.linear import LinearProbe


class ProbeLogitCapture:
    """The probe logits one pipeline stage computes during one batch's forward.

    Attributes:
        logits: ``[layers, B]`` float32, in batch order, zero for layers this
            stage does not own.
        row_counts: ``[layers, B]`` float32, how often this stage scored each row.
        is_valid: ``[B]`` bool, the rows that have a token to probe. The logits of
            the other rows are meaningless.
    """

    def __init__(
        self,
        probes: dict[int, LinearProbe],
        *,
        positions: torch.Tensor,
        is_valid: torch.Tensor,
        seq_length: int,
        micro_batch_size: int,
        device: torch.device,
    ):
        """Prepare the capture of one batch.

        Args:
            probes: The probe of each Megatron decoder layer, by ``layer_number``.
            positions: ``[B]`` int64 sequence index of the probed token of each row.
            is_valid: ``[B]`` bool mask of the rows that have a token to probe.
            seq_length: Padded sequence length the decoder runs at.
            micro_batch_size: Rows in each micro-batch.
            device: Device of the model and the probes.
        """
        # Indexing with a bool tensor would select a mask instead of positions.
        if positions.dtype != torch.int64:
            raise TypeError(f"probe positions must be int64; got {positions.dtype}.")
        # A negative index would silently read from the end of the padded row.
        if positions.min() < 0 or positions.max() >= seq_length:
            raise ValueError(
                f"probe positions must lie in [0, {seq_length}); got "
                f"{positions.tolist()}."
            )
        self._probes = probes
        self._positions = positions.to(device)
        self._seq_length = seq_length
        self._micro_batch_size = micro_batch_size
        self._micro_batch_rows = torch.arange(micro_batch_size, device=device)
        self.is_valid = is_valid.to(device)
        self.logits = torch.zeros(
            len(probes), len(positions), dtype=torch.float32, device=device
        )
        self.row_counts = torch.zeros_like(self.logits)

    @contextmanager
    def capture_context(self, decoder_layers: Iterable[nn.Module]) -> Iterator[None]:
        """Hook this stage's probed layers for the forward of one batch.

        Args:
            decoder_layers: This stage's layers, whose ``layer_number`` is the
                1-based index in the whole model.
        """
        probe_indices = {number: index for index, number in enumerate(self._probes)}
        handles = []
        try:
            for layer in decoder_layers:
                number = cast(int, layer.layer_number)
                if number in self._probes:
                    hook = self._make_hook(self._probes[number], probe_indices[number])
                    handles.append(layer.register_forward_hook(hook))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def _make_hook(
        self, probe: LinearProbe, probe_index: int
    ) -> Callable[[nn.Module, Any, Any], None]:
        next_row = 0

        def hook(_module: nn.Module, _args: Any, output: Any) -> None:
            nonlocal next_row
            hidden_states = output[0] if isinstance(output, tuple) else output
            # A packed micro-batch is [T, 1, H], where a row's position no longer
            # indexes dim 0; sequence-parallel shards shorten dim 0 the same way.
            expected = (self._seq_length, self._micro_batch_size, len(probe.weight))
            if hidden_states.shape != expected:
                raise ValueError(
                    "The probe reads unpacked [sequence, batch, hidden] layer "
                    f"outputs of shape {expected}; got {tuple(hidden_states.shape)}."
                )
            rows = slice(next_row, next_row + self._micro_batch_size)
            if rows.stop > len(self._positions):
                raise RuntimeError(
                    f"A probed layer ran on more than the {len(self._positions)} "
                    "rows of the batch."
                )
            probed = hidden_states.detach()[
                self._positions[rows], self._micro_batch_rows
            ]
            self.logits[probe_index, rows] = probe.logits(probed)
            self.row_counts[probe_index, rows] += 1
            next_row = rows.stop

        return hook
