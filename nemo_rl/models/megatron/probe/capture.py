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
        probe_mask: torch.Tensor,
        seq_length: int,
        micro_batch_size: int,
        device: torch.device,
    ):
        """Prepare the capture of one batch.

        Args:
            probes: The probe of each Megatron decoder layer, by ``layer_number``.
            probe_mask: ``[B, S]`` mask of the tokens the probe may read, with rows in
                the order the micro-batch iterator yields them.
            seq_length: Padded sequence length the decoder runs at.
            micro_batch_size: Rows in each micro-batch.
            device: Device of the model and the probes.
        """
        # Published linear probes read the second-last token of an answer, the one
        # before end-of-turn. argmax gives rows without one an unused index of 0.
        mask = probe_mask.bool().to(device)
        is_probed = mask & (mask.flip(1).cumsum(dim=1).flip(1) == 2)
        self.is_valid = is_probed.any(dim=1)
        self._probes = probes
        self._positions = is_probed.int().argmax(dim=1)
        self._seq_length = seq_length
        self._micro_batch_size = micro_batch_size
        self._micro_batch_rows = torch.arange(micro_batch_size, device=device)
        self.logits = torch.zeros(
            len(probes), len(probe_mask), dtype=torch.float32, device=device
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
            probed = hidden_states.detach()[
                self._positions[rows], self._micro_batch_rows
            ]
            self.logits[probe_index, rows] = probe.logits(probed)
            self.row_counts[probe_index, rows] += 1
            next_row = rows.stop

        return hook
