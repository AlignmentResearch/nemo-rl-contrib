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

"""Score rollouts with frozen linear probes during the policy's forward. Worker side."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from megatron.core.parallel_state import (
    get_pipeline_model_parallel_group,
    get_pipeline_model_parallel_world_size,
)
from megatron.core.utils import unwrap_model
from torch import nn

from nemo_rl.models.megatron.probe.capture import ProbeLogitCapture
from nemo_rl.models.megatron.probe.checkpoint import load_linear_probes
from nemo_rl.models.megatron.probe.config import ProbeConfig


class ProbeScorer:
    """Frozen linear probes held by a policy worker, outside its model and optimizer."""

    def __init__(self, config: ProbeConfig, *, hidden_size: int, device: torch.device):
        self._device = device
        self._probes = load_linear_probes(
            Path(config.checkpoint_dir),
            layers=config.layers,
            hidden_size=hidden_size,
            device=device,
        )

    @contextmanager
    def capture(
        self,
        model: nn.Module,
        *,
        positions: torch.Tensor,
        seq_length: int,
        micro_batch_size: int,
    ) -> Iterator[ProbeLogitCapture]:
        """Capture probe logits while the body runs one batch through ``model``.

        Args:
            model: This pipeline stage's (possibly wrapped) model.
            positions: ``[B]`` sequence index of the probed token of each row, in
                the order the micro-batch iterator yields the rows.
            seq_length: Padded sequence length the decoder runs at.
            micro_batch_size: Rows in each micro-batch.

        Yields:
            The capture to pass to :meth:`scores` once the forward has finished.
        """
        capture = ProbeLogitCapture(
            self._probes,
            positions=positions,
            seq_length=seq_length,
            micro_batch_size=micro_batch_size,
            device=self._device,
        )
        with capture.capture_context(unwrap_model(model).decoder.layers):
            yield capture

    def scores(self, capture: ProbeLogitCapture) -> torch.Tensor:
        """Average each row's per-layer probabilities. Collective over pipeline stages.

        Args:
            capture: This stage's capture of a finished forward.

        Returns:
            ``[B]`` float32 scores in batch order, the same on every stage.

        Raises:
            RuntimeError: If any layer did not score every row on exactly one stage.
            ValueError: If a probed hidden state gave a non-finite logit.
        """
        logits, row_counts = _sum_over_pipeline_stages(
            torch.stack([capture.logits, capture.row_counts])
        )
        scored_once = (row_counts == 1).all(dim=1).tolist()
        if not all(scored_once):
            counts = {
                layer: sorted(set(layer_counts.int().tolist()))
                for layer, layer_counts, once in zip(
                    self._probes, row_counts, scored_once
                )
                if not once
            }
            raise RuntimeError(
                "Each probed layer must score every row on exactly one pipeline "
                f"stage; times each row was scored, by layer: {counts}."
            )
        if not logits.isfinite().all():
            raise ValueError("A probe logit is not finite.")
        return logits.sigmoid().mean(dim=0)


def _sum_over_pipeline_stages(tensor: torch.Tensor) -> torch.Tensor:
    """Sum in place, so that any stage can own a layer the others left at zero."""
    if get_pipeline_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(tensor, group=get_pipeline_model_parallel_group())
    return tensor
