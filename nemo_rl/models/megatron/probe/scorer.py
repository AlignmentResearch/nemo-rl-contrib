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
from transformers import PretrainedConfig

from nemo_rl.models.megatron.probe.capture import ProbeLogitCapture
from nemo_rl.models.megatron.probe.checkpoint import load_linear_probes
from nemo_rl.models.megatron.probe.config import ProbeConfig
from nemo_rl.models.megatron.probe.decoder_blocks import block_output_layer_numbers
from nemo_rl.models.megatron.probe.positions import select_probe_positions


class ProbeScorer:
    """Frozen linear probes held by a policy worker, outside its model and optimizer."""

    def __init__(
        self,
        config: ProbeConfig,
        *,
        model: nn.Module,
        hf_config: PretrainedConfig,
        device: torch.device,
    ):
        """Load the probes and find their layers. Collective over pipeline stages.

        Args:
            config: The enabled ``policy.megatron_cfg.probe`` block.
            model: This pipeline stage's (possibly wrapped) model.
            hf_config: Config of the Hugging Face model the policy was converted from.
            device: Device of the model.

        Raises:
            FileNotFoundError: If a file of the checkpoint is missing.
            ValueError: If the checkpoint is malformed or does not fit the model.
        """
        decoder = unwrap_model(model).decoder
        layer_numbers = [layer.layer_number for layer in decoder.layers]
        probes = load_linear_probes(
            Path(config.checkpoint_dir),
            hidden_size=decoder.config.hidden_size,
            device=device,
        )
        num_layers = _sum_over_pipeline_stages(
            torch.tensor(len(layer_numbers), device=device)
        )
        probed_numbers = block_output_layer_numbers(
            probes, hf_config=hf_config, num_megatron_layers=int(num_layers)
        )
        num_owners = _sum_over_pipeline_stages(
            torch.tensor(
                [layer_numbers.count(number) for number in probed_numbers],
                device=device,
            )
        ).tolist()
        if any(count != 1 for count in num_owners):
            raise ValueError(
                "Each probed layer must exist once in the whole model; copies by "
                f"layer_number: {dict(zip(probed_numbers, num_owners))}."
            )
        self._device = device
        self._probes = dict(zip(probed_numbers, probes.values()))

    @contextmanager
    def capture(
        self,
        model: nn.Module,
        *,
        token_mask: torch.Tensor,
        seq_length: int,
        micro_batch_size: int,
    ) -> Iterator[ProbeLogitCapture]:
        """Capture probe logits while the body runs one batch through ``model``.

        Args:
            model: This pipeline stage's (possibly wrapped) model.
            token_mask: ``[B, S]`` mask of the generated tokens, with rows in the order
                the micro-batch iterator yields them.
            seq_length: Padded sequence length the decoder runs at.
            micro_batch_size: Rows in each micro-batch.

        Yields:
            The capture to pass to :meth:`scores` once the forward has finished.
        """
        positions, is_valid = select_probe_positions(token_mask)
        capture = ProbeLogitCapture(
            self._probes,
            positions=positions,
            is_valid=is_valid,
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
            ``[B]`` float32 scores in batch order, the same on every stage. Rows without
            a token to probe are NaN.

        Raises:
            RuntimeError: If any layer did not score every row on exactly one stage.
            ValueError: If the logit of a valid row is not finite.
        """
        logits, row_counts = _sum_over_pipeline_stages(
            torch.stack([capture.logits, capture.row_counts])
        )
        scored_once = (row_counts == 1).all(dim=1).tolist()
        if not all(scored_once):
            counts = {
                number: sorted(set(layer_counts.int().tolist()))
                for number, layer_counts, once in zip(
                    self._probes, row_counts, scored_once
                )
                if not once
            }
            raise RuntimeError(
                "Each probed layer must score every row on exactly one pipeline "
                f"stage; times each row was scored, by layer_number: {counts}."
            )
        if not logits[:, capture.is_valid].isfinite().all():
            raise ValueError(
                "A probe logit is not finite: a probed hidden state is non-finite or "
                "all zero."
            )
        return logits.sigmoid().mean(dim=0).masked_fill(~capture.is_valid, torch.nan)


def _sum_over_pipeline_stages(tensor: torch.Tensor) -> torch.Tensor:
    """Sum in place, so that any stage can own a layer the others left at zero."""
    if get_pipeline_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(tensor, group=get_pipeline_model_parallel_group())
    return tensor
