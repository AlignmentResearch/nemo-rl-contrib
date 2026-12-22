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
from typing import Any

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
from nemo_rl.models.megatron.probe.linear import LinearProbe


def _text_decoder(model: nn.Module) -> nn.Module:
    """Return the decoder; multimodal models keep it under ``language_model``."""
    model = unwrap_model(model)
    return getattr(model, "language_model", model).decoder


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
        """Load the probes and find their layers. Collective over all ranks.

        Args:
            config: The enabled ``policy.megatron_cfg.probe`` block.
            model: This pipeline stage's (possibly wrapped) model.
            hf_config: Config of the Hugging Face model the policy was converted from.
            device: Device of the model.

        Raises:
            ValueError: If the checkpoint cannot be loaded or does not fit the model.
        """
        decoder = _text_decoder(model)
        # Replaying a layer's CUDA graph skips its forward hooks. A pretrained Bridge
        # config can turn graphs on when megatron_cfg.cuda_graph_impl is not set.
        if decoder.config.cuda_graph_impl != "none":
            raise ValueError(
                "policy.megatron_cfg.probe cannot read a model built with "
                f"cuda_graph_impl={decoder.config.cuda_graph_impl!r}. Set "
                "policy.megatron_cfg.cuda_graph_impl=none."
            )
        layer_numbers = [layer.layer_number for layer in decoder.layers]
        probes = _load_on_every_rank(
            Path(config.checkpoint_dir), hidden_size=decoder.config.hidden_size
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
        self._probes = {
            number: probe.to(device)
            for number, probe in zip(probed_numbers, probes.values())
        }

    @contextmanager
    def capture(
        self,
        model: nn.Module,
        *,
        probe_mask: torch.Tensor,
        seq_length: int,
        micro_batch_size: int,
    ) -> Iterator[ProbeLogitCapture]:
        """Capture probe logits while the body runs one batch through ``model``.

        Args:
            model: This pipeline stage's (possibly wrapped) model.
            probe_mask: ``[B, S]`` mask of the tokens the probe may read, with rows in
                the order the micro-batch iterator yields them.
            seq_length: Padded sequence length the decoder runs at.
            micro_batch_size: Rows in each micro-batch.

        Yields:
            The capture to pass to :meth:`scores` once the forward has finished.
        """
        capture = ProbeLogitCapture(
            self._probes,
            probe_mask=probe_mask,
            seq_length=seq_length,
            micro_batch_size=micro_batch_size,
            device=self._device,
        )
        with capture.capture_context(_text_decoder(model).layers):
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
            raise ValueError("The probe logit of a valid rollout is not finite.")
        return logits.sigmoid().mean(dim=0).masked_fill(~capture.is_valid, torch.nan)


def _load_on_every_rank(
    checkpoint_dir: Path, *, hidden_size: int
) -> dict[int, LinearProbe]:
    """Load on rank 0 and broadcast, so that ranks cannot hold different copies."""
    payload: list[Any] = [None, None]
    if torch.distributed.get_rank() == 0:
        try:
            payload[0] = load_linear_probes(checkpoint_dir, hidden_size=hidden_size)
        # The other ranks wait in the broadcast, so every failure has to reach it.
        except Exception as error:
            payload[1] = f"{type(error).__name__}: {error}"
    torch.distributed.broadcast_object_list(payload, src=0)
    probes, error_message = payload
    if error_message is not None:
        raise ValueError(f"Rank 0 could not load {checkpoint_dir}: {error_message}")
    return probes


def _sum_over_pipeline_stages(tensor: torch.Tensor) -> torch.Tensor:
    """Sum in place, so that any stage can own a layer the others left at zero."""
    if get_pipeline_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(tensor, group=get_pipeline_model_parallel_group())
    return tensor
