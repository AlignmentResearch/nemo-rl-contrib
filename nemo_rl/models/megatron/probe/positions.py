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

"""Pick the one token per rollout that the probe reads. Runs on the driver."""

import torch

from nemo_rl.models.megatron.probe.config import ProbePosition

_GENERATED_TOKENS_FROM_END: dict[ProbePosition, int] = {
    "last_generated_token": 1,
    "second_last_generated_token": 2,
}


def select_probe_positions(
    token_mask: torch.Tensor, position: ProbePosition
) -> torch.Tensor:
    """Return the sequence index of the probed token of each row.

    Args:
        token_mask: ``[B, S]`` mask that is nonzero on generated tokens.
        position: Which generated token to read.

    Returns:
        ``[B]`` int64 indices into the sequence dimension.

    Raises:
        ValueError: If a row has too few generated tokens to hold the position.
    """
    from_end = _GENERATED_TOKENS_FROM_END[position]
    generated = token_mask.bool()
    generated_from_here = generated.flip(1).cumsum(dim=1).flip(1)
    selected = generated & (generated_from_here == from_end)
    has_position = selected.any(dim=1)
    if not has_position.all():
        rows = (~has_position).nonzero().flatten().tolist()
        raise ValueError(
            f"probe position {position!r} needs at least {from_end} generated "
            f"token(s) per row; rows {rows} have fewer."
        )
    return selected.int().argmax(dim=1)
