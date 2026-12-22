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

"""Pick the one token per rollout that the probe reads."""

import torch


def select_probe_positions(
    token_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the second-last token of each row's final generated turn.

    Args:
        token_mask: ``[B, S]`` mask that is nonzero on generated tokens.

    Returns:
        ``[B]`` int64 sequence indices, and a ``[B]`` bool mask of the rows that have
        such a token. A row whose final turn is shorter gets an arbitrary valid index.
    """
    generated = token_mask.bool()
    rows = torch.arange(len(generated), device=generated.device)
    # argmax returns the first maximum, so on the flipped mask it finds the last token.
    last = generated.shape[1] - 1 - generated.flip(1).int().argmax(dim=1)
    positions = (last - 1).clamp(min=0)
    # A gap before the last token means the second-last one belongs to an earlier turn.
    is_valid = (last > 0) & generated[rows, positions]
    return positions, is_valid
