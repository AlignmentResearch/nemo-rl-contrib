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

import re

import pytest
import torch

from nemo_rl.models.megatron.probe.positions import select_probe_positions


@pytest.mark.parametrize(
    ("position", "expected"),
    [("last_generated_token", [4, 5]), ("second_last_generated_token", [3, 2])],
)
def test_selects_generated_token_counted_from_the_end(position, expected) -> None:
    token_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 0, 0],  # one turn, then padding
            [0, 1, 1, 0, 0, 1, 0],  # two turns around an environment message
        ]
    )

    positions = select_probe_positions(token_mask, position)

    assert positions.tolist() == expected


@pytest.mark.parametrize(
    ("position", "bad_rows"),
    [("last_generated_token", [2]), ("second_last_generated_token", [1, 2])],
)
def test_rejects_rows_without_enough_generated_tokens(position, bad_rows) -> None:
    token_mask = torch.tensor([[0, 1, 1], [0, 1, 0], [0, 0, 0]])

    with pytest.raises(ValueError, match=re.escape(f"rows {bad_rows} have fewer")):
        select_probe_positions(token_mask, position)
