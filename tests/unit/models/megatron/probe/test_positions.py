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

import torch

from nemo_rl.models.megatron.probe.positions import select_probe_positions


def test_selects_the_second_last_token_of_the_final_turn() -> None:
    token_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 0, 0],  # one turn, then padding
            [0, 1, 1, 0, 1, 1, 0],  # two turns around an environment message
            [1, 1, 0, 0, 0, 0, 0],  # a turn that starts the row
            [0, 0, 0, 0, 0, 1, 1],  # a turn that ends the row
        ]
    )

    positions, is_valid = select_probe_positions(token_mask)

    assert positions.dtype == torch.int64
    assert positions.tolist() == [3, 4, 0, 5]
    assert is_valid.all()


def test_never_reads_a_turn_before_the_final_one() -> None:
    token_mask = torch.tensor(
        [
            [0, 1, 1, 0, 0, 1, 0],  # a one-token final turn after a longer one
            [0, 1, 0, 1, 0, 0, 0],  # only one-token turns
            [1, 0, 0, 0, 0, 0, 0],  # one token that starts the row
            [0, 0, 0, 0, 0, 0, 0],  # nothing generated
            [0, 1, 1, 0, 0, 0, 0],
        ]
    )

    positions, is_valid = select_probe_positions(token_mask)

    assert is_valid.tolist() == [False, False, False, False, True]
    assert positions[4] == 1
    # Invalid rows are still indexed by the hook, so their index must be in range.
    assert ((positions >= 0) & (positions < token_mask.shape[1])).all()
