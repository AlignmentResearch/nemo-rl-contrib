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

import pytest
import torch

from nemo_rl.models.megatron.probe.linear import LinearProbe


@pytest.mark.parametrize(
    ("normalization", "expected"),
    [
        ("none", [3 * 1 + 4 * 2 + 0.5, 0 * 1 + 2 * 2 + 0.5]),
        ("l2", [(3 * 1 + 4 * 2) / 5 + 0.5, 2 * 2 / 2 + 0.5]),
        ("unit_norm", [(3 * 1 + 4 * 2) / 4 + 0.5, 2 * 2 / 4 + 0.5]),
        (
            "centered_unit_norm",
            [((3 - 1) * 1 + (4 - 1) * 2) / 4 + 0.5, ((0 - 1) + (2 - 1) * 2) / 4 + 0.5],
        ),
    ],
)
def test_logits_match_hand_computation(normalization, expected) -> None:
    probe = LinearProbe(
        weight=torch.tensor([1.0, 2.0]),
        bias=torch.tensor(0.5),
        input_normalization=normalization,
        input_mean=torch.tensor(1.0),
        input_scale=torch.tensor(4.0),
    )

    logits = probe.logits(torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.bfloat16))

    assert logits.dtype == torch.float32
    assert logits.tolist() == pytest.approx(expected)


@pytest.mark.parametrize("autocast", [False, True])
def test_projects_in_float32_inside_and_outside_autocast(autocast) -> None:
    probe = LinearProbe(
        weight=torch.full((256,), 1.001),
        bias=torch.tensor(-256.0),
        input_normalization="none",
        input_mean=torch.tensor(0.0),
        input_scale=torch.tensor(1.0),
    )

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        logit = probe.logits(torch.ones(1, 256, dtype=torch.bfloat16))

    # bfloat16 would round the weight to 1.0 and give a score of 0.5.
    assert logit.dtype == torch.float32
    assert logit.sigmoid().item() == pytest.approx(0.5636, abs=1e-4)


@pytest.mark.parametrize("normalization", ["none", "l2", "centered_unit_norm"])
def test_an_all_zero_hidden_state_has_no_logit(normalization) -> None:
    probe = LinearProbe(
        weight=torch.ones(2),
        bias=torch.tensor(0.5),
        input_normalization=normalization,
        input_mean=torch.tensor(1.0),
        input_scale=torch.tensor(4.0),
    )

    logits = probe.logits(torch.tensor([[0.0, 0.0], [0.0, 1.0]]))

    assert logits.isnan().tolist() == [True, False]
