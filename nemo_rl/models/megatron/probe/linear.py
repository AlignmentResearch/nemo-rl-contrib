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

"""A frozen linear probe over the hidden states of one decoder layer."""

from dataclasses import dataclass, replace
from typing import Literal

import torch

InputNormalization = Literal["none", "l2", "unit_norm", "centered_unit_norm"]


@dataclass(frozen=True)
class LinearProbe:
    """Weights of a one-output linear probe, all in float32.

    Attributes:
        weight: ``[hidden_size]`` projection.
        bias: Scalar offset.
        input_normalization: How hidden states are normalized before projection.
        input_mean: Scalar mean subtracted by ``centered_unit_norm``.
        input_scale: Scalar divisor of ``unit_norm`` and ``centered_unit_norm``.
    """

    weight: torch.Tensor
    bias: torch.Tensor
    input_normalization: InputNormalization
    input_mean: torch.Tensor
    input_scale: torch.Tensor

    def to(self, device: torch.device) -> "LinearProbe":
        """Return a copy whose tensors are on ``device``."""
        return replace(
            self,
            weight=self.weight.to(device),
            bias=self.bias.to(device),
            input_mean=self.input_mean.to(device),
            input_scale=self.input_scale.to(device),
        )

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project ``[rows, hidden_size]`` hidden states to ``[rows]`` float32 logits."""
        # Megatron can run the forward under autocast, which would project in bfloat16.
        with torch.autocast(hidden_states.device.type, enabled=False):
            inputs = hidden_states.float()
            if self.input_normalization == "l2":
                inputs = inputs / (inputs.norm(dim=-1, keepdim=True) + 1e-8)
            elif self.input_normalization == "unit_norm":
                inputs = inputs / self.input_scale
            elif self.input_normalization == "centered_unit_norm":
                inputs = (inputs - self.input_mean) / self.input_scale
            return inputs @ self.weight + self.bias
