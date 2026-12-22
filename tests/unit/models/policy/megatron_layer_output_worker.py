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

"""A Megatron policy worker for tests that need the hidden states of whole layers."""

import ray
import torch
from megatron.core.utils import unwrap_model

from nemo_rl.models.policy.workers.megatron_policy_worker import (
    MegatronPolicyWorkerImpl,
)


@ray.remote
class LayerOutputWorker(MegatronPolicyWorkerImpl):  # pragma: no cover
    """Policy worker that can also keep the full output of each decoder layer."""

    def keep_layer_outputs(self) -> None:
        self._layer_outputs = {
            layer.layer_number: [] for layer in unwrap_model(self.model).decoder.layers
        }

        def keep(layer, _args, output):
            self._layer_outputs[layer.layer_number].append(output[0].cpu())

        self._layer_hooks = [
            layer.register_forward_hook(keep)
            for layer in unwrap_model(self.model).decoder.layers
        ]

    def pop_layer_outputs(self) -> dict[int, torch.Tensor]:
        """Return ``[B, S, H]`` outputs by ``layer_number`` and remove the hooks."""
        for hook in self._layer_hooks:
            hook.remove()
        return {
            number: torch.cat(outputs, dim=1).transpose(0, 1)
            for number, outputs in self._layer_outputs.items()
        }
