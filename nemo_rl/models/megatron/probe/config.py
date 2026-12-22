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

"""Config of the frozen probe that scores rollouts during the log-probability forward.

The driver reads this module, so it imports no backend.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, NonNegativeInt

ProbePosition = Literal["last_generated_token", "second_last_generated_token"]


class ProbeConfigDisabled(BaseModel, extra="allow"):
    """A disabled ``policy.megatron_cfg.probe`` block; its other keys are kept unread."""

    enabled: Literal[False]


class ProbeConfig(BaseModel, extra="forbid"):
    """``policy.megatron_cfg.probe``: score each rollout with frozen linear probes."""

    enabled: Literal[True]
    # Directory holding probe_metadata.json and one layer_<L>/ per probed layer.
    checkpoint_dir: str
    # 0-based decoder blocks whose sigmoids are averaged into the score. None
    # reads the checkpoint's own layer_rule.used_layers.
    layers: Annotated[list[NonNegativeInt], Field(min_length=1)] | None = None
    # The one token read per rollout. The default is the token before the closing
    # end-of-turn token, which is what the published linear probes are trained on.
    position: ProbePosition = "second_last_generated_token"
