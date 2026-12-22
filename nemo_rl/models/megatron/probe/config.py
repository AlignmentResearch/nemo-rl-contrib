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

from typing import Literal

from pydantic import BaseModel


class ProbeConfigDisabled(BaseModel, extra="allow"):
    """A disabled ``policy.megatron_cfg.probe`` block; its other keys are kept unread."""

    enabled: Literal[False]


class ProbeConfig(BaseModel, extra="forbid"):
    """``policy.megatron_cfg.probe``: score each rollout with frozen linear probes."""

    enabled: Literal[True]
    # Directory, readable on every policy worker, that holds probe_metadata.json and
    # one layer_<L>/ per trained layer. It also decides which token and layers are read.
    checkpoint_dir: str
