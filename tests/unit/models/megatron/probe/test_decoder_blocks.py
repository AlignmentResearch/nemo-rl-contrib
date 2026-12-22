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
from transformers import (
    LlamaConfig,
    MambaConfig,
    NemotronHConfig,
    PretrainedConfig,
    Qwen3_5Config,
    Qwen3_5TextConfig,
)

from nemo_rl.models.megatron.probe.decoder_blocks import block_output_layer_numbers


@pytest.mark.parametrize(
    "hf_config",
    [
        Qwen3_5TextConfig(num_hidden_layers=24),
        # The published Qwen3.5 checkpoints carry the vision-language config.
        Qwen3_5Config(text_config={"num_hidden_layers": 24}),
    ],
    ids=["text", "vision_language"],
)
def test_qwen35_block_ends_at_its_feed_forward_layer(hf_config) -> None:
    numbers = block_output_layer_numbers(
        [0, 7, 23], hf_config=hf_config, num_megatron_layers=48
    )

    # Block k is the 0-based layers 2k (mixer) and 2k + 1 (feed-forward).
    assert numbers == [2, 16, 48]


@pytest.mark.parametrize(
    "hf_config",
    [
        LlamaConfig(num_hidden_layers=4),
        # A hybrid whose Hugging Face blocks are already single mixers.
        NemotronHConfig(layers_block_type=["mamba", "moe", "attention", "moe"]),
    ],
    ids=["llama", "nemotron_h"],
)
def test_other_families_keep_one_layer_per_block(hf_config) -> None:
    numbers = block_output_layer_numbers(
        [3, 0], hf_config=hf_config, num_megatron_layers=4
    )

    assert numbers == [4, 1]


@pytest.mark.parametrize(
    ("hf_config", "num_megatron_layers", "match"),
    [
        (MambaConfig(num_hidden_layers=4), 4, "model_type='mamba'"),
        # An unsplit Qwen3.5 decoder, for which doubling would pick a wrong layer.
        (Qwen3_5TextConfig(num_hidden_layers=4), 4, "Expected 2 Megatron layer"),
        (LlamaConfig(num_hidden_layers=2), 2, r"blocks \[-1, 2\]"),
    ],
    ids=["unknown_family", "changed_layout", "outside_the_model"],
)
def test_rejects_models_it_cannot_translate(
    hf_config: PretrainedConfig, num_megatron_layers, match
) -> None:
    with pytest.raises(ValueError, match=match):
        block_output_layer_numbers(
            [-1, 1, 2], hf_config=hf_config, num_megatron_layers=num_megatron_layers
        )
