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

"""Locate the output of a Hugging Face decoder block among Megatron's decoder layers."""

from collections.abc import Collection

from transformers import PretrainedConfig

# Megatron layers per Hugging Face block, by the text config's model_type. List a family
# only after checking its Megatron-Bridge parameter mapping: hybrid families differ.
_MEGATRON_LAYERS_PER_BLOCK = {
    "gemma3_text": 1,
    "gpt_oss": 1,
    "llama": 1,
    "nemotron_h": 1,
    "qwen2": 1,
    "qwen3": 1,
    "qwen3_moe": 1,
    # Bridge splits each block into a mixer layer and a feed-forward layer.
    "qwen3_5_moe_text": 2,
    "qwen3_5_text": 2,
}


def block_output_layer_numbers(
    blocks: Collection[int], *, hf_config: PretrainedConfig, num_megatron_layers: int
) -> list[int]:
    """Return the ``layer_number`` of the Megatron layer that completes each block.

    Args:
        blocks: 0-based Hugging Face decoder blocks.
        hf_config: Config of the Hugging Face model the policy was converted from.
        num_megatron_layers: Decoder layers of the whole Megatron model.

    Returns:
        1-based Megatron layer numbers, in the order of ``blocks``.

    Raises:
        ValueError: If the layout of the model family is unknown or has changed, or if
            the model has fewer blocks than requested.
    """
    text_config = hf_config.get_text_config()
    model_type, num_blocks = text_config.model_type, text_config.num_hidden_layers
    if model_type not in _MEGATRON_LAYERS_PER_BLOCK:
        raise ValueError(
            "policy.megatron_cfg.probe does not know which Megatron layer completes a "
            f"decoder block of model_type={model_type!r}; known families: "
            f"{sorted(_MEGATRON_LAYERS_PER_BLOCK)}."
        )
    layers_per_block = _MEGATRON_LAYERS_PER_BLOCK[model_type]
    if num_megatron_layers != layers_per_block * num_blocks:
        raise ValueError(
            f"Expected {layers_per_block} Megatron layer(s) for each of the {num_blocks} "
            f"{model_type} decoder blocks; the model has {num_megatron_layers} layers."
        )
    missing = [block for block in blocks if not 0 <= block < num_blocks]
    if missing:
        raise ValueError(
            f"The probe reads decoder blocks {missing}, but the policy has only "
            f"{num_blocks} blocks."
        )
    return [layers_per_block * (block + 1) for block in blocks]
