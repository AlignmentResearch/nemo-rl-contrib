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

"""Which configs accept ``policy.megatron_cfg.probe``."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from pydantic import BaseModel

from nemo_rl.algorithms.distillation import MasterConfig as DistillationMasterConfig
from nemo_rl.algorithms.dpo import MasterConfig as DPOMasterConfig
from nemo_rl.algorithms.grpo import MasterConfig as GRPOMasterConfig
from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
from nemo_rl.algorithms.sft import MasterConfig as SFTMasterConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig as SingleControllerMasterConfig,
)
from nemo_rl.config import EntryPoint, validate_config
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)

CONFIGS_DIR = Path(__file__).resolve().parents[4] / "examples" / "configs"

register_omegaconf_resolvers()


PROBE = "{checkpoint_dir: /probe}"
TEACHERS = "on_policy_distillation.non_colocated_teachers"


def _validate(
    config_name: str,
    overrides: list[str],
    *,
    entrypoint: EntryPoint,
    config_type: type[BaseModel],
) -> None:
    config = parse_hydra_overrides(load_config(CONFIGS_DIR / config_name), overrides)
    validate_config(
        OmegaConf.to_container(config, resolve=True),
        entrypoint=entrypoint,
        config_type=config_type,
    )


def _validate_grpo_with_probe(*overrides: str) -> None:
    _validate(
        "grpo_math_1B_megatron.yaml",
        [
            f"policy.megatron_cfg.probe={PROBE}",
            # Packing is on in the base config.
            "policy.sequence_packing.enabled=false",
            *overrides,
        ],
        entrypoint=EntryPoint.GRPO,
        config_type=GRPOMasterConfig,
    )


@pytest.mark.parametrize("pipeline_size", [1, 2])
def test_accepts_the_probe_in_synchronous_grpo(pipeline_size) -> None:
    _validate_grpo_with_probe(
        f"policy.megatron_cfg.pipeline_model_parallel_size={pipeline_size}"
    )


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        (["policy.sequence_packing.enabled=true"], "policy.sequence_packing.enabled"),
        (["policy.dynamic_batching.enabled=true"], "policy.dynamic_batching.enabled"),
        (
            ["policy.megatron_cfg.context_parallel_size=2"],
            "policy.megatron_cfg.context_parallel_size",
        ),
        (
            ["policy.megatron_cfg.tensor_model_parallel_size=2"],
            "policy.megatron_cfg.tensor_model_parallel_size",
        ),
        (
            ["policy.megatron_cfg.cuda_graph_impl=local"],
            "policy.megatron_cfg.cuda_graph_impl",
        ),
        (["++policy.is_vlm=true"], "policy.is_vlm"),
        (["loss_fn.force_on_policy_ratio=true"], "loss_fn.force_on_policy_ratio"),
        (
            [
                "grpo.async_grpo.enabled=true",
                "policy.generation.vllm_cfg.async_engine=true",
                "policy.generation.colocated.enabled=false",
                "policy.generation.colocated.resources.gpus_per_node=1",
                "cluster.gpus_per_node=2",
                "loss_fn.use_importance_sampling_correction=true",
            ],
            "grpo.async_grpo.enabled",
        ),
        (
            [
                "policy.megatron_cfg.enabled=false",
                "policy.automodel_cfg.enabled=true",
            ],
            "using Automodel for policy",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_rejects_grpo_settings_the_probe_cannot_read(overrides, key) -> None:
    with pytest.raises(ValueError, match="megatron_cfg.probe") as error:
        _validate_grpo_with_probe(*overrides)

    assert key in str(error.value)


@pytest.mark.parametrize(
    ("config_name", "entrypoint", "config_type", "path"),
    [
        ("dpo.yaml", EntryPoint.DPO, DPOMasterConfig, "policy"),
        ("sft.yaml", EntryPoint.SFT, SFTMasterConfig, "policy"),
        ("ppo_math_1B_megatron.yaml", EntryPoint.PPO, PPOMasterConfig, "policy"),
        ("ppo_math_1B_megatron.yaml", EntryPoint.PPO, PPOMasterConfig, "value"),
        (
            "distillation_math_megatron.yaml",
            EntryPoint.DISTILLATION,
            DistillationMasterConfig,
            "teacher",
        ),
        (
            "grpo_math_1B_megatron_single_controller.yaml",
            EntryPoint.SINGLE_CONTROLLER,
            SingleControllerMasterConfig,
            "policy",
        ),
        ("grpo_math_1B_megatron.yaml", EntryPoint.NONE, GRPOMasterConfig, "policy"),
    ],
)
def test_rejects_the_probe_where_nothing_logs_it(
    config_name, entrypoint, config_type, path
) -> None:
    probe = f"{path}.megatron_cfg.probe"
    overrides = [
        f"++{probe}={PROBE}",
        # Some of these configs default to Automodel.
        f"++{path}.megatron_cfg.enabled=true",
        f"++{path}.automodel_cfg.enabled=false",
    ]

    with pytest.raises(ValueError, match=probe):
        _validate(
            config_name, overrides, entrypoint=entrypoint, config_type=config_type
        )


def test_rejects_the_probe_in_the_reward_model_environment() -> None:
    with pytest.raises(ValueError, match="env.reward_model.megatron_cfg.probe"):
        _validate(
            "grpo_math_1B_megatron.yaml",
            [
                "++env.reward_model=${policy}",
                f"policy.megatron_cfg.probe={PROBE}",
                "policy.sequence_packing.enabled=false",
            ],
            entrypoint=EntryPoint.GRPO,
            config_type=GRPOMasterConfig,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"default_teacher_cfg.megatron_cfg_overrides.probe": PROBE},
        # Unknown keys of these blocks join megatron_cfg_overrides.
        {"default_teacher_cfg.probe": PROBE},
        {"teacher_overrides.math.megatron_cfg_overrides.probe": PROBE},
        # The alias drops the null of the default block, which restores the probe.
        {
            "default_teacher_cfg.probe": PROBE,
            "default_teacher_cfg.megatron_cfg_overrides.probe": "null",
            "teacher_overrides.default_teacher.megatron_cfg_overrides.use_fused_linear_logprobs": "false",
        },
    ],
    ids=["nested", "extra_key", "alias", "restored_by_alias"],
)
def test_rejects_the_probe_on_a_non_colocated_teacher(overrides, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/hf")  # The recipe's data paths interpolate it.
    with pytest.raises(ValueError, match=r"a probe in .*non_colocated_teachers"):
        _validate(
            "recipes/llm/mopd-qwen3-1.7b-3n8g-megatron-pack.yaml",
            [f"++{TEACHERS}.{key}={value}" for key, value in overrides.items()],
            entrypoint=EntryPoint.GRPO,
            config_type=GRPOMasterConfig,
        )
