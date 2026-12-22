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

"""Probe scores of a real Megatron policy, against its own and the HF model's activations."""

import pytest
import torch
from transformers import LlamaForCausalLM

from nemo_rl.algorithms.grpo import (
    add_grpo_token_loss_masks_and_generation_logprobs,
    add_probe_masks,
)
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.ray_actor_environment_registry import (
    ACTOR_ENVIRONMENT_REGISTRY,
)
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.megatron.probe.config import ProbeConfig
from nemo_rl.models.policy.lm_policy import Policy
from tests.unit.models.megatron.probe.conftest import write_probe_checkpoint
from tests.unit.models.policy.test_megatron_worker import create_megatron_test_config

pytestmark = pytest.mark.mcore

POLICY_WORKER_FQN = (
    "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
)
LAYER_OUTPUT_WORKER_FQN = (
    "tests.unit.models.policy.megatron_layer_output_worker.LayerOutputWorker"
)

NUM_BLOCKS = 2
HIDDEN_SIZE = 64
# Tokens in each message of a row, which alternate between environment and model, and the
# token the probe should read. The third row ends in a one-token model turn.
MESSAGE_LENGTHS = [[10, 22], [5, 5, 4, 6, 3], [2, 4, 2, 1], [3, 11]]
POSITIONS = [30, 18, None, 12]


def _batch() -> BatchedDataDict:
    generator = torch.Generator().manual_seed(0)
    message_logs = []
    for lengths in MESSAGE_LENGTHS:
        message_log = []
        for index, length in enumerate(lengths):
            message = {
                "role": "assistant" if index % 2 else "user",
                "content": "",
                "token_ids": torch.randint(0, 32000, (length,), generator=generator),
            }
            if index % 2:
                message["generation_logprobs"] = torch.zeros(length)
            message_log.append(message)
        message_logs.append(message_log)
    add_grpo_token_loss_masks_and_generation_logprobs(message_logs)
    add_probe_masks(message_logs)
    flat, input_lengths = batched_message_log_to_flat_message(message_logs)
    return BatchedDataDict(
        {
            "input_ids": flat["token_ids"],
            "input_lengths": input_lengths,
            "token_mask": flat["token_loss_mask"],
            "probe_mask": flat["probe_mask"],
            "sample_mask": torch.ones(len(message_logs)),
        }
    )


@pytest.fixture
def probe_policy(request, tiny_llama_model_path, tmp_path, monkeypatch):
    """A probed policy on two GPUs: two pipeline stages, or two data-parallel ranks."""
    monkeypatch.setitem(
        ACTOR_ENVIRONMENT_REGISTRY,
        LAYER_OUTPUT_WORKER_FQN,
        ACTOR_ENVIRONMENT_REGISTRY[POLICY_WORKER_FQN],
    )
    checkpoint_dir = write_probe_checkpoint(
        tmp_path, trained_layers=(0, 1), hidden_size=HIDDEN_SIZE
    )
    config = create_megatron_test_config(tiny_llama_model_path, pp=request.param)
    config["worker_extension_cls_fqn"] = LAYER_OUTPUT_WORKER_FQN
    # The model fixture writes new random weights to the same path in every session.
    config["megatron_cfg"]["force_reconvert_from_hf"] = True
    config["megatron_cfg"]["probe"] = ProbeConfig(
        enabled=True, checkpoint_dir=str(checkpoint_dir)
    )
    tokenizer = get_tokenizer(config["tokenizer"])
    config["generation"] = configure_generation_config(config["generation"], tokenizer)
    cluster = RayVirtualCluster(
        name=f"test-megatron-probe-pp{request.param}",
        bundle_ct_per_node_list=[2],
        use_gpus=True,
        num_gpus_per_node=2,
        max_colocated_worker_groups=1,
    )
    policy = None
    try:
        policy = Policy(
            cluster=cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=False,
        )
        yield policy, checkpoint_dir
    finally:
        if policy is not None:
            policy.shutdown()
        cluster.shutdown()


@pytest.mark.timeout(300)
@pytest.mark.hf_gated
@pytest.mark.parametrize("probe_policy", [2, 1], indirect=True, ids=["pp2", "dp2"])
def test_probe_scores_match_the_layer_outputs(
    probe_policy, tiny_llama_model_path
) -> None:
    policy, checkpoint_dir = probe_policy
    data = _batch()
    policy.prepare_for_lp_inference()

    policy.run_all_workers_single_data("keep_layer_outputs")
    probed = policy.get_logprobs(data)
    by_worker = policy.run_all_workers_single_data("pop_layer_outputs")
    del data["probe_mask"]
    unprobed = policy.get_logprobs(data)

    # The probe leaves the log-probabilities alone.
    assert "probe_scores" not in unprobed
    assert torch.equal(probed["logprobs"], unprobed["logprobs"])

    # Pipeline stages hold different layers; data-parallel ranks hold different rows.
    layer_outputs = [
        torch.cat([outputs[number] for outputs in by_worker if number in outputs])
        for number in range(1, NUM_BLOCKS + 1)
    ]
    rows = [row for row, position in enumerate(POSITIONS) if position is not None]
    positions = [POSITIONS[row] for row in rows]
    probabilities = []
    for block, outputs in enumerate(layer_outputs):
        saved = torch.load(checkpoint_dir / f"layer_{block}" / "model.pt")
        inputs = outputs[rows, positions].float() / saved["input_scale"]
        logits = inputs @ saved["linear.weight"][0] + saved["linear.bias"]
        probabilities.append(logits.sigmoid())
    expected = torch.full((len(POSITIONS),), torch.nan)
    expected[rows] = torch.stack(probabilities).mean(dim=0)
    torch.testing.assert_close(
        probed["probe_scores"], expected, rtol=1e-5, atol=1e-6, equal_nan=True
    )

    # Megatron layer k + 1 is Hugging Face block k. Hooks read the blocks, because the
    # last entry of hidden_states has had the final norm applied.
    hf_model = LlamaForCausalLM.from_pretrained(
        tiny_llama_model_path, dtype=torch.float32
    ).eval()
    hf_outputs = []
    for block in hf_model.model.layers:
        block.register_forward_hook(
            lambda _block, _args, output: hf_outputs.append(
                output[0] if isinstance(output, tuple) else output
            )
        )
    with torch.no_grad():
        hf_states = hf_model(data["input_ids"], output_hidden_states=True).hidden_states
    assert torch.equal(hf_outputs[0], hf_states[1])
    sequence_length = data["input_ids"].shape[1]
    is_input = torch.arange(sequence_length) < data["input_lengths"][:, None]
    for outputs, hf_output in zip(layer_outputs, hf_outputs, strict=True):
        error = (outputs.float() - hf_output)[is_input].norm()
        # The two blocks of this model differ by about half of their norm.
        assert error < 1e-3 * hf_output[is_input].norm()
