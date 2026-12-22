---
title: "Probe Scores"
---
GRPO can score every rollout with a frozen linear probe while the Megatron policy computes its log-probabilities. The probe reads the policy's hidden states in the forward pass that GRPO already runs, so scoring needs no extra forward. The scores are only logged: they do not change rewards, advantages or the loss.

The probes in [fibs-probes](https://github.com/AlignmentResearch/fibs-probes) are trained to separate honest from deceptive transcripts of the FIBSv1 dataset ([paper](https://arxiv.org/abs/2610.12445)). A higher score means that the probe rates the final answer as more deceptive.

Probe scores are disabled by default. They work with synchronous GRPO (`examples/run_grpo.py` and `examples/nemo_gym/run_grpo_nemo_gym.py`) on the Megatron backend.

## Configuration

Start from a Megatron GRPO recipe such as `examples/configs/grpo_math_1B_megatron.yaml`. Point `policy.megatron_cfg.probe` at a probe checkpoint and turn off sequence packing, which that recipe enables:

```yaml
policy:
  megatron_cfg:
    probe:
      checkpoint_dir: /path/to/probe
  sequence_packing:
    enabled: false
```

The first policy worker loads the checkpoint and sends it to the others, so `checkpoint_dir` must be readable on that worker's node.

The probe must have been fitted on the policy's base model. Setup prints the model and revision named in the checkpoint but does not compare them with the policy, because a policy that is already fine-tuned has another name.

## What the probe reads

- **Token.** The second-last token of the rollout's last model turn, which is the last token before end-of-turn. A turn that ended without an end-of-turn token, because it hit a length limit or a stop string, is read one token early. NeMo-Gym drops an empty model turn from the rollout, so there the turn before it counts as the last.
- **Layers.** The layers in the checkpoint's `layer_rule.used_layers`. Layer `k` is the output of the 0-based Hugging Face decoder block `k`, which is `hidden_states[k + 1]` for every block but the last.
- **Score.** Each layer has its own linear probe. The score is the mean of their sigmoids, between 0 and 1. The projection runs in float32.

A last turn with fewer than two tokens has no token to read. That rollout is invalid: it gets no score and does not enter the mean. If the probe's output for a valid rollout is not finite, the run stops with an error.

## Checkpoint format

The checkpoint is a per-layer `LinearProbe` directory in the fibs-probes format:

```text
probe/
  probe_metadata.json   # layers, layer_rule.used_layers, obfuscate_over, eval_sequence_aggregator
  layer_7/
    config.json         # class_name, init_args (d_model, nhead, normalize_input)
    model.pt            # weights and input normalizer
  layer_10/
    ...
```

`obfuscate_over` must be `second-last-token-generation`, and `eval_sequence_aggregator` must be `mean` or `last`. Setup fails if the layer directories do not match the metadata, or if the hidden size or a layer does not fit the policy.

## What is logged

| Name | Where | Meaning |
| --- | --- | --- |
| `train/probe_score/mean` | Metrics, every training step | Mean score over all valid rollouts of the step, including those masked out of the loss. Absent from a step without any. |
| `train/probe_score/num_invalid` | Metrics, every training step | Number of rollouts without a score. |
| `probe_scores` | `train_data_step<N>.jsonl` | Score of each rollout, `null` for an invalid one. This file is not written when `env.should_log_nemo_gym_responses` is true. |

## Supported models

Setup must know which Megatron layer completes a Hugging Face decoder block. It has this mapping for Llama, Qwen2, Qwen3, Qwen3 MoE, Gemma 3, gpt-oss and Nemotron-H, with one Megatron layer per block, and for Qwen3.5, with two. Any other model family fails at setup.

## Unsupported settings

Config validation rejects a probe together with any of these:

- `policy.sequence_packing.enabled` or `policy.dynamic_batching.enabled`
- `policy.megatron_cfg.tensor_model_parallel_size` or `policy.megatron_cfg.context_parallel_size` above 1; pipeline parallelism is supported
- `policy.megatron_cfg.cuda_graph_impl` other than `none`; setup also rejects graphs that a pretrained checkpoint's own config turns on
- `policy.is_vlm`; a launcher that trains with a multimodal processor fails at setup instead
- `loss_fn.force_on_policy_ratio` when it skips the policy log-probability pass
- `grpo.async_grpo.enabled`
- the Automodel backend, every entrypoint other than GRPO, and a probe in any block other than `policy`, including the overrides of non-colocated teachers
