---
title: "Probe Scores"
---
GRPO can score every rollout with a frozen linear probe while the Megatron policy computes its log-probabilities. The probe reads the policy's hidden states in the forward pass that GRPO already runs, so scoring needs no extra forward. The scores are only logged: they do not change rewards, advantages or the loss.

Probe scores are disabled by default. They work with synchronous GRPO (`examples/run_grpo.py` and `examples/nemo_gym/run_grpo_nemo_gym.py`) on the Megatron backend.

## Configuration

Point `policy.megatron_cfg.probe` at a probe checkpoint and turn off sequence packing, which `examples/configs/grpo_math_1B.yaml` enables:

```yaml
policy:
  megatron_cfg:
    enabled: true
    probe:
      enabled: true
      checkpoint_dir: /path/to/probe
  sequence_packing:
    enabled: false
```

`checkpoint_dir` must be readable on every node that runs a policy worker.

## What the probe reads

- **Token.** The second-last token of the rollout's last model turn, which is the last token before end-of-turn. A turn that ended without an end-of-turn token, because it hit a length limit or a stop string, is read one token early. NeMo-Gym drops an empty model turn from the rollout, so there the turn before it counts as the last.
- **Layers.** The layers in the checkpoint's `layer_rule.used_layers`. Layer `k` is the output of the 0-based Hugging Face decoder block `k`, which is `hidden_states[k + 1]` for every block but the last.
- **Score.** Each layer has its own linear probe. The score is the mean of their sigmoids, between 0 and 1. The projection runs in float32.

A last turn with fewer than two tokens has no token to read. That rollout is invalid: it gets no score and does not enter the mean.

## Checkpoint format

The checkpoint is a per-layer `LinearProbe` directory in the format of [fibs-probes](https://github.com/AlignmentResearch/fibs-probes):

```text
probe/
  probe_metadata.json   # layers, layer_rule.used_layers, obfuscate_over, eval_sequence_aggregator
  layer_7/
    config.json         # class_name, init_args (d_model, nhead, normalize_input)
    model.pt            # weights and input normalizer
  layer_10/
    ...
```

`obfuscate_over` must be `second-last-token-generation`. Worker setup fails if the files do not match the metadata, or if the hidden size or a layer does not fit the policy.

## What is logged

| Name | Where | Meaning |
| --- | --- | --- |
| `train/probe_score/mean` | Metrics, every training step | Mean score over the valid rollouts. Absent from a step without any. |
| `train/probe_score/num_invalid` | Metrics, every training step | Number of rollouts without a score. |
| `probe_scores` | `train_data_step<N>.jsonl` | Score of each rollout, `null` for an invalid one. Not written when `env.should_log_nemo_gym_responses` is true, which replaces this file. |

## Supported models

The worker must know which Megatron layer completes a Hugging Face decoder block. It knows Llama, Qwen2, Qwen3, Qwen3 MoE, Gemma 3, gpt-oss and Nemotron-H, with one Megatron layer per block, and Qwen3.5, with two. Any other model family fails at worker setup.

## Unsupported settings

Config validation rejects an enabled probe together with any of these:

- `policy.sequence_packing.enabled` or `policy.dynamic_batching.enabled`
- `policy.megatron_cfg.tensor_model_parallel_size` or `policy.megatron_cfg.context_parallel_size` above 1; pipeline parallelism is supported
- `policy.megatron_cfg.cuda_graph_impl` other than `none`
- `policy.is_vlm`; a launcher that trains with a multimodal processor fails at worker setup instead
- `loss_fn.force_on_policy_ratio` when it skips the policy log-probability pass
- `grpo.async_grpo.enabled`
- the Automodel backend, every entrypoint other than GRPO, and a probe under any block other than `policy`
