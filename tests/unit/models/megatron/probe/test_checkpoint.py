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

import json
import shutil

import pytest
import torch

from nemo_rl.models.megatron.probe.checkpoint import load_linear_probes
from tests.unit.models.megatron.probe.conftest import HIDDEN_SIZE, write_layer_probe


def _load(checkpoint_dir, *, hidden_size=HIDDEN_SIZE):
    return load_linear_probes(checkpoint_dir, hidden_size=hidden_size)


def test_loads_saved_weights_without_touching_the_random_state(
    make_probe_checkpoint,
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))
    random_state = torch.get_rng_state()

    probes = _load(checkpoint_dir)

    assert torch.equal(torch.get_rng_state(), random_state)
    assert list(probes) == [1, 3]
    for layer, probe in probes.items():
        saved = torch.load(checkpoint_dir / f"layer_{layer}" / "model.pt")
        assert torch.equal(probe.weight, saved["linear.weight"][0])
        assert torch.equal(probe.bias, saved["linear.bias"][0])
        assert torch.equal(probe.input_scale, saved["input_scale"])
        assert probe.input_normalization == "unit_norm"


def test_loads_bfloat16_weights_and_the_input_mean_in_float32(
    make_probe_checkpoint,
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))
    weight = torch.tensor([[1.0, -2.0, 0.5, 3.0]], dtype=torch.bfloat16)
    write_layer_probe(
        checkpoint_dir,
        1,
        normalize_input="centered_unit_norm",
        **{
            "linear.weight": weight,
            "linear.bias": torch.tensor([0.25], dtype=torch.bfloat16),
            "input_mean": torch.tensor(1.5, dtype=torch.bfloat16),
        },
    )

    probe = _load(checkpoint_dir)[1]

    hidden_states = torch.tensor([[2.0, 0.0, 1.0, -1.0]])
    # ((0.5 * 1) + (-1.5 * -2) + (-0.5 * 0.5) + (-2.5 * 3)) / 2 + 0.25
    assert probe.logits(hidden_states).tolist() == [-1.875]
    assert probe.weight.dtype == probe.input_mean.dtype == torch.float32


def test_reports_the_model_the_probe_was_fitted_on(
    make_probe_checkpoint, capsys
) -> None:
    _load(make_probe_checkpoint(model="Qwen/Qwen3.5-2B", model_revision="15852e8c"))

    assert "Qwen/Qwen3.5-2B at revision 15852e8c" in capsys.readouterr().out


def test_returns_the_used_layers_in_training_order(make_probe_checkpoint) -> None:
    checkpoint_dir = make_probe_checkpoint(
        trained_layers=(1, 3, 5), layer_rule={"used_layers": [5, 3, 5]}
    )

    assert list(_load(checkpoint_dir)) == [3, 5]


def test_rejects_used_layers_that_were_not_trained(make_probe_checkpoint) -> None:
    checkpoint_dir = make_probe_checkpoint(
        trained_layers=(1, 3), layer_rule={"used_layers": [1, 9]}
    )

    with pytest.raises(ValueError, match="not among the trained layers"):
        _load(checkpoint_dir)


def test_rejects_missing_layer_directory(make_probe_checkpoint) -> None:
    # Layer 3 does not count towards the score, but the checkpoint is incomplete.
    checkpoint_dir = make_probe_checkpoint(
        trained_layers=(1, 3), layer_rule={"used_layers": [1]}
    )
    shutil.rmtree(checkpoint_dir / "layer_3")

    with pytest.raises(ValueError, match="does not match the layers"):
        _load(checkpoint_dir)


@pytest.mark.parametrize("name", ["layer_7", "layer_best"])
def test_rejects_extra_layer_directory(make_probe_checkpoint, name) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))
    (checkpoint_dir / name).mkdir()

    with pytest.raises(ValueError, match="does not match the layers"):
        _load(checkpoint_dir)


def test_rejects_padded_layer_directory_names(make_probe_checkpoint) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))
    (checkpoint_dir / "layer_1").rename(checkpoint_dir / "layer_01")

    with pytest.raises(ValueError, match="does not match the layers"):
        _load(checkpoint_dir)


def test_rejects_duplicate_trained_layers(make_probe_checkpoint) -> None:
    with pytest.raises(ValueError, match="does not match the layers"):
        _load(make_probe_checkpoint(trained_layers=(1, 3), layers=[1, 3, 3]))


def test_rejects_a_directory_that_also_holds_a_cross_layer_probe(
    make_probe_checkpoint,
) -> None:
    checkpoint_dir = make_probe_checkpoint()
    (checkpoint_dir / "config.json").write_text("{}")

    with pytest.raises(ValueError, match="not one per-layer linear probe"):
        _load(checkpoint_dir)


def test_rejects_wrong_hidden_size(make_probe_checkpoint) -> None:
    with pytest.raises(ValueError, match="hidden size is 8"):
        _load(make_probe_checkpoint(), hidden_size=8)


@pytest.mark.parametrize("normalize_input", ["unit_norm", "centered_unit_norm"])
def test_rejects_unset_input_scale(make_probe_checkpoint, normalize_input) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))
    write_layer_probe(
        checkpoint_dir,
        1,
        normalize_input=normalize_input,
        input_scale=torch.tensor(1.0),
    )

    with pytest.raises(ValueError, match="unset default"):
        _load(checkpoint_dir)


def test_accepts_unset_input_scale_without_normalizer(make_probe_checkpoint) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))
    write_layer_probe(
        checkpoint_dir, 1, normalize_input="none", input_scale=torch.tensor(1.0)
    )

    assert _load(checkpoint_dir)[1].input_normalization == "none"


@pytest.mark.parametrize(
    "metadata",
    [
        {"layers": "1,3"},
        {"eval_sequence_aggregator": "sum"},
        {"layer_rule": {}},
        {"layer_rule": {"used_layers": []}},
        {"obfuscate_over": "last-user-and-assistant-generation"},
    ],
)
def test_rejects_malformed_metadata(make_probe_checkpoint, metadata) -> None:
    with pytest.raises(ValueError, match=next(iter(metadata))):
        _load(make_probe_checkpoint(**metadata))


@pytest.mark.parametrize(
    ("state", "match"),
    [
        ({"linear.weight": torch.ones(2, HIDDEN_SIZE)}, r"'linear.weight': \(2, 4\)"),
        ({"input_scale": torch.ones(HIDDEN_SIZE)}, r"'input_scale': \(4,\)"),
        ({"input_mean": torch.ones(HIDDEN_SIZE)}, r"'input_mean': \(4,\)"),
        ({"input_mean": torch.ones(1)}, r"'input_mean': \(1,\)"),
        ({"platt_A": torch.ones(2, 1)}, r"'platt_A': \(2, 1\)"),
        ({"extra.weight": torch.ones(1)}, "extra.weight"),
    ],
)
def test_rejects_weights_that_do_not_fit_the_format(
    make_probe_checkpoint, state, match
) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))
    write_layer_probe(checkpoint_dir, 1, normalize_input="unit_norm", **state)

    with pytest.raises(ValueError, match=match):
        _load(checkpoint_dir)


def test_rejects_other_probe_classes(make_probe_checkpoint) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1,))
    config_path = checkpoint_dir / "layer_1" / "config.json"
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps(config | {"class_name": "MLPProbe"}))

    with pytest.raises(ValueError, match="class_name"):
        _load(checkpoint_dir)
