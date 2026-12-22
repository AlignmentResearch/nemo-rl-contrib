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


def _load(checkpoint_dir, *, layers=None, hidden_size=HIDDEN_SIZE):
    return load_linear_probes(
        checkpoint_dir,
        layers=layers,
        hidden_size=hidden_size,
        device=torch.device("cpu"),
    )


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


def test_layers_default_to_the_checkpoint_rule(make_probe_checkpoint) -> None:
    checkpoint_dir = make_probe_checkpoint(
        trained_layers=(1, 3, 5), layer_rule={"used_layers": [3, 5]}
    )

    assert list(_load(checkpoint_dir)) == [3, 5]
    assert list(_load(checkpoint_dir, layers=[1])) == [1]


@pytest.mark.parametrize(
    ("layers", "match"),
    [([1, 2], r"no probe for layers \[2\]"), ([1, 1], "duplicates")],
)
def test_rejects_layers_the_checkpoint_cannot_serve(
    make_probe_checkpoint, layers, match
) -> None:
    with pytest.raises(ValueError, match=match):
        _load(make_probe_checkpoint(trained_layers=(1, 3)), layers=layers)


def test_rejects_missing_layer_directory(make_probe_checkpoint) -> None:
    checkpoint_dir = make_probe_checkpoint(trained_layers=(1, 3))
    shutil.rmtree(checkpoint_dir / "layer_3")

    with pytest.raises(FileNotFoundError, match="layer_3"):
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
        ({"linear.weight": torch.ones(2, HIDDEN_SIZE)}, "linear.weight has shape"),
        ({"input_scale": torch.ones(HIDDEN_SIZE)}, "input_scale has shape"),
        ({"input_mean": torch.ones(2)}, "input_mean has shape"),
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
