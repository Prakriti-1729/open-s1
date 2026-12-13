"""Danger-pattern labels used to break the replay probe down."""
import torch

import replay_probe as rp


def test_pattern_names_unsafe_options_and_best():
    keys = ("jump", "duck", "run")
    assert rp.pattern(keys, "ground_unsafe", [False, True, True], torch.tensor([1.0, 0, 0])) == \
        "ground: unsafe=duck+run best=jump"
    assert rp.pattern(keys, "air_safe", [False, False, False], torch.tensor([0, 0, 1.0])) == \
        "air: unsafe=- best=run"
