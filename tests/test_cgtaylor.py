import torch
import torch.nn as nn

import cgtaylor
from cgtaylor import CGTaylorTransformerWrapper, tracker


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.full_forwards = 0

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                encoder_hidden_states_image=None, return_dict=True, attention_kwargs=None):
        self.full_forwards += 1
        out = torch.ones_like(hidden_states)
        if return_dict:
            from types import SimpleNamespace
            return SimpleNamespace(sample=out)
        return (out,)


def run_calls(model, n, return_dict=False):
    h = torch.randn(1, 8, 4)
    t = torch.tensor([0])
    e = torch.randn(1, 3, 4)
    outs = []
    for _ in range(n):
        outs.append(model(h, t, e, return_dict=return_dict))
    return outs


def test_warmup_then_skips():
    tracker.reset()
    tracker.cgtaylor_enabled_for_current_request = True
    model = Dummy()
    warmup = 6
    wrapper = CGTaylorTransformerWrapper(model, threshold=0.04, warmup_steps=warmup)

    run_calls(model, warmup)
    assert model.full_forwards == warmup
    assert wrapper.cache_skips == 0

    outs = run_calls(model, 24)
    assert wrapper.total_calls == warmup + 24
    assert wrapper.cache_skips > 0
    assert model.full_forwards < warmup + 24
    for o in outs:
        assert torch.allclose(o[0], torch.ones(1, 8, 4), atol=1e-5)


def test_disabled_passthrough():
    tracker.reset()
    tracker.cgtaylor_enabled_for_current_request = False
    model = Dummy()
    wrapper = CGTaylorTransformerWrapper(model, threshold=0.04, warmup_steps=2)
    run_calls(model, 10)
    assert model.full_forwards == 10
    assert wrapper.total_calls == 0


def test_shape_change_clears_cache():
    tracker.reset()
    tracker.cgtaylor_enabled_for_current_request = True
    model = Dummy()
    wrapper = CGTaylorTransformerWrapper(model, threshold=0.04, warmup_steps=2)
    run_calls(model, 20)
    skips_before = wrapper.cache_skips
    assert skips_before > 0
    h = torch.randn(1, 16, 4)
    model(h, torch.tensor([0]), torch.randn(1, 3, 4), return_dict=False)
    cache, _ = tracker.get_cache(wrapper.transformer_id)
    assert all(v.shape == h.shape for d in cache.values() for v in d.values())


def test_taylor_formula_first_order():
    cache = {0: torch.ones(2, 2), 1: torch.full((2, 2), 0.5)}
    out = cgtaylor.step_taylor_formula(cache, [4], 6)
    assert torch.allclose(out, torch.ones(2, 2) + 0.5 * 2)
