"""Confidence-gated Taylor caching (CG-Taylor) for Wan2.2 two-stage denoising.

Training-free acceleration: a first-order Taylor expansion of the transformer
output over denoising steps predicts the next output; when recent predictions
stay under a relative-error threshold the full forward is skipped entirely.
See arXiv:2508.02240.
"""

import logging
import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import torch


class StepTracker:
    def __init__(self):
        self.cgtaylor_enabled_for_current_request = False
        self.reset()

    def reset(self):
        self.step = 0
        self.num_steps = 50
        self.global_call_counter = 0
        self.transformer_caches = {}
        self.transformer_steps = {}
        self.calls_this_step = 0

    def next_step(self):
        self.step += 1
        self.calls_this_step = 0

    def get_cache(self, transformer_id):
        if transformer_id not in self.transformer_caches:
            self.transformer_caches[transformer_id] = {"step_cond": {}, "step_uncond": {}}
            self.transformer_steps[transformer_id] = {"step_cond": [0], "step_uncond": [0]}
        return self.transformer_caches[transformer_id], self.transformer_steps[transformer_id]

    def cleanup(self, transformer_id, stream, max_entries=10):
        cache, steps = self.get_cache(transformer_id)
        d = cache[f"step_{stream}"]
        if len(d) > max_entries:
            cutoff = max(k for k in d if isinstance(k, int)) - max_entries
            for k in [k for k in d if isinstance(k, int) and k < cutoff]:
                del d[k]
        key = f"step_{stream}"
        if len(steps[key]) > max_entries * 2:
            steps[key] = steps[key][-max_entries:]


tracker = StepTracker()


def step_derivative_approximation(cache_dict: Dict, activated_steps: List, feature, max_order: int = 1):
    if len(activated_steps) < 2:
        cache_dict[0] = feature.clone().detach()
        return
    dist = activated_steps[-1] - activated_steps[-2]
    if dist == 0:
        return
    factors = {0: feature.clone().detach()}
    for i in range(max_order):
        if cache_dict.get(i) is not None and len(activated_steps) > 2:
            try:
                if factors[i].shape == cache_dict[i].shape:
                    factors[i + 1] = (factors[i] - cache_dict[i]) / dist
                else:
                    break
            except (RuntimeError, ValueError):
                break
        else:
            break
    cache_dict.update(factors)


def step_taylor_formula(cache_dict: Dict, activated_steps: List, current_step: int):
    if not cache_dict or not activated_steps:
        return None
    x = current_step - activated_steps[-1]
    output = None
    ref_shape = None
    for i in range(len(cache_dict)):
        if i not in cache_dict:
            continue
        t = cache_dict[i]
        if ref_shape is None:
            ref_shape = t.shape
        elif t.shape != ref_shape:
            return None
        try:
            term = (1 / math.factorial(i)) * t * (x ** i)
            output = term.clone() if output is None else output + term
        except Exception:
            return None
    return output


class CGTaylorTransformerWrapper:
    def __init__(self, transformer, threshold: float, warmup_steps: int, adaptive_threshold: bool = False, logger=None):
        self.transformer = transformer
        self.threshold = threshold
        self.warmup_steps = warmup_steps
        self.adaptive_threshold = adaptive_threshold
        self.max_order = 1
        self.enabled = True
        self.logger = logger or logging.getLogger(__name__)

        self.cache_hits = 0
        self.cache_skips = 0
        self.total_calls = 0
        self.predict_losses = []

        self.should_calc = True
        self.confidence_history = []
        self.consecutive_good_predictions = 0
        self.cache_skips_in_row = 0
        self.dynamic_threshold = threshold

        self._original_forward = transformer.forward
        self.transformer_id = id(transformer)
        transformer.forward = self._cgtaylor_forward
        transformer._cgtaylor_wrapper = self

    def _update_confidence(self, predict_loss):
        effective = self.dynamic_threshold
        if self.total_calls < 50:
            effective = min(self.dynamic_threshold * 2.0, 0.8)
        good = predict_loss < effective
        self.confidence_history.append(good)
        if len(self.confidence_history) > 10:
            self.confidence_history.pop(0)
        self.consecutive_good_predictions = self.consecutive_good_predictions + 1 if good else 0
        rate = sum(self.confidence_history) / len(self.confidence_history)
        if (self.consecutive_good_predictions >= 5 and rate >= 0.8
                and len(self.confidence_history) >= 8 and self.cache_skips_in_row < 10):
            self.should_calc = False
        elif rate < 0.6 or self.cache_skips_in_row >= 10:
            self.should_calc = True
            self.consecutive_good_predictions = 0
            self.cache_skips_in_row = 0
        if self.adaptive_threshold and self.total_calls > 10:
            hit_rate = self.cache_hits / self.total_calls
            if hit_rate < 0.3:
                self.dynamic_threshold = min(self.threshold * 1.2, 0.5)
            elif hit_rate > 0.7:
                self.dynamic_threshold = max(self.threshold * 0.8, 0.05)
            else:
                self.dynamic_threshold = self.threshold

    def _extract_sample(self, result):
        if hasattr(result, "sample"):
            return result.sample
        if isinstance(result, tuple):
            return result[0]
        return result

    def _update_cache(self, stream, sample):
        cache, steps = tracker.get_cache(self.transformer_id)
        steps[f"step_{stream}"].append(tracker.global_call_counter)
        step_derivative_approximation(cache[f"step_{stream}"], steps[f"step_{stream}"], sample, self.max_order)

    def _cgtaylor_forward(self, hidden_states, timestep, encoder_hidden_states,
                          encoder_hidden_states_image=None, return_dict: bool = True,
                          attention_kwargs: Optional[Dict[str, Any]] = None):
        if not self.enabled or not tracker.cgtaylor_enabled_for_current_request:
            return self._original_forward(hidden_states, timestep, encoder_hidden_states,
                                          encoder_hidden_states_image, return_dict, attention_kwargs)

        self.total_calls += 1
        tracker.global_call_counter += 1

        shape = hidden_states.shape
        if getattr(self, "_last_hidden_shape", None) not in (None, shape):
            tracker.transformer_caches[self.transformer_id] = {"step_cond": {}, "step_uncond": {}}
            tracker.transformer_steps[self.transformer_id] = {"step_cond": [], "step_uncond": []}
        self._last_hidden_shape = shape

        tracker.calls_this_step += 1
        stream = "cond" if tracker.calls_this_step <= 1 else "uncond"

        if self.total_calls > self.warmup_steps:
            cache, steps = tracker.get_cache(self.transformer_id)
            prediction = step_taylor_formula(cache[f"step_{stream}"], steps[f"step_{stream}"],
                                             tracker.global_call_counter)

            if prediction is not None and not self.should_calc:
                self.cache_skips += 1
                self.cache_skips_in_row += 1
                if self.cache_skips_in_row >= 10:
                    self.should_calc = True
                    self.consecutive_good_predictions = 0
                if return_dict:
                    return SimpleNamespace(sample=prediction)
                return (prediction,)

            if prediction is not None and prediction.shape == hidden_states.shape:
                self.cache_skips_in_row = 0
                actual = self._original_forward(hidden_states, timestep, encoder_hidden_states,
                                                encoder_hidden_states_image, return_dict, attention_kwargs)
                sample = self._extract_sample(actual)
                try:
                    predict_loss = ((prediction - sample).abs().mean()
                                    / sample.abs().mean().clamp(min=1e-6)).item()
                    if not (0 <= predict_loss < 100):
                        predict_loss = float("inf")
                except Exception:
                    predict_loss = float("inf")
                self.predict_losses.append(predict_loss)
                self._update_confidence(predict_loss)
                effective = self.dynamic_threshold
                if self.total_calls < 50:
                    effective = min(self.dynamic_threshold * 2.0, 0.8)
                if predict_loss < effective:
                    self.cache_hits += 1
                self._update_cache(stream, sample)
                return actual

        self.cache_skips_in_row = 0
        result = self._original_forward(hidden_states, timestep, encoder_hidden_states,
                                        encoder_hidden_states_image, return_dict, attention_kwargs)
        self._update_cache(stream, self._extract_sample(result))
        tracker.cleanup(self.transformer_id, stream)
        return result

    def get_stats(self):
        total = max(self.total_calls, 1)
        skip_rate = self.cache_skips / total
        return {
            "cache_hits": self.cache_hits,
            "cache_skips": self.cache_skips,
            "total_calls": self.total_calls,
            "hit_rate": self.cache_hits / total,
            "skip_rate": skip_rate,
            "speedup": 1.0 / (1.0 - skip_rate) if skip_rate < 0.95 else 20.0,
        }

    def reset_state(self):
        self.should_calc = True
        self.confidence_history = []
        self.consecutive_good_predictions = 0
        self.cache_skips_in_row = 0
        self.cache_hits = 0
        self.cache_skips = 0
        self.total_calls = 0
        self.predict_losses = []


class CGTaylorPipelineWrapper:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self._original_call = pipeline.__call__
        pipeline.__call__ = self._call
        pipeline._cgtaylor_pipeline_wrapper = self

    def _call(self, *args, **kwargs):
        tracker.reset()
        tracker.num_steps = kwargs.get("num_inference_steps", 50)
        original_cb = kwargs.get("callback_on_step_end")

        def cb(pipeline, step, timestep, callback_kwargs):
            tracker.next_step()
            if original_cb is not None:
                return original_cb(pipeline, step, timestep, callback_kwargs)
            return callback_kwargs

        kwargs["callback_on_step_end"] = cb
        kwargs.setdefault("callback_on_step_end_tensor_inputs", ["latents"])
        return self._original_call(*args, **kwargs)


def setup_cgtaylor(pipeline, threshold: float, warmup_steps: int = 6,
                   adaptive_threshold: bool = False, logger=None):
    for name in ("transformer", "transformer_2"):
        tf = getattr(pipeline, name, None)
        if tf is None:
            continue
        if not hasattr(tf, "_cgtaylor_wrapper"):
            CGTaylorTransformerWrapper(tf, threshold, warmup_steps, adaptive_threshold, logger)
        else:
            w = tf._cgtaylor_wrapper
            w.threshold = threshold
            w.warmup_steps = warmup_steps
            w.adaptive_threshold = adaptive_threshold
            w.dynamic_threshold = threshold
    if not hasattr(pipeline, "_cgtaylor_pipeline_wrapper"):
        CGTaylorPipelineWrapper(pipeline)
    return pipeline
