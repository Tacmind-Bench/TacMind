"""Stable FP32 action inference for the native TensorRT compiler."""

import torch


def attention_fp32(query, key, value, attention_mask, layer):
    from tacmind0.model.modeling import repeat_kv

    groups = layer.self_attn.num_key_value_groups
    key = repeat_kv(key, groups).float()
    value = repeat_kv(value, groups).float()
    scores = (query.float() @ key.transpose(-2, -1)) * layer.self_attn.scaling
    if attention_mask is not None:
        mask = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
        scores = scores.masked_fill(~mask, float("-inf"))
    probabilities = scores.softmax(dim=-1)
    if attention_mask is not None:
        # Match SDPA's zero output for a fully masked query.
        probabilities = torch.where(mask.any(dim=-1, keepdim=True), probabilities, 0.0)
    return (probabilities @ value).to(query.dtype).transpose(1, 2).contiguous()


def _configure_accumulation(model):
    if getattr(model, "_trt_float64_flow", False):
        return
    integrate = model._integrate_action_flow
    project = model._action_output_proj

    def integrate_float64(noise, **flow):
        # Keep the native step count and BF16 time grid. Accumulate the
        # projected velocity without discarding small action increments.
        actions = integrate(noise.double(), **flow)
        # Native integration masks each input step, but its final velocity can
        # leave predictions in unused dimensions. They are not robot actions.
        mask = flow.get("action_mask")
        return actions if mask is None else actions * mask

    model._integrate_action_flow = integrate_float64
    model._action_output_proj = lambda hidden: project(hidden).double()
    model._trt_float64_flow = True


def _configure_projections(model):
    """Keep the FP64 accumulated action until its projection has been evaluated."""
    def linear(x, layer):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.nn.functional.linear(
                x.double(), layer.weight.double(),
                None if layer.bias is None else layer.bias.double())

    model._action_input_proj = lambda x: linear(x, model.model.action_in_proj).float()
    model._action_output_proj = lambda x: linear(x, model.model.action_out_proj)


def configure(model):
    """Keep weights unchanged; validate the same expert and projection precision."""
    expert = model.model.action_expert
    if expert._suffix_attn_backend != "sdpa":
        raise ValueError("TensorRT FP32 action inference requires SDPA attention")
    # Casting BF16 weights to FP32 is exact. Using explicit attention operations
    # also avoids different SDPA decompositions in the reference and TRT graph.
    expert.float()
    expert._attn_fn = attention_fp32
    _configure_projections(model)
    _configure_accumulation(model)
    torch.backends.cuda.matmul.allow_tf32 = False
    if model._action_flow_graphs is not None:
        model._action_flow_graphs.clear()
    return dict(action_expert_dtype=str(next(expert.parameters()).dtype),
                attention="fp32_matmul_softmax", tf32=False,
                flow_accumulation_dtype="torch.float64", action_projection_dtype="torch.float64")
