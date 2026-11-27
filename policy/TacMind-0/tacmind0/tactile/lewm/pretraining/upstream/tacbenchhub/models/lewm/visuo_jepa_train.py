"""Train the Tac-LeWM world model on the benchmark LeRobot data."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Any

from tacbenchhub.models.lewm.tactile_sequence import (
    MosaicToTactileSequence,
    parse_tactile_layout,
)
from tacbenchhub.models.lewm.train_entry import (
    LEWM,
    visuo_jepa_argv,
)
from tacbenchhub.models.lewm.visuo_jepa import (
    DEFAULT_EMBED_DIM,
    MosaicBgrToFloat,
    VisionBgrToRgbImagenet,
    align_cells_to_pred,
    align_force_to_pred,
    current_cell_targets,
    current_pad_temporal_energy,
    force_feature_dim,
    parse_drop_p,
    parse_force_context,
    parse_force_pred,
    parse_force_repr,
    parse_missing_action,
    parse_missing_vision,
    parse_mosaic_layout,
    parse_on_off,
    parse_proprio_context,
    parse_vision_context,
    parse_vision_force_gate,
    parse_vision_views,
    pred_action_hinge,
    pred_infonce,
    resolve_vision_context,
    vision_keys_for_views,
)

IMAGE_COLUMNS = frozenset({"pixels", "vision", "wrist"})
SKIP_NORMALIZER = IMAGE_COLUMNS | frozenset(
    {"contact", "task_id", "source_id", "has_action", "has_vision"}
)
PRED_MASKS = ("none", "contact", "last", "energy")
PRED_MASK_ALIASES = {
    "none": "none",
    "false": "none",
    "off": "none",
    "contact": "contact",
    "last": "last",
    "energy": "energy",
    "gel": "energy",
    "current_energy": "energy",
    "tactile_energy": "energy",
}


def parse_pred_mask(value: str | None) -> str:
    if value is None or value is False:
        return "none"
    key = str(value).strip().lower()
    if key not in PRED_MASK_ALIASES:
        raise ValueError(f"pred_mask must be one of {PRED_MASKS}, got {value!r}")
    return PRED_MASK_ALIASES[key]


def select_visuo_jepa_keys(
    keys: list[str],
    views: tuple[str, ...],
    pred_mask: str = "none",
    *,
    vision_residual: bool = True,
    vision_context: str | bool | None = None,
    force_context: str = "off",
    force_pred: bool = False,
    force_repr: str = "raw",
    vision_force_gate: bool = False,
    proprio_context: str = "off",
) -> list[str]:
    """Keep action/proprio; load cameras ``vision_views`` needs; contact if masked.

    Drop camera columns only when vision is fully off so encode does not
    run frozen DINOv3. ``vision_context=action`` still needs cameras even
    if the bool ``vision_residual`` alias is false. ``force_context``,
    ``force_pred``, and ``vision_force_gate`` all load the 6-D
    rest-subtracted wrench. ``force_repr=magdir`` only changes packing;
    it still needs the same column. ``proprio_context=action`` keeps the
    already-loaded 8-D state.
    """
    selected = list(keys)
    uses_vision = resolve_vision_context(vision_context, vision_residual) in (
        "residual",
        "action",
    )
    if uses_vision:
        vision_keys = vision_keys_for_views(views)
        for key in vision_keys:
            if key not in selected:
                selected.append(key)
        drop = {"vision", "wrist"} - set(vision_keys)
        selected = [key for key in selected if key not in drop]
    else:
        selected = [key for key in selected if key not in {"vision", "wrist"}]
    if parse_pred_mask(pred_mask) == "contact" and "contact" not in selected:
        selected.append("contact")
    need_force = (
        parse_force_context(force_context) != "off"
        or parse_force_pred(force_pred)
        or parse_force_repr(force_repr) == "magdir"
        or parse_vision_force_gate(vision_force_gate)
    )
    if need_force and "force" not in selected:
        selected.append("force")
    if parse_proprio_context(proprio_context) == "action" and "proprio" not in selected:
        selected.append("proprio")
    return selected


def action_encoder_input_dim(
    dataset: Any,
    frameskip: int,
    force_context: str = "off",
    force_repr: str = "raw",
    proprio_context: str = "off",
    *,
    vision_context: str | bool | None = None,
    embed_dim: int = DEFAULT_EMBED_DIM,
) -> int:
    """SWM stacks dense actions to ``frameskip * action_dim``; force is strided.

    HDF5 ``action`` is the unstrided window reshaped to
    ``(num_steps, frameskip * dim)``. ``force`` is sampled like pixels
    (``data[::frameskip]``), so concat adds 6 (raw) or 8 (magdir), not
    ``frameskip * 6``. ``proprio`` is cached like action, so WM-23 concat
    adds ``frameskip * proprio_dim``. Vision CLS is sampled like pixels,
    so WM-31 ``vision_context=action`` adds ``embed_dim`` (192), not
    ``frameskip * embed_dim``.
    """
    skip = int(frameskip)
    dim = skip * int(dataset.get_dim("action"))
    if parse_force_context(force_context) == "action":
        dim += force_feature_dim(force_repr)
    if parse_proprio_context(proprio_context) == "action":
        try:
            proprio_dim = int(dataset.get_dim("proprio"))
        except (KeyError, TypeError, ValueError):
            proprio_dim = 8
        dim += skip * proprio_dim
    if parse_vision_context(vision_context) == "action":
        dim += int(embed_dim)
    return dim


def _align_step_weights(
    weights: Any, per_step: Any, n_preds: int, *, kind: str = "weights"
) -> Any:
    """Align a ``(B, T)`` series to JEPA pred steps."""
    import torch

    aligned = torch.as_tensor(weights, device=per_step.device, dtype=per_step.dtype)
    if aligned.ndim == 3 and aligned.size(-1) == 1:
        aligned = aligned.squeeze(-1)
    if aligned.ndim == 1:
        if int(per_step.size(1)) != 1:
            raise ValueError(
                f"{kind} (B,) cannot score a {int(per_step.size(1))}-step "
                "window; need (B, T) aligned to the JEPA window"
            )
        return aligned.unsqueeze(1)
    if aligned.ndim != 2:
        raise ValueError(f"expected {kind} (B, T), got {tuple(aligned.shape)}")
    start = max(int(n_preds), 0)
    if aligned.size(1) == per_step.size(1) + start:
        return aligned[:, start:]
    if aligned.size(1) == per_step.size(1):
        return aligned
    raise ValueError(
        f"{kind} length {int(aligned.size(1))} != pred steps "
        f"{int(per_step.size(1))} (n_preds={n_preds})"
    )


def masked_pred_loss(
    pred_emb: Any,
    tgt_emb: Any,
    *,
    mask: str,
    contact: Any | None = None,
    energy: Any | None = None,
    n_preds: int = 1,
) -> tuple[Any, Any, Any]:
    """Return unmasked mean, train mean, and last-step mean.

    ``last`` keeps the final JEPA window step (next-state). ``contact`` keeps
    target frames whose rest-subtracted force is on. ``energy`` is a soft
    weight from current L7|R7 temporal change (WM-17): rest still trains,
    contact/motion is upweighted. SIGReg is never masked.
    All-zero contact in a batch falls back to the unmasked mean. Logged
    ``pred_loss`` is always unmasked so arms on the same HDF5 stay comparable.
    ``pred_loss_last`` is the next-state term, comparable across
    ``history_size``.
    """
    chosen = parse_pred_mask(mask)
    sqerr = (pred_emb - tgt_emb).pow(2)
    per_step = sqerr.mean(dim=-1)
    unmasked = sqerr.mean()
    last = per_step[:, -1].mean()
    if chosen == "none":
        return unmasked, unmasked, last
    if chosen == "last":
        return unmasked, last, last
    if chosen == "energy":
        if energy is None:
            raise KeyError("pred_mask=energy requires current-pad temporal energy")
        weights = _align_step_weights(energy, per_step, n_preds).clamp_min(0.0)
        scale = weights.mean().clamp_min(1e-8)
        weights = 1.0 + weights / scale
        return unmasked, (per_step * weights).mean() / weights.mean(), last
    if contact is None:
        raise KeyError("pred_mask=contact requires batch['contact']")
    keep = _align_step_weights(contact, per_step, n_preds) > 0.5
    if not bool(keep.any()):
        return unmasked, unmasked, last
    return unmasked, per_step[keep].mean(), last


def _sample_keep_from_output(output: Any, key: str) -> Any | None:
    avail = output.get(key)
    if avail is None:
        return None
    import torch

    tensor = torch.as_tensor(avail).reshape(-1)
    return tensor > 0.5


def apply_sample_keep_pred_loss(
    pred_emb: Any,
    tgt_emb: Any,
    trained: Any,
    keep: Any | None,
) -> Any:
    """Restrict train pred_loss to windows that still have the action."""
    if keep is None:
        return trained
    import torch

    mask = torch.as_tensor(keep, device=pred_emb.device)
    if mask.ndim != 1:
        mask = mask.reshape(-1)
    if mask.numel() != int(pred_emb.size(0)):
        raise ValueError(
            f"available_action {tuple(mask.shape)} != batch {int(pred_emb.size(0))}"
        )
    if bool(mask.all()):
        return trained
    if not bool(mask.any()):
        return pred_emb.new_zeros(())
    per_step = (pred_emb - tgt_emb).pow(2).mean(dim=-1)
    return per_step[mask].mean()


def _hinge_warmup_scale(*, batch_idx: int | None, warmup: int) -> float:
    """Linear hinge ramp: 0 before ``warmup`` optimizer steps, 1 after.

    A from-scratch predictor has zero action sensitivity at step 0
    (adaLN-zero init), so the hinge is maximally active exactly when the
    predictor cannot yet distinguish actions — the cheapest escape is a
    high-gain noise channel (measured on the margin=8 A/B arm,
    2026-09-15).  Plain MSE must first build a meaningful
    context->future mapping; ``warmup <= 0`` disables the ramp.
    """
    if int(warmup) <= 0:
        return 1.0
    idx = 0 if batch_idx is None else int(batch_idx)
    return min(1.0, max(0.0, float(idx) / float(warmup)))


def _action_hinge_loss(
    model: Any,
    batch: dict,
    output: dict,
    ctx_emb: Any,
    pred_emb: Any,
    mse_tgt: Any,
    *,
    ctx_len: int,
    n_preds: int,
    stopgrad: bool,
    margin: float,
) -> Any | None:
    """Train-time ``delta_shuffle`` hinge over rows that have an action.

    Re-encodes the context actions with a within-source shuffle so the
    predictor receives physically inconsistent actions, then requires the
    resulting prediction to be at least ``1 + margin`` times worse than
    the true-action prediction.  Two anti-shortcut guards:

    * **Zero-action anchor** — a predictor can satisfy the shuffle hinge
      by turning the action path into a high-gain noise channel (any
      action perturbation flings the prediction away, zero action stays
      clean).  The eval metric flags exactly that signature as
      ``delta_zero_action < 0``.  Here the zero-action prediction is
      required to be as wrong as the shuffled one, so the only way to
      satisfy both is for *specific action values* to move the prediction
      toward the true future.
    * Rows without an action (``available_action`` 0) are excluded; if no
      row qualifies the loss is ``None`` so the step contributes nothing.
    """
    import torch

    available = output.get("available_action")
    if available is None:
        return None
    keep = torch.as_tensor(available, device=pred_emb.device).reshape(-1) > 0.5
    if not bool(keep.any()):
        return None
    act_emb = output["act_emb"]
    ctx_act = act_emb[:, :ctx_len]
    batch_size = int(ctx_act.size(0))
    if int(ctx_act.size(0)) != int(keep.numel()):
        raise ValueError(
            f"available_action {int(keep.numel())} != act_emb batch "
            f"{int(ctx_act.size(0))}"
        )
    # Step-varying permutation: draw the seed from the global CPU RNG so the
    # pairing changes every step (a constant seed would reuse one permutation
    # pattern for every equally-sized source group).
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
    shuffled = ctx_act.clone()
    # SWM windows per-frame meta columns to (B, T); reduce to one id per
    # sample exactly like ``DualEncoderJEPA._per_sample_flag``.  Datasets
    # without a ``source_id`` column (single-source fine-tune H5) fall back
    # to one global permutation over kept rows.
    raw_sid = batch.get("source_id")
    sid_t = torch.as_tensor(raw_sid) if raw_sid is not None else None
    if sid_t is not None and sid_t.numel() > 0:
        if sid_t.ndim >= 2:
            sid_t = sid_t.reshape(batch_size, -1)[:, -1]
        else:
            sid_t = sid_t.reshape(-1)
            if int(sid_t.numel()) != batch_size and batch_size > 0 and int(
                sid_t.numel()
            ) % batch_size == 0:
                sid_t = sid_t.view(batch_size, -1)[:, -1]
    if sid_t is not None and sid_t.numel() == batch_size:
        sid = sid_t.to(ctx_act.device)
        for source in sid.unique().tolist():
            members = (sid == source) & keep
            idx = members.nonzero(as_tuple=False).reshape(-1)
            if int(idx.numel()) >= 2:
                perm = torch.randperm(int(idx.numel()), generator=generator).to(
                    idx.device
                )
                shuffled[idx] = ctx_act[idx[perm]]
    else:
        # No usable source ids: one global permutation over kept rows.
        idx = keep.nonzero(as_tuple=False).reshape(-1)
        if int(idx.numel()) < 2:
            return None
        perm = torch.randperm(int(idx.numel()), generator=generator).to(idx.device)
        shuffled[idx] = ctx_act[idx[perm]]
    # Rows whose action embedding did not actually change (fixed points of
    # the permutation, singleton groups, identical embeddings) must not be
    # scored: their shuffled prediction equals the true one and would only
    # dilute the hinge.
    changed = (shuffled - ctx_act).abs().amax(dim=(1, 2)) > 0
    scored = keep & changed
    if not bool(scored.any()):
        return None
    # Only the conditioning side changes.  ``ctx_emb`` is detached so the
    # hinge cannot push the vision/tactile encoder to degrade context
    # features; the target is detached so the encoder's future embedding is
    # never dragged toward the garbage shuffled prediction.  The shuffled
    # actions themselves are also detached: the hinge must not receive
    # adversarial gradients that repel *any* action embedding from the
    # others (that would corrupt the action embedding space).
    pred_shuffled = model.predict(ctx_emb.detach(), shuffled.detach())
    loss = pred_action_hinge(
        pred_emb[scored],
        pred_shuffled[scored],
        mse_tgt[scored].detach(),
        margin=float(margin),
    )
    return loss


def visuo_jepa_forward(self, batch, stage, cfg):
    # Lightning can report its outer fit stage for both training and validation.
    if stage == "fit":
        stage = "train" if self.training else "val"
    """Vendor lejepa_forward plus optional pred_loss mask. Does not edit le-wm."""
    import torch

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight
    mask = parse_pred_mask(getattr(cfg, "pred_mask", None))

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    if "force" in batch:
        batch["force"] = torch.nan_to_num(batch["force"], 0.0)
    if "proprio" in batch:
        batch["proprio"] = torch.nan_to_num(batch["proprio"], 0.0)
    output = self.model.encode(batch)
    emb = output["emb"]
    act_emb = output["act_emb"]
    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]
    tgt_emb = emb[:, n_preds:]
    pred_emb = self.model.predict(ctx_emb, ctx_act)
    # Logged pred_loss stays unmasked MSE. Aux terms only enter ``loss``.
    stopgrad = parse_on_off(
        getattr(self.model, "pred_stopgrad", getattr(cfg, "pred_stopgrad", False)),
        name="pred_stopgrad",
    )
    mse_tgt = tgt_emb.detach() if stopgrad else tgt_emb
    layout = parse_mosaic_layout(getattr(self.model, "mosaic_layout", "full"))
    energy = None
    if mask == "energy":
        if "pixels" not in batch:
            raise KeyError("pred_mask=energy requires batch['pixels']")
        energy = current_pad_temporal_energy(batch["pixels"], layout=layout)
    unmasked, trained, last = masked_pred_loss(
        pred_emb,
        mse_tgt,
        mask=mask,
        contact=batch.get("contact"),
        energy=energy,
        n_preds=int(n_preds),
    )
    missing_action = parse_missing_action(
        getattr(self.model, "missing_action", "skip_pred")
    )
    if missing_action == "skip_pred":
        trained = apply_sample_keep_pred_loss(
            pred_emb,
            mse_tgt,
            trained,
            _sample_keep_from_output(output, "available_action"),
        )
    if getattr(self.model, "pred_action_hinge", False) and self.training:
        warmup = int(getattr(self.model, "pred_action_hinge_warmup", 0) or 0)
        if warmup > 0:
            # spt.Module injects the per-epoch batch_idx; global_step is
            # not exposed to forward, so accumulate across epochs through
            # the epoch counter when present (epoch * its own length would
            # need trainer state we do not have here).
            batch_idx = batch.get("batch_idx")
            try:
                batch_idx = None if batch_idx is None else int(batch_idx)
            except (TypeError, ValueError):
                batch_idx = None
            hinge_scale = _hinge_warmup_scale(batch_idx=batch_idx, warmup=warmup)
        else:
            hinge_scale = 1.0
        if hinge_scale > 0.0:
            hinge = _action_hinge_loss(
                self.model,
                batch,
                output,
                ctx_emb,
                pred_emb,
                mse_tgt,
                ctx_len=int(ctx_len),
                n_preds=int(n_preds),
                stopgrad=stopgrad,
                margin=getattr(self.model, "pred_action_hinge_margin", 3.0),
            )
            if hinge is not None:
                hinge_w = float(
                    getattr(self.model, "pred_action_hinge_weight", 1.0) or 0.0
                )
                output["pred_action_hinge_loss"] = hinge
                trained = trained + hinge_w * hinge_scale * hinge
    output["pred_loss"] = unmasked
    output["pred_loss_train"] = trained
    output["pred_loss_last"] = last
    if parse_on_off(
        getattr(self.model, "pred_nce", getattr(cfg, "pred_nce", False)),
        name="pred_nce",
    ):
        nce = pred_infonce(
            pred_emb,
            tgt_emb,
            temperature=float(getattr(self.model, "pred_nce_temp", 0.1) or 0.1),
        )
        output["pred_nce_loss"] = nce
        nce_w = float(getattr(self.model, "pred_nce_weight", 0.0) or 0.0)
        trained = trained + nce_w * nce
    recon_w = float(getattr(self.model, "current_recon_weight", 0.0) or 0.0)
    if parse_on_off(
        getattr(self.model, "current_recon", False), name="current_recon"
    ):
        if "pixels" not in batch:
            raise KeyError("current_recon=true requires batch['pixels']")
        target = current_cell_targets(batch["pixels"], layout=layout).to(
            device=emb.device, dtype=emb.dtype
        )
        recon = (self.model.decode_current_cells(emb) - target).pow(2).mean()
        output["current_recon_loss"] = recon
        trained = trained + recon_w * recon
    next_w = float(getattr(self.model, "next_recon_weight", 0.0) or 0.0)
    if parse_on_off(
        getattr(self.model, "next_recon", False), name="next_recon"
    ):
        if "pixels" not in batch:
            raise KeyError("next_recon=true requires batch['pixels']")
        next_target = align_cells_to_pred(
            current_cell_targets(batch["pixels"], layout=layout),
            pred_emb,
            int(n_preds),
        )
        next_loss = (self.model.decode_next_cells(pred_emb) - next_target).pow(2).mean()
        output["next_recon_loss"] = next_loss
        trained = trained + next_w * next_loss
    if parse_on_off(
        getattr(self.model, "force_pred", False), name="force_pred"
    ):
        if "force" not in batch:
            raise KeyError("force_pred=true requires batch['force']")
        target = align_force_to_pred(batch["force"], pred_emb, int(n_preds))
        force_loss = (self.model.decode_force(pred_emb) - target).pow(2).mean()
        output["force_pred_loss"] = force_loss
        force_w = float(getattr(self.model, "force_pred_weight", 0.0) or 0.0)
        trained = trained + force_w * force_loss
    if stage != "train":
        drop_v = parse_drop_p(
            getattr(self.model, "drop_vision_p", 0.0), name="drop_vision_p"
        )
        drop_a = parse_drop_p(
            getattr(self.model, "drop_action_p", 0.0), name="drop_action_p"
        )
        if drop_v > 0:
            dropped = self.model.encode_with_forced_drop(
                batch, vision_p=1.0, action_p=0.0
            )
            pred_d = self.model.predict(
                dropped["emb"][:, :ctx_len], dropped["act_emb"][:, :ctx_len]
            )
            tgt_d = dropped["emb"][:, n_preds:]
            d_unmasked, _, d_last = masked_pred_loss(
                pred_d,
                tgt_d.detach() if stopgrad else tgt_d,
                mask="none",
                n_preds=int(n_preds),
            )
            output["pred_loss_drop_vision"] = d_unmasked
            output["pred_loss_last_drop_vision"] = d_last
        if drop_a > 0 and missing_action != "skip_pred":
            dropped = self.model.encode_with_forced_drop(
                batch, vision_p=0.0, action_p=1.0
            )
            pred_d = self.model.predict(
                dropped["emb"][:, :ctx_len], dropped["act_emb"][:, :ctx_len]
            )
            tgt_d = dropped["emb"][:, n_preds:]
            d_unmasked, _, d_last = masked_pred_loss(
                pred_d,
                tgt_d.detach() if stopgrad else tgt_d,
                mask="none",
                n_preds=int(n_preds),
            )
            output["pred_loss_drop_action"] = d_unmasked
            output["pred_loss_last_drop_action"] = d_last
    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    output["loss"] = trained + lambd * output["sigreg_loss"]
    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


def trainable_module_pattern(
    *,
    vision_residual: bool = True,
    vision_context: str | bool | None = None,
    force_context: str = "off",
    current_recon: bool = False,
    force_pred: bool = False,
    next_recon: bool = False,
    missing_vision: str | bool | None = "skip",
    missing_action: str | bool | None = "skip_pred",
) -> str:
    """spt.Module matches this against ``named_modules()``.

    Exclude frozen DINOv3 so AdamW does not allocate moments for
    ``model.vision_encoder``. ``vision_proj`` trains for residual or
    action-site vision. ``force_proj`` is only trained for
    ``force_context=residual``. ``current_cell_head`` is only trained
    for WM-18 ``current_recon``. ``force_head`` is only trained
    for WM-19/20 ``force_pred``. ``next_cell_head`` is only trained
    for WM-26 ``next_recon``. ``missing_tokens`` is only trained when
    ``missing_vision`` or ``missing_action`` is ``null``.
    """
    modules = ["jepa"]
    uses_vision = resolve_vision_context(vision_context, vision_residual) in (
        "residual",
        "action",
    )
    if uses_vision:
        modules.extend(["vision_proj", "vision_fuse_proj"])
    if parse_force_context(force_context) == "residual":
        modules.append("force_proj")
    if current_recon:
        modules.append("current_cell_head")
    if next_recon:
        modules.append("next_cell_head")
    if parse_force_pred(force_pred):
        modules.append("force_head")
    uses_null = (
        parse_missing_vision(missing_vision) == "null"
        or parse_missing_action(missing_action) == "null"
    )
    if uses_null:
        modules.append("missing_tokens")
    return rf"^model\.({'|'.join(modules)})(\.|$)"


def _train(cfg: Any) -> None:
    import hydra
    import lightning as pl
    import stable_pretraining as spt
    import stable_worldmodel as swm
    import torch
    from lightning.pytorch.loggers import WandbLogger
    from module import SIGReg
    from omegaconf import OmegaConf, open_dict
    from utils import SaveCkptCallback, get_column_normalizer

    from policy.taclewm_lerobot import LeRobotWorldDataset

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    views = parse_vision_views(
        OmegaConf.select(cfg, "model.vision_views", default="agentview")
    )
    layout = parse_mosaic_layout(
        OmegaConf.select(cfg, "model.mosaic_layout", default="full")
    )
    tactile_layout = parse_tactile_layout(
        OmegaConf.select(cfg, "model.tactile_layout", default="mosaic")
    )
    pred_mask = parse_pred_mask(OmegaConf.select(cfg, "pred_mask", default="none"))
    residual = bool(OmegaConf.select(cfg, "model.vision_residual", default=True))
    vision_context = OmegaConf.select(cfg, "model.vision_context", default=None)
    force_context = parse_force_context(
        OmegaConf.select(cfg, "model.force_context", default="off")
    )
    force_pred = parse_force_pred(
        OmegaConf.select(cfg, "model.force_pred", default=False)
    )
    force_repr = parse_force_repr(
        OmegaConf.select(cfg, "model.force_repr", default="raw")
    )
    vision_force_gate = parse_vision_force_gate(
        OmegaConf.select(cfg, "model.vision_force_gate", default=False)
    )
    proprio_context = parse_proprio_context(
        OmegaConf.select(cfg, "model.proprio_context", default="off")
    )
    keys_to_load = select_visuo_jepa_keys(
        list(dataset_cfg.get("keys_to_load") or []),
        views,
        pred_mask=pred_mask,
        vision_residual=residual,
        vision_context=vision_context,
        force_context=force_context,
        force_pred=force_pred,
        force_repr=force_repr,
        vision_force_gate=vision_force_gate,
        proprio_context=proprio_context,
    )
    dataset_cfg["keys_to_load"] = keys_to_load
    dataset = LeRobotWorldDataset(
        dataset_name, history_size=int(cfg.history_size), **dataset_cfg
    )
    if tactile_layout == "sequence_3x3":
        tactile_transform = MosaicToTactileSequence(
            frame_size=int(
                OmegaConf.select(cfg, "model.tactile_frame_size", default=42)
            ),
            history_size=int(
                OmegaConf.select(cfg, "model.tactile_history_size", default=8)
            ),
            history_stride=int(
                OmegaConf.select(cfg, "model.tactile_history_stride", default=5)
            ),
        )
    else:
        tactile_transform = MosaicBgrToFloat(img_size=int(cfg.img_size), layout=layout)
    transforms = [
        spt.data.transforms.WrapTorchTransform(
            tactile_transform,
            source="pixels",
            target="pixels",
        ),
    ]
    for camera_key in vision_keys_for_views(views):
        if camera_key not in keys_to_load:
            continue
        transforms.append(
            spt.data.transforms.WrapTorchTransform(
                VisionBgrToRgbImagenet(img_size=int(cfg.img_size)),
                source=camera_key,
                target=camera_key,
            )
        )
    with open_dict(cfg):
        cfg.pred_mask = pred_mask
        cfg.data.dataset.keys_to_load = keys_to_load
        for col in keys_to_load:
            if col in SKIP_NORMALIZER or str(col).startswith("pixels"):
                continue
            transforms.append(get_column_normalizer(dataset, col, col))
        cfg.model.action_encoder.input_dim = action_encoder_input_dim(
            dataset,
            int(cfg.data.dataset.frameskip),
            force_context,
            force_repr,
            proprio_context,
            vision_context=vision_context,
            embed_dim=int(OmegaConf.select(cfg, "embed_dim", default=DEFAULT_EMBED_DIM)),
        )

    dataset.transform = spt.data.transforms.Compose(*transforms)
    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    # PyTorch only accepts prefetch_factor/persistent_workers with worker processes.
    loader_kwargs = dict(cfg.loader)
    if int(loader_kwargs.get("num_workers", 0)) == 0:
        loader_kwargs.pop("prefetch_factor", None)
        loader_kwargs.pop("persistent_workers", None)
    train = torch.utils.data.DataLoader(
        dataset,
        **loader_kwargs,
        shuffle=True,
        drop_last=True,
        generator=rnd_gen,
    )

    world_model = hydra.utils.instantiate(cfg.model)
    residual = bool(getattr(world_model, "vision_residual", residual))
    model_vision_context = getattr(
        world_model, "vision_context", resolve_vision_context(vision_context, residual)
    )

    data_module = spt.data.DataModule(train=train)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(visuo_jepa_forward, cfg=cfg),
        optim={
            "model_opt": {
                "modules": trainable_module_pattern(
                    vision_residual=residual,
                    vision_context=model_vision_context,
                    force_context=force_context,
                    current_recon=parse_on_off(
                        getattr(world_model, "current_recon", False),
                        name="current_recon",
                    ),
                    force_pred=parse_on_off(
                        getattr(world_model, "force_pred", False),
                        name="force_pred",
                    ),
                    next_recon=parse_on_off(
                        getattr(world_model, "next_recon", False),
                        name="next_recon",
                    ),
                    missing_vision=getattr(world_model, "missing_vision", "skip"),
                    missing_action=getattr(world_model, "missing_action", "skip_pred"),
                ),
                "optimizer": dict(cfg.optimizer),
                "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
                "interval": "epoch",
            }
        },
    )

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"), run_id)
    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as handle:
        OmegaConf.save(cfg, handle)
    trainer = pl.Trainer(
        **{**cfg.trainer, "limit_val_batches": 0},
        callbacks=[
            SaveCkptCallback(
                run_name=cfg.output_model_name,
                cfg=cfg.model,
                epoch_interval=int(
                    OmegaConf.select(cfg, "checkpoint_epoch_interval", default=1)
                ),
            )
        ],
        logger=logger,
        # SaveCkptCallback writes STABLEWM ``weights_epoch_*.pt``. Lightning
        # ``last.ckpt`` under ~/.cache/stable-pretraining is a second full copy.
        enable_checkpointing=False,
    )
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=int(cfg.seed),
    )
    manager()


def run() -> None:
    import sys

    import hydra

    sys.argv = visuo_jepa_argv(sys.argv)
    os.chdir(LEWM)
    hydra.main(version_base=None, config_path="config/train", config_name="lewm")(_train)()
