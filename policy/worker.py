"""Run one upstream in its own Python environment with a shared array exchange."""
import argparse
from contextlib import ExitStack, redirect_stdout
import importlib
import json
import os
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy import EXTERNAL_TYPES, FRS_POLICIES


def adapter(cfg):
    from policy.sources import checkout_path

    name = cfg["policy_type"]
    if name not in EXTERNAL_TYPES:
        raise KeyError(name)
    checkout = checkout_path(name, root=ROOT)
    if name != "act_tactile":
        sys.path[:0] = [str(checkout / "src"), str(checkout)]
    module = "n0vtla" if name == "n0-vtla" else name
    return importlib.import_module("policy.adapters." + module)


def serve(cfg, checkpoint, request_fd, response_fd, *, frs=False):
    import numpy as np
    import torch
    from policy.transport import ACTION_KEY, ArrayBuffer

    kind = cfg["policy_type"]
    buffer = None
    with (os.fdopen(request_fd, "r") as requests,
          os.fdopen(response_fd, "w", buffering=1) as stream,
          redirect_stdout(sys.stderr), ExitStack() as resources):
        try:
            native = adapter(cfg).load(cfg, checkpoint)
            if frs:
                if kind not in FRS_POLICIES:
                    raise ValueError("Native FRS requires OpenPi or TacMind-0")
                native.enable_frs()
            ready = {"ok": True}
            if kind == "openpi":
                policy = native.policy
                if "num_steps" in policy._sample_kwargs:
                    steps = policy._sample_kwargs["num_steps"]
                else:
                    from inspect import signature
                    steps = signature(policy._model.sample_actions).parameters["num_steps"].default
                ready.update(action_backend="torch" if policy._is_pytorch_model else "jax",
                             diffusion_steps=int(steps), cuda_graphs=False,
                             frs=native.native_frs, tac_frs=False)
            elif kind == "tacmind0":
                precision = native.action_precision
                ready.update(action_backend=native.service.action_backend, cuda_graphs=native.service.cuda_graphs,
                             action_precision=precision if isinstance(precision, dict) else str(precision),
                             diffusion_steps=native.service.diffusion_steps,
                             frs=native.native_frs, tac_frs=native.frs is not None)
            stream.write(json.dumps(ready) + "\n")
        except Exception:
            stream.write(json.dumps({"error": traceback.format_exc()}) + "\n")
            return
        for line in requests:
            try:
                request = json.loads(line)
                operation = request["op"]
                if operation == "close":
                    break
                if operation == "configure":
                    layout = request["layout"]
                    buffer = resources.enter_context(ArrayBuffer(request["path"], layout))
                    input_names = tuple(name for name in buffer.layout if name != ACTION_KEY)
                elif operation == "reset":
                    torch.manual_seed(request["seed"])
                    np.random.seed(request["seed"] % 2**32)
                    random.seed(request["seed"])
                    if kind == "tacmind0":
                        native.reset()
                elif operation == "infer" or (kind == "tacmind0" and operation == "observe"):
                    observation = buffer.read(input_names)
                    observation["prompt"] = request["prompt"]
                    if "task_index" in request:
                        observation["task_index"] = request["task_index"]
                    if kind == "tacmind0":
                        native.observe(observation)
                    if operation == "infer":
                        with torch.inference_mode():
                            predicted = native.infer(observation)
                        chunk = np.asarray(predicted, dtype=np.float32)
                        buffer.write({ACTION_KEY: chunk})
                else:
                    raise ValueError(f"Unsupported {kind} worker operation: {operation}")
                stream.write(json.dumps({"ok": True}) + "\n")
            except Exception:
                stream.write(json.dumps({"error": traceback.format_exc()}) + "\n")


def train(cfg, *, resume=False):
    from policy.data import load_prepared

    manifest = load_prepared(cfg)
    import torch
    from torch import distributed as dist

    device_type = torch.device(cfg["device"]).type
    if device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Training requested {cfg['device']}, but CUDA is unavailable")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    try:
        if distributed:
            if device_type == "cuda":
                cfg = {**cfg, "device": f"cuda:{os.environ['LOCAL_RANK']}"}
                torch.cuda.set_device(cfg["device"])
                dist.init_process_group("nccl")
            elif device_type == "cpu":
                dist.init_process_group("gloo")
            else:
                raise ValueError(f"Distributed training requires a CPU or CUDA device, got {cfg['device']}")
        native = adapter(cfg)
        if resume:
            native.train(cfg, manifest, resume=True)
        else:
            native.train(cfg, manifest)
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    training = commands.add_parser("train")
    training.add_argument("--run-config", type=Path, required=True)
    training.add_argument("--resume", action="store_true")
    serving = commands.add_parser("serve")
    serving.add_argument("--checkpoint", type=Path, required=True)
    serving.add_argument("--request-fd", type=int, required=True)
    serving.add_argument("--response-fd", type=int, required=True)
    serving.add_argument("--device")
    serving.add_argument("--frs", action="store_true")
    serving.add_argument("--action-backend", choices=("torch", "tensorrt"))
    args = parser.parse_args()

    if args.stage == "train":
        cfg = json.loads(args.run_config.read_text())
    else:
        from policy.checkpoint import load_checkpoint
        cfg = load_checkpoint(args.checkpoint)["config"]
        if args.action_backend is not None:
            if cfg["policy_type"] != "tacmind0":
                serving.error("--action-backend is a TacMind-0 inference option")
            cfg["model"] = {**cfg["model"], "action_backend": args.action_backend}
        if args.device is not None:
            cfg["device"] = args.device

    # Some upstream runtimes select CUDA by availability. Apply CPU selection
    # before importing Torch, without changing the simulator's environment.
    if cfg["device"].partition(":")[0] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.stage == "train":
        train(cfg, resume=args.resume)
    else:
        serve(cfg, args.checkpoint, args.request_fd, args.response_fd, frs=args.frs)


if __name__ == "__main__":
    main()
