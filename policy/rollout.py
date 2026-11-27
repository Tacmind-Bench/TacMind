"""Absolute-target chunk runner backed by a persistent isolated native-model process."""
from collections import deque
from contextlib import ExitStack
import json
import math
from pathlib import Path
import select
import os
import subprocess
from tempfile import TemporaryDirectory
import time

from benchmark.contracts import DEFORMATION_VIEWS
from policy import FRS_POLICIES
from policy.config import ROOT, cameras, inference_interpreter, worker_environment
from policy.processed import TemporalEnsembler


class NativePolicyRunner:
    def __init__(self, checkpoint, *, runtime_python=None, device="cuda:0", temporal_horizon=None,
                 temporal_coefficient=None, frs=False, action_backend=None):
        from policy.checkpoint import load_checkpoint
        checkpoint = Path(checkpoint).expanduser().resolve()
        self.cfg = load_checkpoint(checkpoint)["config"]
        kind = self.cfg["policy_type"]
        if action_backend is not None and (kind != "tacmind0" or action_backend not in ("torch", "tensorrt")):
            raise ValueError("action_backend requires TacMind-0 and torch or tensorrt")
        python = str(inference_interpreter(self.cfg, runtime_python))
        self.prompt = self.cfg["prompt"]
        self.task_index = 0 if kind == "act_tactile" and self.cfg.get("model", {}).get("task_count") else None
        self.views = cameras(kind)
        self.tactile_views = DEFORMATION_VIEWS if kind == "tacmind0" else ()
        self.device = device
        self.ensembler = None
        coefficient = self.cfg.get("temporal_ensemble_coeff") if kind == "act_tactile" else None
        if temporal_coefficient is not None:
            if kind not in FRS_POLICIES or not math.isfinite(temporal_coefficient):
                raise ValueError("temporal_coefficient requires OpenPi or TacMind-0 and a finite value")
            coefficient = temporal_coefficient
        self.temporal_coefficient = coefficient
        if temporal_horizon is not None and (coefficient is None or type(temporal_horizon) is not int
                                              or not 1 <= temporal_horizon <= self.cfg["chunk_size"]):
            raise ValueError("temporal_horizon requires ACT Tactile, OpenPi or TacMind-0 temporal aggregation within its chunk size")
        if coefficient is not None:
            horizon = self.cfg["chunk_size"] if temporal_horizon is None else temporal_horizon
            self.ensembler = TemporalEnsembler(coefficient, horizon, float64=kind in FRS_POLICIES)
        if frs and kind != "openpi" and (kind != "tacmind0" or (checkpoint / "tac_frs.json").is_file()):
            raise ValueError("Native FRS requires OpenPi or a TacMind-0 observation-relative Policy without Tac-FRS")
        self.pending = deque()
        self.baselines = {}
        self._resources = ExitStack()
        self._closed = False
        self._failed = False
        self._buffer = None
        self.process = None
        try:
            self.directory = Path(self._resources.enter_context(TemporaryDirectory(prefix="tacmind-policy-")))
            with ExitStack() as child_resources:
                child_request, parent_request = os.pipe()
                child_resources.callback(os.close, child_request)
                self.request = self._resources.enter_context(os.fdopen(parent_request, "wb", buffering=0))
                parent_response, child_response = os.pipe()
                child_resources.callback(os.close, child_response)
                self.response = self._resources.enter_context(os.fdopen(parent_response, "rb", buffering=0))
                command = [python, str(ROOT / "policy/worker.py"), "serve",
                           "--checkpoint", str(checkpoint), "--device", device,
                           "--request-fd", str(child_request), "--response-fd", str(child_response)]
                if frs:
                    command.append("--frs")
                if action_backend is not None:
                    command.extend(("--action-backend", action_backend))
                self.process = subprocess.Popen(command, pass_fds=(child_request, child_response),
                                                env=worker_environment(), cwd=ROOT)
            ready = self._receive(timeout=600)
            self.frs = ready.get("frs") is True
            if self.frs != frs:
                raise RuntimeError("Native FRS runtime does not match the requested sampling mode")
            self.tac_frs = ready.get("tac_frs") is True
            if kind == "tacmind0" and self.tac_frs != (checkpoint / "tac_frs.json").is_file():
                raise RuntimeError("Tac-FRS runtime does not match the checkpoint bundle")
            self.action_backend = ready.get("action_backend")
            self.diffusion_steps = ready.get("diffusion_steps")
            self.cuda_graphs = ready.get("cuda_graphs")
            self.action_precision = ready.get("action_precision")
            self._compiled_prompts = set()
            if kind == "tacmind0":
                expected = action_backend or self.cfg.get("model", {}).get("action_backend", "tensorrt")
                if self.action_backend != expected:
                    raise RuntimeError(f"Action backend mismatch: requested {expected}, worker reported {self.action_backend}")
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout=120):
        deadline = time.monotonic() + timeout
        message = bytearray()
        while b"\n" not in message:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.response], [], [], remaining)[0]:
                raise TimeoutError("Native policy worker timed out")
            value = self.response.read(65536)
            if not value:
                raise RuntimeError("Native policy worker exited; inspect its stderr")
            message.extend(value)
        result = json.loads(message)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def _request(self, request):
        self._check_active()
        try:
            self.request.write((json.dumps(request) + "\n").encode())
            compile_prompt = (self.action_backend == "tensorrt"
                              and request["op"] == "infer"
                              and request["prompt"] not in self._compiled_prompts)
            if compile_prompt:
                # First use of a prompt shape builds and validates the action engine.
                self._receive(timeout=1800)
                self._compiled_prompts.add(request["prompt"])
            else:
                self._receive()
        except BaseException:
            # A timed-out worker may still be reading the current shared observation.
            self._failed = True
            raise

    def _check_active(self):
        if self._closed or self._failed:
            raise RuntimeError("Native policy runner is closed or failed; create a new runner")

    def reset(self):
        self._check_active()
        import torch
        self.pending.clear()
        self.baselines.clear()
        if self.ensembler is not None:
            self.ensembler.reset()
        self._request(dict(op="reset", seed=torch.initial_seed() % 2**32))

    @property
    def needs_observation(self):
        # Tactile history is updated on every control tick, including queued actions.
        return bool(self.tactile_views) or not self.pending

    def select_action(self, observation):
        self._check_active()
        import numpy as np
        import torch
        from policy.transport import ACTION_KEY, ArrayBuffer
        if self.needs_observation:
            data = {"state": observation["observation.state"].detach().cpu().numpy()}
            for view in self.views:
                image = observation[f"observation.images.{view}"]
                if image.dtype != torch.uint8:
                    raise TypeError(f"Native policy camera {view} requires uint8 RGB, got {image.dtype}")
                data[view] = image.detach().permute(1, 2, 0).cpu().numpy()
                if self.cfg["policy_type"] == "n0-vtla" and view.startswith("gsmini_"):
                    if view not in self.baselines:
                        self.baselines[view] = data[view].copy()
                    data[view + ".baseline"] = self.baselines[view]
            for view in self.tactile_views:
                data[view] = observation[f"observation.images.{view}"].detach().cpu().numpy()
            if self._buffer is None:
                self._buffer = self._resources.enter_context(ArrayBuffer.create(
                    self.directory / "exchange.bin",
                    {**data, ACTION_KEY: np.zeros((self.cfg["chunk_size"], 8), dtype=np.float32)}))
                self._request(dict(op="configure", path=str(self._buffer.path), layout=self._buffer.layout))
            else:
                self._buffer.write(data)
            operation = "infer" if not self.pending else "observe"
            request = dict(op=operation, prompt=self.prompt)
            if self.task_index is not None:
                request["task_index"] = self.task_index
            self._request(request)
        if not self.pending:
            chunk = self._buffer.read((ACTION_KEY,))[ACTION_KEY]
            if self.cfg.get("action_space") == "relative_joint":
                # Each prediction has its own pre-action anchor. Restore its
                # physical targets before combining overlapping predictions.
                chunk[:, :7] += data["state"][:7]
            if self.ensembler is not None:
                actions = torch.as_tensor(chunk[:self.ensembler.chunk_size], device=self.device).unsqueeze(0)
                # Accumulate physical targets before the final controller dtype conversion.
                return self.ensembler.update(actions.to(
                    dtype=self.ensembler.ensemble_weights.dtype)).to(dtype=actions.dtype)
            # Transfer the executed prefix once, then consume device-resident rows.
            prefix = torch.as_tensor(chunk[:self.cfg["n_action_steps"]], device=self.device)
            self.pending.extend(prefix.unbind(0))
        return self.pending.popleft().unsqueeze(0)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            process = self.process
            if process is not None and process.poll() is None:
                try:
                    self.request.write(b'{"op":"close"}\n')
                    process.wait(timeout=5)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        finally:
            self._resources.close()

