"""Policy training dispatch for the shared learning CLI."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import subprocess
import sys

from policy import BASELINE_TYPES
from policy.config import ROOT, normalize_config, require_full_training_dataset, worker_environment


@contextmanager
def _training_output(cfg, *, resume):
    """Own the run configuration until the single-process or torchrun launch exits."""
    output = Path(cfg["output_dir"])
    path = output / "run_config.json"
    if resume:
        saved = json.loads(path.read_text()) if path.is_file() else None
        if saved is None or normalize_config(saved) != cfg:
            raise ValueError("ACT Tactile resume requires the same distributed training configuration")
        if saved != cfg:
            from benchmark.io import write_json
            write_json(path, cfg)
        yield
        return

    created = not output.exists()
    if output.is_symlink() or (not created and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f"Training requires an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    stream = path.open("x", encoding="utf-8")
    try:
        with stream:
            json.dump(cfg, stream, indent=2)
            stream.write("\n")
        yield
    except BaseException as error:
        try:
            if output.is_dir() and list(output.iterdir()) == [path]:
                path.unlink()
                if created:
                    output.rmdir()
        except OSError as cleanup_error:
            error.add_note(f"Could not clean up the training output: {cleanup_error}")
        raise


def run(args, parser):
    """Build and execute a training/export plan from CLI arguments."""
    config_path = Path(args.config).expanduser().resolve()
    raw = json.loads(config_path.read_text())
    policy = raw.get("policy")
    baseline = isinstance(policy, dict) and policy.get("type") in BASELINE_TYPES
    cfg = None
    if baseline:
        try:
            require_full_training_dataset(raw["dataset"].get("episodes"))
        except ValueError as error:
            parser.error(str(error))
        if args.command == "prepare":
            parser.error("ACT/DP use tacmind learning convert for data preparation")
        command = [sys.executable, "-m", "benchmark.learning.training", f"--config_path={config_path}"]
        if args.resume:
            command.append("--resume=true")
        plan = dict(command=command, prepare=False)
    else:
        try:
            cfg = normalize_config(raw, stage=args.command)
        except ValueError as error:
            parser.error(str(error))
        command = None
        if args.command == "train":
            distributed = cfg["gpus"] > 1
            if args.resume and not (cfg["policy_type"] == "act_tactile" and distributed):
                parser.error("Native policy optimizer resume is not supported; use a new output directory")
            run_config = Path(cfg["output_dir"]) / "run_config.json"
            command = [cfg["runtime_python"], str(ROOT / "policy/worker.py"), "train", "--run-config", str(run_config)]
            if args.resume:
                command.append("--resume")
            if distributed:
                command[1:1] = ["-m", "torch.distributed.run", "--standalone",
                                f"--nproc_per_node={cfg['gpus']}"]
        target = Path(cfg["prepared_root"])
        plan = dict(config=cfg, command=command,
                    prepare=command is None or not (target / "manifest.json").is_file())
        if args.dry_run and not plan["prepare"]:
            from policy.data import load_prepared
            load_prepared(cfg)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if plan["prepare"]:
        from policy.data import prepare
        print(prepare(cfg))
    if command is not None:
        with (_training_output(cfg, resume=args.resume) if cfg is not None else nullcontext()):
            subprocess.run(command, cwd=ROOT, env=worker_environment(), check=True)
