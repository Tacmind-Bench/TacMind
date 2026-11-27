"""Evaluate policies using the checkpoint's recorded simulation backend."""

import argparse
from contextlib import ExitStack
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from time import monotonic

from policy import EXTERNAL_TYPES, FRS_POLICIES, POLICY_TYPES
from benchmark.catalog import ROOT
from benchmark.learning.reporting import action_clipping_report, evaluation_report

from benchmark.io import write_json
from benchmark.learning.provenance import (
    checkpoint_metadata, check_held_out_seeds, matching_recordings, resolve_collection_task, select_collection,
    selected_collection_episodes,
)


@lru_cache(maxsize=1)
def _evaluation_lengths():
    return json.loads((ROOT / "benchmark/config/gsmini_evaluation_lengths.json").read_text())


def evaluation_schedule(training, task, seed_start, episodes, *, checkpoint=None, relocated_parents=()):
    """Resolve held-out seeds and the time limit from the selected collection."""
    if episodes <= 0 or seed_start < 0 or seed_start + episodes > 2**32:
        raise ValueError("Require a positive episode count and seeds in [0, 2**32)")
    seeds = range(seed_start, seed_start + episodes)
    dataset = training["training_provenance"]["dataset"]
    index = task["collection_index"]
    check_held_out_seeds(training, task, seeds, checkpoint=checkpoint, relocated_parents=relocated_parents)
    lengths = [row.get("frames") for row in selected_collection_episodes(dataset, index)]
    if not lengths or any(length is None or length <= 0 for length in lengths):
        raise ValueError(f"Missing demonstration lengths for collection {index}")
    data = _evaluation_lengths()
    margin = data["margin_steps"]
    catalog = data["tasks"][task["suite"]][task["task_id"]]["max_recorded_steps"] + margin
    limit = max(catalog, max(lengths) + margin)
    return list(seeds), limit, catalog


def resolve_checkpoint_options(args, training, task):
    """Read the policy's execution settings from its checkpoint before loading the runtime."""
    kind = args.policy_type = training["policy"]["type"]
    if kind not in POLICY_TYPES:
        raise ValueError(f"Unsupported policy: {kind!r}")
    args.suite, args.task_id = task["suite"], task["task_id"]
    args.seeds, args.max_steps, args.catalog_max_steps = evaluation_schedule(
        training, task, args.seed_start, args.episodes, checkpoint=args.checkpoint,
        relocated_parents=getattr(args, "relocate_parent", ()))
    if kind in EXTERNAL_TYPES:
        from policy.checkpoint import load_checkpoint
        saved = load_checkpoint(args.checkpoint)["config"]
        collections = training["training_provenance"]["dataset"]["metadata"].get("tasks", [])
        args.prompt_source = "collection" if len(collections) > 1 else "checkpoint"
        args.prompt = task["instruction"] if args.prompt_source == "collection" else saved["prompt"]
        if not isinstance(args.prompt, str) or not args.prompt.strip():
            raise ValueError("The selected evaluation task requires a nonempty prompt")
    else:
        saved = json.loads((args.checkpoint / "config.json").read_text())

    args.cotrain_binding = None
    args.temporal_coeff = saved.get("temporal_ensemble_coeff")
    if args.temporal_coeff is not None and kind not in ("act", "act_tactile") and kind not in FRS_POLICIES:
        raise ValueError(f"{kind} has no checkpoint temporal ensemble")
    args.temporal_horizon = saved["chunk_size"] if args.temporal_coeff is not None else None
    if kind in EXTERNAL_TYPES and args.temporal_coeff is not None:
        args.temporal_horizon = saved.get("temporal_ensemble_horizon", args.temporal_horizon)
    formats = {"act": "tacmind.v2.reference-act-cotrain28.v1", "diffusion": "tacmind.v2.dp.cotrain28"}
    binding_path = args.checkpoint / "multitask.json"
    if kind in formats and ("multitask_provenance" in training or binding_path.is_file()):
        if not binding_path.is_file():
            raise ValueError(f"Missing co-training settings in {binding_path}")
        binding = json.loads(binding_path.read_text())
        if binding.get("format") != formats[kind]:
            raise ValueError(f"Unsupported {kind} co-training checkpoint format: {binding.get('format')}")
        plan = binding["plan"]
        expected = plan["tasks"][args.collection_index]
        if (expected["suite"], expected["task_id"]) != (args.suite, args.task_id):
            raise ValueError("Selected collection disagrees with the checkpoint's task condition")
        args.temporal_horizon, args.temporal_coeff = plan["temporal_ensemble_horizon"], plan["temporal_coefficient"]
        if kind == "act" and (saved["temporal_ensemble_coeff"] != args.temporal_coeff or
                              saved.get("temporal_ensemble_horizon", args.temporal_horizon) != args.temporal_horizon):
            raise ValueError("ACT temporal ensemble disagrees with its co-training plan")
        args.cotrain_binding = binding
    if kind == "diffusion":
        available = saved["horizon"] - saved["n_obs_steps"] + 1
        if not 1 <= saved["n_action_steps"] <= available:
            raise ValueError("Saved diffusion action prefix exceeds the executable horizon")
    else:
        available = saved["chunk_size"]
    args.temporal_agg = args.temporal_coeff is not None
    if args.temporal_agg or args.cotrain_binding:
        if (args.temporal_coeff is None or not math.isfinite(args.temporal_coeff)
                or type(args.temporal_horizon) is not int or not 1 <= args.temporal_horizon <= available):
            raise ValueError("Invalid temporal ensemble settings in the checkpoint")
    args.replan_every = 1 if args.temporal_agg else saved["n_action_steps"]
    if kind == "tacmind0":
        args.action_backend = args.action_backend or "tensorrt"
    elif args.action_backend is not None:
        raise ValueError("--action-backend requires TacMind-0")
    if args.frs and kind not in FRS_POLICIES:
        raise ValueError("--frs requires OpenPi or TacMind-0")
    return saved


class EvaluationRun:
    """Own a loaded policy across perturbation looks."""

    def __init__(self, args, *, dataset, task_metadata, saved_config):
        self.checkpoint = Path(args.checkpoint).expanduser().resolve()
        self.dataset = dataset
        self.saved_config = saved_config
        self.task_metadata = task_metadata
        self.runner = None
        self.policy_report = None
        self.resources = ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.runner = None
        return self.resources.__exit__(*exc)

    def policy(self, args, spec):
        if self.runner is None:
            from benchmark.learning.evaluation_policy import load_evaluation_policy
            self.runner, self.policy_report = load_evaluation_policy(
                args, spec, self.saved_config)
            if args.policy_type in EXTERNAL_TYPES:
                self.resources.callback(self.runner.close)
        return self.runner, self.policy_report


def evaluate(app, args, report, *, run):
    metadata = run.task_metadata
    seeds = args.seeds
    look = args.perturbation
    report.update(suite=args.suite, task_id=args.task_id, collection_index=args.collection_index, backend=metadata["backend"],
                  task_definition_source=metadata["task_definition_source"],
                  checkpoint=str(run.checkpoint), episodes_requested=len(seeds), seeds=seeds,
                  seed_start=args.seed_start, max_steps=args.max_steps, catalog_max_steps=args.catalog_max_steps,
                  budget_source="max(catalog, selected demonstrations plus standard margin)",
                  nominal_recording_alignment=metadata["recording_alignment"],
                  requested_device=os.environ.get("TACMIND_REQUESTED_DEVICE", args.device),
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  scene_reset="fresh_per_seed", success_timing="first_satisfied_control_step",
                  score_type="robustness" if look.enabled else "nominal")
    with evaluation_report(report, args.output_dir / "results.json") as record_episode:
        _evaluate_episodes(app, args, report, run, seeds, record_episode)


def _evaluate_episodes(app, args, report, run, seeds, record_episode):
    """Collect episode outcomes; report publication is owned by the caller."""
    metadata = run.task_metadata
    import torch

    from benchmark.contracts import ObservationActionSpec, TACTILE_CAMERAS
    from benchmark.learning.evaluation_policy import TACTILE_OVERLAYS, read_policy_observation
    from benchmark.learning.evaluation_env import PolicyEvaluationSession, policy_goal_after_step, set_policy_action
    from benchmark.tasks.success import success_contract
    from benchmark.io.video import VISION_VIDEO_CRF, VISION_VIDEO_PRESET, rgb_video
    from benchmark.backends.gsmini.execution import step_env
    from benchmark.backends.gsmini.environment import environment_contract

    spec = ObservationActionSpec.from_dict(metadata["contract"])
    control_dt = metadata["recording_contract"]["control_dt"]
    session = PolicyEvaluationSession.from_recording(app, metadata["recording_contract"],
                                                     perturbation=args.perturbation, device=args.device)
    video_mode = args.video_mode
    video_shapes = {}
    if video_mode == "all":
        recorded = ObservationActionSpec.from_env_args(metadata["recording_contract"])
        video_shapes = {camera: recorded.camera_shape(camera) for camera in (*spec.camera_names, *TACTILE_CAMERAS)}
        video_shapes.update({view: video_shapes[camera] for view, (camera, _) in TACTILE_OVERLAYS.items()})
    runner, policy_report = run.policy(args, spec)
    tactile_views = getattr(runner, "tactile_views", ())
    control_hz = 1.0 / control_dt
    report.update(policy_report, dataset=str(run.dataset), control_hz=control_hz,
                  replan_hz=control_hz / policy_report["replan_every_steps"],
                  success_contract=success_contract(session.task, suite=session.suite),
                  video_mode=video_mode, max_simulation_seconds=args.max_steps * control_dt)
    extra_environment = session.extra_environment
    # Closing the scene before the next seed also clears PhysX contact and attachment history.
    for seed in seeds:
        with session.episode(seed) as (env, action):
            arm = env.action_manager.get_term("arm_action")
            torch.manual_seed(seed)
            runner.reset()
            monitor, initialization_steps = session.start_monitor(env, args.max_steps)
            settings = environment_contract(env, session.task, suite=session.suite)
            row = {"seed": seed, "success": False, "steps": 0, "status": "running", "videos": {},
                   "simulation_device": str(env.device),
                   "recording_alignment": matching_recordings(metadata["selected_recording_versions"], settings),
                   "perturbation": env.evaluation_perturbation,
                   "initialization_steps": initialization_steps}
            if session.suite == "tac_dynamic" and env.settled_platform_mount is not None:
                row["platform_mount"] = env.settled_platform_mount
            report["current_episode"] = row
            write_json(args.output_dir / "results.json", report)
            action_history, started = [], monotonic()
            try:
                with ExitStack() as videos:
                    writers = {}
                    for camera, shape in video_shapes.items():
                        path = args.output_dir / "videos" / f"seed{seed:05d}_{camera}.mp4"
                        row["videos"][camera] = str(path)
                        height, width = shape[:2]
                        writers[camera] = videos.enter_context(rgb_video(
                            path, width=width, height=height, fps=control_hz,
                            crf=VISION_VIDEO_CRF, preset=VISION_VIDEO_PRESET,
                            encoder_threads=2, buffered=True))
                    for step in range(args.max_steps):
                        observation = read_policy_observation(
                            env, spec, args.policy_type, run.saved_config,
                            policy_views=runner.views, tactile_views=tactile_views,
                            observe=runner.needs_observation, writers=writers)
                        target = runner.select_action(observation).to(action)
                        applied = set_policy_action(target, action, arm)
                        action_history.append(torch.stack((target[0], applied[0])))
                        terminated, truncated = step_env(env, app, action, return_termination=True)
                        row.update(steps=step + 1, terminated=bool(terminated.any()),
                                   truncated=bool(truncated.any()))
                        row["goal_status"] = policy_goal_after_step(
                            env, monitor, extra_environment=extra_environment)
                        if row["goal_status"]["success"]:
                            row.update(success=True, reason="shared task success monitor")
                            break
                        if row["terminated"] or row["truncated"]:
                            row["reason"] = "environment termination" if row["terminated"] else "policy time limit"
                            break
                        if (step + 1) % 50 == 0 and step + 1 < args.max_steps:
                            write_json(args.output_dir / "results.json", report)
                            print(f"[EVAL] seed={seed} step={step + 1}/{args.max_steps}", flush=True)
                    else:
                        row["reason"] = f"{args.max_steps}-step evaluation limit"
                row["status"] = "completed"
            except BaseException as error:
                row.update(status="error", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                row["elapsed_seconds"] = monotonic() - started
                row["simulation_seconds"] = row["steps"] * control_dt
                if action_history:
                    row["action_clipping"] = action_clipping_report(args.output_dir, seed, action_history)
            record_episode(row)
            print(f"[RESULT] seed={seed} success={row['success']} steps={row['steps']} "
                  f"total={report['successes']}/{report['episodes_completed']}", flush=True)


def main(argv=None):
    from benchmark.backends.gsmini.execution import launch_on_selected_gpu, load_app_launcher, simulation_app
    launch_on_selected_gpu("benchmark.learning.evaluation", argv)
    parser = argparse.ArgumentParser(
        prog="tacmind learning evaluate", allow_abbrev=False,
        description="Evaluate a checkpoint on fresh, held-out scenes using its saved policy settings.",
        epilog="Isaac Lab launcher options such as --headless and --device are also supported.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--relocate-parent", metavar=("OLD_PATH", "NEW_PATH"), type=Path, nargs=2,
                        action="append", default=[],
                        help="Use a relocated refit parent checkpoint for held-out seed verification (repeatable)")
    parser.add_argument("--collection-index", type=int, default=0,
                        help="Collection index in the checkpoint's dataset metadata (default: 0)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--video-mode", choices=("none", "all"), default="all",
                        help="Save all diagnostic videos per episode (default: all); use none to save scores only")
    parser.add_argument("--seed-start", type=int, default=10000,
                        help="First held-out evaluation seed (default: 10000)")
    parser.add_argument("--action-backend", choices=("torch", "tensorrt"),
                        help="TacMind-0 action backend (default: tensorrt)")
    parser.add_argument("--frs", action="store_true",
                        help="Use native FRS sampling for OpenPi or TacMind-0")
    parser.add_argument("--policy-python", help="Local model environment's Python executable (overrides saved path)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview the resolved settings without starting the simulator or loading model weights")
    from benchmark.scene.perturbations import PERTURBATION_KINDS, expand_eval_perturbations
    parser.add_argument('--perturb', nargs='*', choices=PERTURBATION_KINDS,
                        help='Precision, Recog and Dynamic only; omitted disables perturbations; '
                             'no kinds runs all 12 fixed presets independently')
    args, simulator_arguments = parser.parse_known_args(argv)
    if simulator_arguments or not args.dry_run:
        try:
            AppLauncher = load_app_launcher()
        except ImportError:
            if args.dry_run:
                parser.error(f"Unrecognized evaluation arguments without the Isaac Lab launcher: {' '.join(simulator_arguments)}")
            raise
        launcher = argparse.ArgumentParser(prog=parser.prog, allow_abbrev=False, add_help=False)
        launcher.set_defaults(**vars(args))
        AppLauncher.add_app_launcher_args(launcher)
        args = launcher.parse_args(simulator_arguments)
    try:
        args.checkpoint = args.checkpoint.expanduser().resolve()
        training, dataset, metadata = checkpoint_metadata(args.checkpoint)
        task_metadata = resolve_collection_task(select_collection(metadata, args.collection_index),
                                                training["training_provenance"]["dataset"])
        saved = resolve_checkpoint_options(args, training, task_metadata)
        if args.suite == "tac_extra" and args.perturb is not None:
            raise ValueError("ExtraSuite does not support evaluation perturbations; omit --perturb")
        looks = expand_eval_perturbations(args.perturb)
        if not args.dry_run and args.policy_type in EXTERNAL_TYPES:
            from policy.config import inference_interpreter

            args.policy_python = str(inference_interpreter(saved, args.policy_python))
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        inference_options = {key: getattr(args, key) for key in (
            "temporal_agg", "temporal_coeff", "temporal_horizon", "replan_every", "policy_python", "action_backend", "frs")}
        if args.policy_type in EXTERNAL_TYPES:
            inference_options.update(prompt_source=args.prompt_source, prompt=args.prompt)
        print(json.dumps(dict(
            checkpoint=str(args.checkpoint), policy_type=args.policy_type,
            suite=args.suite, task_id=args.task_id, collection_index=args.collection_index,
            task_definition_source=task_metadata["task_definition_source"],
            nominal_recording_alignment=task_metadata["recording_alignment"],
            seeds=args.seeds, max_steps=args.max_steps, catalog_max_steps=args.catalog_max_steps,
            video_mode=args.video_mode,
            output_dir=str(args.output_dir.expanduser().resolve()),
            saved_execution={key: saved[key] for key in (
                "chunk_size", "horizon", "n_obs_steps", "n_action_steps", "temporal_ensemble_coeff") if key in saved},
            inference_options=inference_options,
            perturbations={name: look.to_dict() for name, look in looks},
            simulator_arguments=simulator_arguments,
        ), indent=2))
        return
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        raise FileExistsError(f"Evaluation requires an empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.enable_cameras = True

    from benchmark.learning.perturbations import run_evaluation_looks
    with simulation_app(AppLauncher(args)) as app, EvaluationRun(
            args, dataset=dataset, task_metadata=task_metadata, saved_config=saved) as run:
        run_evaluation_looks(app, args, looks, run)


if __name__ == "__main__":
    main()
