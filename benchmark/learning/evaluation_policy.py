"""Load a policy and prepare its live evaluation observations."""
import json

from benchmark.backends.gsmini.markers import deformation_image, marker_image
from benchmark.contracts import TACTILE_CAMERAS, VISION_CAMERAS, camera_image, resize_rgb
from policy import EXTERNAL_TYPES, FRS_POLICIES

TACTILE_OVERLAYS = {
    f"{name}_{camera.removeprefix('gsmini_')}": (camera, render)
    for camera in TACTILE_CAMERAS
    for name, render in (("marker", marker_image), ("deformation", deformation_image))
}


def policy_camera_tensor(image, camera, spec, kind, saved_config):
    """Apply the same RGB grid, channel order and scale used by this checkpoint."""
    import torch

    if camera in VISION_CAMERAS and tuple(image.shape) != spec.camera_shape(camera):
        pixels = resize_rgb(image.cpu().numpy(), spec.camera_shape(camera))
        image = torch.from_numpy(pixels).to(image.device)
    image = image.permute(2, 0, 1)
    if kind not in EXTERNAL_TYPES:
        image = image.float().div_(255.0)
    if kind == "diffusion":
        from torchvision.transforms.functional import resize
        shape = saved_config["input_features"][f"observation.images.{camera}"]["shape"]
        image = resize(image, shape[-2:], antialias=True)
    return image


def read_policy_observation(env, spec, kind, saved_config, *, policy_views, observe, tactile_views=(),
                            writers=None):
    """Read each required pre-action sensor once for inference and video."""
    import torch

    observation = {}
    if observe:
        observation["observation.state"] = env.scene["robot"].data.joint_pos[0].float().clone()
    if not observe:
        policy_views = tactile_views = ()
    writers = writers or {}
    views = (*policy_views, *tactile_views, *writers)
    if not views:
        return observation
    overlays = {view: TACTILE_OVERLAYS[view] for view in views if view in TACTILE_OVERLAYS}
    sensors = dict.fromkeys(overlays[view][0] if view in overlays else view for view in views)
    frames = {}
    for camera in sensors:
        image = camera_image(env, camera)
        frames[camera] = image.cpu() if kind in EXTERNAL_TYPES else image
    motion = {camera: env.scene[camera].data.output["marker_motion"][0].detach().cpu().numpy()
              for camera in dict.fromkeys(camera for camera, _ in overlays.values())}
    pixels = {camera: frame.cpu().numpy() for camera, frame in frames.items() if camera in writers or camera in motion}
    for view, (camera, render) in overlays.items():
        pixels[view] = render(pixels[camera], motion[camera])
        if view in policy_views or view in tactile_views:
            frames[view] = torch.from_numpy(pixels[view]).to(frames[camera].device)
    for view, write in writers.items():
        write(pixels[view])
    for view in policy_views:
        observation[f"observation.images.{view}"] = policy_camera_tensor(frames[view], view, spec, kind, saved_config)
    for view in tactile_views:
        observation[f"observation.images.{view}"] = frames[view]
    return observation


def load_evaluation_policy(args, spec, saved_config):
    report = {}
    binding = getattr(args, "cotrain_binding", None)
    kind = args.policy_type
    ensemble = None
    action_agg = None
    if kind in EXTERNAL_TYPES:
        from policy.rollout import NativePolicyRunner
        native_coefficient = args.temporal_coeff if kind in FRS_POLICIES else None
        runner = NativePolicyRunner(args.checkpoint, runtime_python=args.policy_python, device=args.device,
                                    action_backend=args.action_backend, frs=args.frs,
                                    temporal_coefficient=native_coefficient, temporal_horizon=args.temporal_horizon)
        runner.prompt = args.prompt
        if runner.task_index is not None:
            runner.task_index = args.collection_index
            report["policy_task_index"] = args.collection_index
        report.update(prompt=runner.prompt, prompt_source=args.prompt_source)
        coefficient = runner.temporal_coefficient
        n_obs_steps, chunk_size = 1, runner.cfg["chunk_size"]
        ensemble = runner.ensembler
        if ensemble is None:
            prefix = runner.cfg["n_action_steps"]
            action_agg = "none; execute saved native absolute-target prefix"
        else:
            prefix = 1
        if kind in FRS_POLICIES:
            report.update(action_backend=runner.action_backend, cuda_graphs=runner.cuda_graphs,
                          diffusion_steps=runner.diffusion_steps, frs=runner.frs, tac_frs=runner.tac_frs)
        if kind == "tacmind0":
            report.update(action_precision=runner.action_precision, tactile_views=list(runner.tactile_views))
        if report.get("frs") or report.get("tac_frs"):
            report.update(frs_reference="current_action", frs_reference_space="policy_normalized",
                          frs_sampling_chain="forward_reverse_forward")
    elif binding and kind == "act":
        from policy.act.cotrain import RelativeACT
        runner = RelativeACT(args.checkpoint, saved_config, binding, args.collection_index,
                             device=args.device, horizon=args.temporal_horizon)
        n_obs_steps, prefix, chunk_size = (saved_config[key] for key in ("n_obs_steps", "n_action_steps", "chunk_size"))
        coefficient = saved_config["temporal_ensemble_coeff"]
        ensemble = runner.ensemble
    else:
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.configs.policies import PreTrainedConfig
        from draccus import decode
        policy_class = get_policy_class(kind)
        config = decode(PreTrainedConfig, saved_config)
        config.device = args.device
        if binding:
            # DP returns this many future actions from the current observation for each ensemble update.
            config.n_action_steps = args.temporal_horizon
        policy = policy_class.from_pretrained(args.checkpoint, config=config)
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config, pretrained_path=args.checkpoint,
            preprocessor_overrides={"device_processor": {"device": args.device}},
            postprocessor_overrides={"device_processor": {"device": args.device}},
        )
        n_obs_steps, prefix = policy.config.n_obs_steps, policy.config.n_action_steps
        if kind == "act":
            from policy.act import TemporalACTPolicy
            runner = TemporalACTPolicy(policy, preprocessor, postprocessor)
            chunk_size = policy.config.chunk_size
            coefficient = policy.config.temporal_ensemble_coeff
            if coefficient is None:
                action_agg = "none; execute the saved ACT prefix"
            else:
                ensemble = policy.temporal_ensembler
        else:
            chunk_size = policy.config.horizon
            report["num_inference_steps"] = policy.diffusion.num_inference_steps
            if binding:
                from policy.diffusion.cotrain import RelativeDiffusion
                coefficient = args.temporal_coeff
                runner = RelativeDiffusion(policy, preprocessor, postprocessor, task_index=args.collection_index,
                                           task_count=len(binding["plan"]["tasks"]), coefficient=coefficient)
                ensemble = runner.ensemble
            else:
                from policy.diffusion import ChunkDiffusionPolicy
                runner = ChunkDiffusionPolicy(policy, preprocessor, postprocessor)
                coefficient = None
                action_agg = "none; execute the saved DP prefix"

    if ensemble is not None:
        report.update(temporal_ensemble_horizon=ensemble.chunk_size,
                      temporal_accumulation_dtype=str(ensemble.ensemble_weights.dtype))
    replan_every_steps = 1 if coefficient is not None else prefix
    report.update(
        action_space=spec.action_space, action_representation=spec.action_representation,
        policy_type=kind, image_inputs=list(runner.views), n_obs_steps=n_obs_steps, chunk_size=chunk_size,
        n_action_steps=prefix, replan_every_steps=replan_every_steps,
        action_aggregation=action_agg or f"absolute-target temporal ensembling (coeff={coefficient})",
        temporal_aggregation=coefficient is not None,
        temporal_coefficient=coefficient,
    )
    if binding:
        validation = json.loads((args.checkpoint / "validation.json").read_text())
        report.update(policy_task_index=args.collection_index, selected_checkpoint_step=validation["step"],
                      tactile_input=any(camera in TACTILE_CAMERAS for camera in runner.views),
                      inference_weights="EMA" if validation.get("ema_steps") == validation["step"] else "checkpoint",
                      action_representation="7 joint deltas relative to the generating observation; absolute continuous gripper")
    return runner, report
