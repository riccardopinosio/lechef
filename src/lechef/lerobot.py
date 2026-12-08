"""LeRobot glue: policy adapters and the rollout for its policies.

Imports LeRobot lazily, so the rest of the package does not need it.

LeRobot's flow-matching policies sample their chunk by calling
``euler_integrate`` (from ``lerobot.policies.common.flow_matching``) through a
name imported into their own modeling module. :func:`adapter_for` patches that
name for the policy's module. Verified for SmolVLA (LeRobot 0.7.1);
the same call exists in pi0, pi0.5 and GR00T N1.7 but has not been run there.
"""

from __future__ import annotations

import importlib
import os
import warnings
from pathlib import Path

import torch

from .enforcement.guided import SamplerPatch
from .enforcement.rollout import DeltaEE
from .session import Result, Session

__all__ = ["adapter_for", "action_dim_of", "normalizers", "delta_ee", "libero", "LiberoSession", "calibration_path"]

# policy class name -> the module whose ``euler_integrate`` its sampler calls
MODULES = {
    "SmolVLAPolicy": "lerobot.policies.smolvla.modeling_smolvla",
    "PI0Policy": "lerobot.policies.pi0.modeling_pi0",
    "PI05Policy": "lerobot.policies.pi05.modeling_pi05",
}
VERIFIED = {"SmolVLAPolicy"}


def action_dim_of(policy) -> int:
    """The policy's real action dimension (its chunks may be padded wider)."""
    feature = policy.config.output_features["action"]
    return int(feature.shape[0])


def adapter_for(policy) -> SamplerPatch:
    name = type(policy).__name__
    if name not in MODULES:
        raise NotImplementedError(f"no adapter for {name}; known: {sorted(MODULES)}. Build a SamplerPatch "
                                  "on the module whose sample_actions calls euler_integrate.")
    if name not in VERIFIED:
        warnings.warn(f"the {name} adapter has not been tested; check it with GuidedPolicy(check=True)")
    return SamplerPatch(importlib.import_module(MODULES[name]), "euler_integrate", action_dim=action_dim_of(policy))


def normalizers(postprocessor):
    """``(unnormalize, normalize)`` for actions, from a LeRobot postprocessor
    with mean/std action statistics: the policy samples in normalised units,
    the rollout needs environment units."""
    from lerobot.utils.constants import ACTION

    step = next(s for s in postprocessor.steps if type(s).__name__ == "UnnormalizerProcessorStep")
    mean = torch.as_tensor(step.stats[ACTION]["mean"], dtype=torch.float32)
    std = torch.as_tensor(step.stats[ACTION]["std"], dtype=torch.float32) + step.eps
    return (lambda a: a * std + mean), (lambda a: (a - mean) / std)


def delta_ee(postprocessor, calibration: str | Path | tuple[float, float, float], **kwargs) -> DeltaEE:
    """The end-effector rollout for a LeRobot policy acting in delta-EE space
    (LIBERO), in the policy's normalised units. ``calibration`` is a file
    written by :mod:`lechef.records.calibration` or the scale itself."""
    unnormalize, normalize = normalizers(postprocessor)
    if isinstance(calibration, (str, Path)):
        from .records.calibration import load
        scale = tuple(load(calibration)["scale"])
    else:
        scale = tuple(calibration)
    return DeltaEE(scale, unnormalize=unnormalize, normalize=normalize, **kwargs)


# --- LIBERO through LeRobot: a session that builds its pieces and runs episodes ---------------------------------

LIBERO_STEP = 0.05                          # LIBERO's control step, seconds
LIBERO_SCALE = (0.0106, 0.0125, 0.0106)     # metres the hand moves per unit of action, per axis (lechef-calibrate)
LIBERO_POLICIES = {
    # checkpoint -> (revision, LIBERO's camera names -> the checkpoint's, the calibration of its advice)
    "lerobot/smolvla_libero": ("a24f1f380461b665158d52acd140152c79e8b36d",
                               {"observation.images.image": "observation.images.camera1",
                                "observation.images.image2": "observation.images.camera2"},
                               "smolvla_libero.txt"),
}


def calibration_path(name: str) -> Path:
    """A calibration file shipped with the library (the numbers of the advice, fitted for a policy): in the
    installed package (``lechef/calibrations/``: not ``calibration``, which is a module), or in ``calibration/``
    at the root of a source checkout."""
    here = Path(__file__).resolve().parent
    for folder in (here / "calibrations", here.parents[1] / "calibration"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"calibration file {name!r} not found next to the package or in the source tree")


def libero(policy: str = "lerobot/smolvla_libero", suite: str = "libero_spatial", task_id: int = 0, *,
           device: str = "cuda", revision: str | None = None, cameras: dict | None = None,
           calibration: str | Path | None = None, limits: bool = False, single_sample: bool = False,
           domain=None) -> "LiberoSession":
    """A session in LIBERO: the simulator's task ``task_id`` of ``suite`` and the LeRobot checkpoint ``policy``,
    built as ``lerobot-eval`` builds them, one action executed per policy call.

    For a checkpoint the library knows (``lerobot/smolvla_libero``) the revision, the camera names and the
    calibration of the advice are filled in; for another, give ``cameras`` (LIBERO's names to the checkpoint's)
    and ``calibration`` (a settings file with the advice's numbers for that policy; without it the advice runs
    on the classes' default numbers, which are not that policy's). Needs ``lerobot[libero]`` and a GPU.
    Rendering is headless (``MUJOCO_GL=egl``) unless the variable is already set.

    ``limits``: also read how near the arm is to its physical limits at every step (joint stops, torques:
    :class:`lechef.world.sim.SimWorldState`), for runs that report whether the arm was within them.
    ``single_sample``: render one sample per pixel, for the whole process (:func:`lechef.world.sim.single_sample`):
    an episode then reproduces itself step for step, where MuJoCo's default anti-aliasing lets two runs part.
    It changes the images the policy sees, and can change an episode's outcome: for comparing code, not for
    measuring a policy."""
    return LiberoSession(policy, suite, task_id, device=device, revision=revision, cameras=cameras, calibration=calibration,
                         limits=limits, single_sample=single_sample, domain=domain)


class LiberoSession(Session):
    """See :func:`libero`. ``task`` is the task as LIBERO states it (its BDDL file, read by
    :func:`lechef.task.layer.parse_bddl`); ``settings`` are LIBERO's arm (``rules/settings/libero.txt``) and the policy's
    calibration; ``world`` is read from the simulator at every step of :meth:`run`."""

    def __init__(self, policy: str, suite: str, task_id: int, *, device: str = "cuda", revision=None, cameras=None,
                 calibration=None, limits: bool = False, single_sample: bool = False, domain=None):
        os.environ.setdefault("MUJOCO_GL", "egl")
        self.limits, self.single_sample = limits, single_sample
        if single_sample:
            from .world.sim import single_sample as one_render_sample
            one_render_sample()
        try:
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.envs import make_env, make_env_pre_post_processors
            from lerobot.envs.configs import LiberoEnvConfig
            from lerobot.envs.factory import descriptor_features
            from lerobot.policies import make_policy, make_pre_post_processors
            from libero.libero import benchmark, get_libero_path
        except ImportError as e:
            raise ImportError(f"a LIBERO session needs LeRobot with LIBERO, which this environment does not have "
                              f"({e}): pip install \"lerobot[libero]\" (checked with LeRobot 0.7.1). The rest of "
                              f"the library does not need it: lechef.Session takes a policy, a rollout and a world "
                              f"of your own") from e

        from .task.layer import parse_bddl, rules_path

        known = LIBERO_POLICIES.get(policy)
        revision = revision or (known[0] if known else None)
        cameras = cameras if cameras is not None else (known[1] if known else {})
        if calibration is None and known is not None:
            calibration = calibration_path(known[2])
        self.name, self.suite, self.task_id, self.device = policy, suite, task_id, device
        config = PreTrainedConfig.from_pretrained(policy, revision=revision)
        config.pretrained_path, config.device, config.n_action_steps = Path(policy), device, 1
        env_config = LiberoEnvConfig(task=suite, task_ids=[task_id])
        envs = make_env(env_config, n_envs=1, use_async_envs=False)
        self.env = next(e for tasks in envs.values() for e in tasks.values())
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_config, policy_cfg=config)
        if getattr(self.env, "descriptor", None) is not None:
            env_config.features = descriptor_features(self.env.descriptor)
        model = make_policy(cfg=config, env_cfg=env_config, rename_map=cameras)
        model.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=config, pretrained_path=config.pretrained_path, pretrained_revision=config.pretrained_revision,
            preprocessor_overrides={"device_processor": {"device": str(model.config.device)},
                                    "rename_observations_processor": {"rename_map": cameras}})
        t = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
        task = parse_bddl(Path(os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)).read_text())
        settings = [rules_path("settings/libero.txt")] + ([Path(calibration)] if calibration is not None else [])
        super().__init__(model, delta_ee(self.post, LIBERO_SCALE), None, task=task, settings=settings, domain=domain)
        self._dealt = 0                      # LIBERO deals its fixed starting states in order, one per reset

    @property
    def instruction(self) -> str:
        return self.env.call("task_description")[0]

    def run(self, chef, *, state: int = 0, seed: int = 0, trace: str | Path | None = None,
            max_steps: int | None = None, detail: str = "full", video: bool | None = None, notes=None,
            **meta) -> Result:
        """One episode with ``chef``, from LIBERO's fixed starting state ``state``, the policy's noise seeded with
        ``seed + state``. ``trace``: write what every layer computed at each step to this file (e.g.
        ``zone.trace.jsonl.gz``) and the episode's video beside it (needs ``imageio``); look at it with
        :func:`lechef.view`. Tracing changes no action.

        For recording many episodes: ``detail="light"`` writes a light trace (:mod:`lechef.records.trace`: all that a
        score is computed from, a tenth of the size) and, unless ``video=True``, no video. ``notes``: a function
        ``notes(session) -> dict`` called after every step of the simulator, whose values go into that step's
        record beside the action sent to the environment (``env_action``). ``meta``: more for the trace's
        header. The trace ends with the world after the last action."""
        import numpy as np
        from lerobot.envs import preprocess_observation
        from lerobot.envs.utils import prepare_canonical_observation
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action
        from lerobot.utils.constants import ACTION
        from lerobot.utils.random_utils import set_seed

        from .world.sim import SimWorldState

        env = self.env
        if state < self._dealt:
            raise ValueError(f"LIBERO deals its starting states in order and this session is past state {state} "
                             f"(the next is {self._dealt}): run the states in increasing order, or open a new session")
        for _ in range(self._dealt, state):                       # walk past the states not run
            env.reset(seed=[seed])
        self._dealt = state + 1
        set_seed(seed + state)
        chef.reset(), self.pre.reset(), self.post.reset()
        chef.hook.reset(10_000 + seed + state, self.device)
        observation, _ = env.reset(seed=[seed + state])
        inner = getattr(env, "envs", None) or env._envs
        world = SimWorldState(getattr(inner[0], "unwrapped", inner[0]), limits=self.limits)
        book = getattr(chef, "book", None)
        world = book.around(world) if book is not None else world
        prepare = prepare_canonical_observation if env.metadata.get("canonical_observations", False) else preprocess_observation
        limit = env.call("_max_episode_steps")[0]
        limit = limit if max_steps is None else min(limit, max_steps)
        trace = Path(trace) if trace is not None else None
        video = (detail == "full") if video is None else video
        frames, done, steps = [], False, 0
        if trace is not None:
            chef.start_trace(trace, detail=detail, suite=self.suite, task=self.task_id, episode=state, seed=seed + state,
                             arm="guided" if chef.enabled else "plain", policy=self.name,
                             rules=book.source if book is not None else None, instruction=self.instruction,
                             fps=round(1 / LIBERO_STEP), single_sample=self.single_sample, **meta)
        for steps in range(1, limit + 1):
            snapshot = world.snapshot()                           # one read of the world per control step
            if trace is not None and video:                       # the frame the policy sees at this step
                pixels = observation["pixels"] if "pixels" in observation else observation
                frames.append(next(np.asarray(v) for v in (pixels.values() if isinstance(pixels, dict) else [pixels])
                                   if np.asarray(v).dtype == np.uint8 and np.asarray(v).ndim == 4)[0].copy())
            observation = prepare(observation)
            observation["task"] = list(env.call("task_description"))
            with torch.no_grad():
                action = chef.select_action(self.pre(self.env_pre(observation)), snapshot=snapshot)
            action = transition_to_policy_action(policy_output_to_transition(action))
            sent = self.env_post({ACTION: self.post(action)})[ACTION].to("cpu").numpy()
            observation, _, terminated, truncated, info = env.step(sent)
            if trace is not None:
                chef.tracer.note(env_action=sent[0], **(notes(self) if notes is not None else {}))
            done = bool(np.any(info["final_info"]["is_success"] if "final_info" in info else info.get("is_success", False)))
            if terminated[0] or truncated[0]:
                break
        film = None
        if trace is not None:
            if video:
                try:
                    import imageio
                    film = trace.with_name(trace.name.split(".trace.")[0].split(".jsonl")[0] + ".mp4")
                    imageio.mimsave(film, frames, fps=round(1 / LIBERO_STEP))
                except ImportError:
                    film = None
            chef.stop_trace(last=world.snapshot(), success=done, steps=steps, video=film.name if film is not None else None)
        return Result(done, steps, steps * LIBERO_STEP, chef.violations, trace, film)

    def close(self) -> None:
        super().close()                                           # the chefs made here
        self.env.close()
