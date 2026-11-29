"""Chain the three stage policies into one motion: pick1 -> pick2 -> push.

    just run-all                                   # real run on the arm
    just run-all --replay pick                     # offline test: replay a recorded episode, arm not used
    just run-all --replay stack_1_00:0,stack_2_02:0,push_02:0   # ...one recording per stage: the whole chain
    just run-all --replay pick --policy outputs/pulled/stack_all_act   # ...with one policy for every stage
    just run-all --n-action-steps 25               # re-plan every 25 steps (0.8 s) instead of every 100
    just run-all --ensemble                        # re-plan every step and blend (temporal ensembling)
    just run-all --stage pick2=outputs/pulled/stack_2_all_chunk50_act   # swap one stage's policy (repeatable)

One process connects the arm and cameras once and keeps all three policies in memory, so the arm stays
powered between stages. (Running `just rollout` three times would cut the motor torque at every
reconnect and the arm would sag.)

HOME is the pose the arm is in when you start. Every recorded episode should start and end there.

Each stage:
  1. reset the policy (drop its queued actions), then run it at 30 Hz;
  2. the stage is done when the arm has left HOME and come back to it, then stayed still for SETTLE_S
     seconds (push: when the arm has stayed still anywhere, as its recordings don't end at HOME),
     or after the stage's time limit;
  3. the arm is moved back to HOME exactly (a slow scripted move);
  4. the front camera checks the result (scene.py): tower of 2 after pick1, of 3 after pick2.
     By default a failed check is only reported. With --retry the stage is run again (up to RETRIES
     times): only use it once you trust the check on your setup, because a false "failed" makes the
     robot redo a stage that already worked (e.g. grab a cube that is already stacked).

Ctrl-C once: stop, move back to HOME, release the arm. Ctrl-C twice: release the arm immediately.
Edit STAGES below to point at your trained policies (folders made with `just pull-model`).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FPS = 30
CAMERA_ALIASES = {"front": "top", "top": "front"}  # recordings/.env and models may name the front camera either way


@dataclass
class Stage:
    name: str
    policy: str  # folder made by `just pull-model`, e.g. outputs/pulled/pick1_act
    task: str  # task sentence used when recording (ACT ignores it, but keep it consistent)
    max_seconds: float  # time limit: about 1.5x the longest training episode of this stage
    tower: int | None  # tallest tower the front camera must see afterwards (None = don't check)
    returns_home: bool = True  # the recordings end back at HOME; False: the stage ends when the arm stays still


# --- edit here -------------------------------------------------------------------------------
STAGES = [
    Stage("pick1", "outputs/pulled/stack_1_dagger2_act", "pick the first cube and stack it", 60, tower=2),
    Stage("pick2", "outputs/pulled/stack_2_dagger2_act", "pick the second cube and stack it", 60, tower=3),
    Stage("push", "outputs/pulled/push_dagger2_act", "push the tower forward", 40, tower=3,
          returns_home=False),  # push recordings end with the arm forward, not at HOME
]
RETRIES = 2  # extra attempts per stage when the camera check fails (only with --retry)
LEAVE_DEG = 15.0  # a joint this far from HOME (degrees) means the arm has left HOME
BACK_DEG = 10.0  # every joint within this of HOME means the arm is back
SETTLE_S = 1.0  # ...and it has to stay there this long
STILL_DEG = 1.0  # for stages that don't return home: no joint moves more than this in SETTLE_S = still
HOME_MOVE_S = 2.0  # duration of the scripted move back to HOME
# -----------------------------------------------------------------------------------------------


DISPLAY = False  # set by --display: also show cameras, joints and actions in Rerun
LIVE: Path | None = None  # set by --live DIR: camera frames written there ~5 times a second (demo page)
LIVE_EVERY = 6  # control steps between two written frames (30 fps / 6 = 5 fps)


def write_live(obs: dict, cameras: list[str]) -> None:
    """Save the latest frame of each camera as DIR/<camera>.jpg (atomically, for a page that polls them)."""
    for cam in cameras:
        img = obs.get(cam)
        if img is None:
            continue
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            tmp = LIVE / f".{cam}.jpg.tmp"
            tmp.write_bytes(jpg.tobytes())
            tmp.replace(LIVE / f"{cam}.jpg")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Robots: the real arm, or a recorded episode played back (for testing without hardware)
# ---------------------------------------------------------------------------------------------

def real_robot():
    import yaml
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.robots.utils import make_robot_from_config

    cams = yaml.safe_load(os.environ.get("CAMERAS", "") or "{}")
    cameras = {}
    for name, c in cams.items():
        path = c["index_or_path"]
        cameras[name] = OpenCVCameraConfig(
            index_or_path=path if isinstance(path, int) else Path(str(path)),
            width=c.get("width", 640), height=c.get("height", 480), fps=c.get("fps", FPS),
            **({"fourcc": c["fourcc"]} if c.get("fourcc") else {}),
        )
    config = SO101FollowerConfig(port=os.environ.get("FOLLOWER_PORT", "/dev/ttyACM0"),
                                 id=os.environ.get("FOLLOWER_ID", "follower"), cameras=cameras)
    return make_robot_from_config(config)


class ReplayRobot:
    """Plays back recorded episodes as if they were the arm. Actions are compared, not executed.

    One recording: every stage reads it. One per stage (--replay a:0,b:3,c:1): stage i reads recording i,
    so the whole chain runs on realistic frames. Cameras are renamed to the first recording's names.
    """

    robot_type = "so_follower"
    is_connected = True

    def __init__(self, recordings: list[tuple[str, int]]):
        import pyarrow.parquet as pq

        self.recordings, self.frames_of, self.errors_of = [], [], []
        for n, (dataset, episode) in enumerate(recordings):
            root = HERE / "data" / dataset
            info = json.loads((root / "meta" / "info.json").read_text())
            cams = [k.split(".")[-1] for k in info["features"] if k.startswith("observation.images.")]
            if n == 0:
                self.joint_names = info["features"]["observation.state"]["names"]
                self.action_names = info["features"]["action"]["names"]
                self.cameras = cams
            # this recording's camera name for each of ours (front <-> top)
            cam_map = {c: c if c in cams else CAMERA_ALIASES.get(c) for c in self.cameras}
            if not set(cam_map.values()) <= set(cams):
                raise SystemExit(f"data/{dataset} has cameras {cams}, the first recording has {self.cameras}")
            frames = []
            for f in sorted(glob.glob(str(root / "data" / "*" / "*.parquet"))):
                frames.extend(pq.read_table(f, filters=[("episode_index", "=", episode)]).to_pylist())
            if not frames:
                raise SystemExit(f"episode {episode} not found in data/{dataset}")
            self.recordings.append((f"{dataset}:{episode}", cam_map))
            self.frames_of.append(sorted(frames, key=lambda r: r["frame_index"]))
            self.errors_of.append([])
            log(f"replay {n + 1}: data/{dataset} episode {episode}, {len(self.frames_of[-1])} frames")
        self.use_recording(0)
        self.observation_features = {n: float for n in self.joint_names} | {c: (480, 640, 3) for c in self.cameras}
        self.action_features = {n: float for n in self.action_names}

    def use_recording(self, stage_index: int) -> None:
        """Start stage `stage_index` at the beginning of its recording (the same one if there is only one)."""
        self.cur = min(stage_index, len(self.frames_of) - 1)
        if len(self.frames_of) > 1 or stage_index == 0:
            self.i = 0
        self.frames, self.errors = self.frames_of[self.cur], self.errors_of[self.cur]
        self.cam_map = self.recordings[self.cur][1]

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def done(self) -> bool:
        return self.i >= len(self.frames) - 1

    def get_observation(self) -> dict:
        r = self.frames[self.i]
        obs = {n: float(v) for n, v in zip(self.joint_names, r["observation.state"])}
        for c in self.cameras:
            img = r[f"observation.images.{self.cam_map[c]}"]
            bgr = cv2.imdecode(np.frombuffer(img["bytes"], np.uint8), cv2.IMREAD_COLOR)
            obs[c] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return obs

    def send_action(self, action: dict) -> dict:
        recorded = np.array(self.frames[self.i]["action"], dtype=float)
        sent = np.array([action[n] for n in self.action_names], dtype=float)
        self.errors.append(np.abs(sent - recorded))
        self.i = min(self.i + 1, len(self.frames) - 1)
        return action


# ---------------------------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------------------------

class StagePolicy:
    """One trained policy with its pre/post-processing, as LeRobot's rollout loads it."""

    def __init__(self, path: Path, device: str, n_action_steps: int | None = None, ensemble: float | None = None,
                 amp: bool = False):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        model = path / "checkpoints" / "last" / "pretrained_model"
        if not model.exists():
            model = path  # also accept the pretrained_model folder itself
        if not (model / "config.json").exists():
            raise FileNotFoundError(f"no trained policy in {path} (bring one back with `just pull-model`)")
        cfg = PreTrainedConfig.from_pretrained(model)
        cfg.pretrained_path = model
        cfg.device = device
        # time horizons at run time (no retraining): re-plan every n steps, or every step with ensembling
        if ensemble is not None:
            cfg.n_action_steps, cfg.temporal_ensemble_coeff = 1, ensemble
        elif n_action_steps is not None:
            cfg.n_action_steps = min(n_action_steps, cfg.chunk_size)
        self.policy = get_policy_class(cfg.type).from_pretrained(model, config=cfg)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=model,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.device = device
        self.config = cfg
        self.amp = amp and device == "cuda"  # mixed precision: ~1/3 faster on the GPU, same actions

    def reset(self) -> None:
        self.policy.reset()  # drop the queued action chunk and any history
        for p in (self.pre, self.post):
            if hasattr(p, "reset"):
                p.reset()

    def act(self, frame: dict, task: str, robot_type: str):
        import torch
        from lerobot.common.control_utils import predict_action

        return predict_action(frame, self.policy, torch.device(self.device), self.pre, self.post,
                              use_amp=self.amp, task=task, robot_type=robot_type)


# ---------------------------------------------------------------------------------------------
# The orchestrator
# ---------------------------------------------------------------------------------------------

class Orchestrator:
    def __init__(self, robot, policies: dict[str, StagePolicy], replay: bool):
        from lerobot.processor import make_default_processors
        from lerobot.utils.feature_utils import hw_to_dataset_features

        self.robot, self.policies, self.replay = robot, policies, replay
        _, self.action_proc, self.obs_proc = make_default_processors()
        self.joints = [k for k, v in robot.observation_features.items() if v is float]
        self.action_keys = list(robot.action_features)
        self.cameras = [k for k, v in robot.observation_features.items() if isinstance(v, tuple)]
        # a camera the policies know by its other name (front <-> top) is renamed before it reaches them
        wanted_all = {k.split(".")[-1] for p in policies.values() for k in p.config.input_features
                      if k.startswith("observation.images.")}
        self.alias = {c: CAMERA_ALIASES[c] for c in self.cameras
                      if c not in wanted_all and CAMERA_ALIASES.get(c) in wanted_all}
        if self.alias:
            log("cameras renamed for the policies: " + ", ".join(f"{a} → {b}" for a, b in self.alias.items()))
        self.features = hw_to_dataset_features(
            {self.alias.get(k, k): v for k, v in robot.observation_features.items()}, "observation")
        policy_cams = [self.alias.get(c, c) for c in self.cameras]
        for name, p in policies.items():
            n = p.config.output_features["action"].shape[0]
            if n != len(self.action_keys):
                raise SystemExit(f"{name}: the policy outputs {n} actions, the arm has {len(self.action_keys)}")
            wanted = {k.split(".")[-1] for k in p.config.input_features if k.startswith("observation.images.")}
            if not wanted <= set(policy_cams):
                raise SystemExit(f"{name}: the policy wants cameras {sorted(wanted)}, CAMERAS has {self.cameras}")
        self.stop = False
        self.home: np.ndarray | None = None

    # -- helpers --
    def state(self, obs: dict) -> np.ndarray:
        return np.array([obs[k] for k in self.joints], dtype=float)

    def arm_only(self, v: np.ndarray) -> np.ndarray:  # the gripper opens and closes on its own: ignore it
        return np.array([x for k, x in zip(self.joints, v) if not k.startswith("gripper")])

    def send(self, action: dict, obs: dict) -> None:
        self.robot.send_action(self.action_proc((action, obs)))

    def tick(self, started: float) -> None:
        if not self.replay:
            time.sleep(max(0.0, started + 1 / FPS - time.perf_counter()))

    # -- stage pieces --
    def run_stage(self, stage: Stage) -> str:
        """Run one stage's policy until the arm is back at HOME and still, or the time limit."""
        from lerobot.utils.constants import OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        policy = self.policies[stage.name]
        policy.reset()
        left_home, still_since, step = False, None, 0
        recent: list[np.ndarray] = []  # arm poses over the last SETTLE_S, for stages that end anywhere
        self.infer_ms: list[float] = []
        while not self.stop:
            t0 = time.perf_counter()
            obs = self.robot.get_observation()
            renamed = {self.alias.get(k, k): v for k, v in obs.items()}
            frame = build_dataset_frame(self.features, self.obs_proc(renamed), prefix=OBS_STR)
            t_inf = time.perf_counter()
            out = policy.act(frame, stage.task, self.robot.robot_type).squeeze(0).cpu().numpy()
            self.infer_ms.append((time.perf_counter() - t_inf) * 1000)
            action = {k: float(out[i]) for i, k in enumerate(self.action_keys)}
            self.send(action, obs)
            if LIVE and step % LIVE_EVERY == 0:
                write_live(obs, self.cameras)
            if DISPLAY:
                from lerobot.utils.visualization_utils import log_visualization_data

                log_visualization_data("rerun", observation=obs, action=action)  # as lerobot-record --display_data
            step += 1
            seconds = step / FPS  # counted in control steps, so replays run faster than real time

            dist = np.abs(self.arm_only(self.state(obs)) - self.arm_only(self.home))
            if not stage.returns_home:
                recent = (recent + [self.arm_only(self.state(obs))])[-int(SETTLE_S * FPS):]
                left_home = left_home or dist.max() > LEAVE_DEG
                if left_home and len(recent) == int(SETTLE_S * FPS) and np.ptp(recent, axis=0).max() < STILL_DEG:
                    return f"arm still after {seconds:.1f} s"
            elif dist.max() > LEAVE_DEG:
                left_home, still_since = True, None
            elif left_home and dist.max() < BACK_DEG:
                still_since = seconds if still_since is None else still_since
                if seconds - still_since >= SETTLE_S:
                    return f"back at HOME after {seconds:.1f} s"
            else:
                still_since = None
            if seconds >= stage.max_seconds:
                return f"time limit ({stage.max_seconds:.0f} s)"
            if self.replay and self.robot.done():
                return f"end of the recording ({seconds:.1f} s)"
            self.tick(t0)
        return "stopped"

    def go_home(self) -> None:
        """Slow straight-line move of every joint (gripper included) back to HOME."""
        if self.replay or self.home is None:
            return
        obs = self.robot.get_observation()
        start = self.state(obs)
        steps = max(1, int(HOME_MOVE_S * FPS))
        for i in range(1, steps + 1):
            t0 = time.perf_counter()
            target = start + (self.home - start) * i / steps
            self.send({k: float(v) for k, v in zip(self.action_keys, target)}, obs)  # same motor order
            self.tick(t0)

    def tower_height(self) -> int:
        """Tallest tower the front camera sees (0 if it can't tell)."""
        from scene import detect, normalise, stacks

        cam = next((c for c in ("top", "front") if c in self.cameras), None)
        if cam is None:
            log(f"  no 'top' or 'front' camera in {self.cameras}: can't check the tower")
            return 0
        rgb = self.robot.get_observation()[cam]
        cubes = detect(normalise(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
        return max((len(t) for t in stacks(cubes)), default=0) if cubes else 0

    # -- the whole run --
    def warm_up(self) -> None:
        """One prediction per policy before the arm moves: the first one on the GPU takes ~0.3 s."""
        from lerobot.utils.constants import OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        obs = self.robot.get_observation()
        frame = build_dataset_frame(self.features, self.obs_proc({self.alias.get(k, k): v for k, v in obs.items()}),
                                    prefix=OBS_STR)
        for name, p in self.policies.items():
            p.act(frame, name, self.robot.robot_type)
            p.reset()

    def run(self, stages: list[Stage], check_scene: bool, retry: bool = False) -> bool:
        self.warm_up()
        self.home = self.state(self.robot.get_observation())
        log("HOME = " + ", ".join(f"{k.split('.')[0]} {v:.0f}" for k, v in zip(self.joints, self.home)))
        for n, stage in enumerate(stages):
            for attempt in range(1, RETRIES + 2):
                if hasattr(self.robot, "use_recording"):
                    self.robot.use_recording(n)
                log(f"▶ {stage.name} (attempt {attempt}): {stage.policy}")
                why = self.run_stage(stage)
                log(f"  {stage.name} ended: {why}")
                if self.infer_ms:
                    ms = np.array(self.infer_ms)
                    slow = int((ms > 1000 / FPS).sum())
                    log(f"  inference: mean {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f} ms, max {ms.max():.0f} ms"
                        f" ({slow} of {len(ms)} steps over the {1000 / FPS:.0f} ms budget)")
                if self.stop:
                    return False
                self.go_home()
                if not check_scene or stage.tower is None:
                    break
                height = self.tower_height()
                if height >= stage.tower:
                    log(f"  ✓ camera sees a tower of {height}")
                    break
                log(f"  ✗ camera sees a tower of {height}, expected {stage.tower}")
                if not retry:
                    log("  (not retrying: add --retry to redo a stage when the check fails)")
                    break
                if attempt == RETRIES + 1:
                    log(f"■ giving up on {stage.name}")
                    return False
        log("■ all stages done")
        return True


def main(all_stages: list[Stage] | None = None, description: str | None = None) -> None:
    """The command line. Other scripts (e.g. orchestrate_task3.py) call it with their own stages and help text."""
    all_stages = STAGES if all_stages is None else all_stages
    ap = argparse.ArgumentParser(description=description or __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", metavar="DATASET[:EP],...",
                    help="test offline on recorded episodes of data/DATASET: one for all stages, or one per stage "
                         "(e.g. stack_1_00:0,stack_2_02:1,push_02:0)")
    ap.add_argument("--episode", type=int, default=0, help="episode to replay (default 0)")
    ap.add_argument("--policy", help="use this one policy folder for every stage (e.g. while testing)")
    ap.add_argument("--stage", action="append", default=[], metavar="NAME=PATH",
                    help="use another policy folder for one stage, e.g. pick2=outputs/pulled/stack_2_pool_act")
    ap.add_argument("--stages", default=",".join(s.name for s in all_stages),
                    help="which stages to run, in order (default: all)")
    ap.add_argument("--no-check", action="store_true", help="skip the camera check between stages")
    ap.add_argument("--retry", action="store_true", help="redo a stage when the camera check fails")
    ap.add_argument("--n-action-steps", type=int, metavar="N",
                    help="re-plan every N steps instead of the trained value (e.g. 25 = every 0.8 s)")
    ap.add_argument("--amp", action="store_true", help="mixed precision on the GPU: ~1/3 faster inference")
    ap.add_argument("--live", type=Path, metavar="DIR",
                    help="write the camera frames to DIR/<camera>.jpg about 5 times a second (for `just demo`)")
    ap.add_argument("--display", action="store_true",
                    help="show the camera views, joints, actions and stage log live in Rerun")
    ap.add_argument("--ensemble", type=float, nargs="?", const=0.01, metavar="COEFF",
                    help="temporal ensembling: re-plan every step and blend predictions (default coeff 0.01)")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_name = {s.name: s for s in all_stages}
    override = {}
    for item in args.stage:
        name, sep, path = item.partition("=")
        if not sep or name not in by_name:
            raise SystemExit(f"--stage {item!r}: use NAME=PATH with NAME one of {list(by_name)}")
        override[name] = path
    stages = []
    for name in args.stages.split(","):
        if name not in by_name:
            raise SystemExit(f"unknown stage {name!r}; the stages are {list(by_name)}")
        s = by_name[name]
        stages.append(Stage(s.name, override.get(name) or args.policy or s.policy, s.task, s.max_seconds, s.tower,
                            s.returns_home))

    log(f"loading {len(stages)} policies on {device}...")
    policies = {s.name: StagePolicy(HERE / s.policy, device, args.n_action_steps, args.ensemble, args.amp)
                for s in stages}
    for s in stages:
        c = policies[s.name].config
        log(f"  {s.name:6s} {s.policy}: predicts {c.chunk_size} steps ({c.chunk_size / FPS:.1f} s), re-plans every "
            f"{c.n_action_steps} step(s)" + (f", temporal ensembling {c.temporal_ensemble_coeff}" if c.temporal_ensemble_coeff else "")
            + (", mixed precision" if args.amp else ""))

    if args.replay:
        recs = [(d, int(e) if e else args.episode) for d, _, e in (x.partition(":") for x in args.replay.split(","))]
        if len(recs) > 1 and len(recs) != len(stages):
            raise SystemExit(f"--replay has {len(recs)} recordings for {len(stages)} stages: give one, or one per stage")
        robot = ReplayRobot(recs)
    else:
        robot = real_robot()
    if args.live:
        global LIVE
        LIVE = args.live if args.live.is_absolute() else HERE / args.live
        LIVE.mkdir(parents=True, exist_ok=True)
    if args.display:
        from lerobot.utils.visualization_utils import init_visualization

        global DISPLAY
        init_visualization("rerun", session_name="orchestrator")  # opens the Rerun viewer
        DISPLAY = True
    orch = Orchestrator(robot, policies, replay=bool(args.replay))

    def on_sigint(*_):
        if orch.stop:  # second Ctrl-C: let it raise and release the arm right away
            signal.signal(signal.SIGINT, signal.default_int_handler)
            raise KeyboardInterrupt
        log("Ctrl-C: stopping and going back to HOME (Ctrl-C again to release the arm now)")
        orch.stop = True

    signal.signal(signal.SIGINT, on_sigint)
    robot.connect()
    ok = False
    try:
        ok = orch.run(stages, check_scene=not args.no_check, retry=args.retry)  # in a replay: the recording's last frame
        if orch.stop:
            orch.go_home()
    except KeyboardInterrupt:
        log("released immediately")
    finally:
        robot.disconnect()
    if args.replay:
        for (name, _), errors in zip(robot.recordings, robot.errors_of):
            if errors:
                err = np.mean(errors, axis=0)
                log(f"{name}: mean |policy action - recorded action| per joint: "
                    + ", ".join(f"{n.split('.')[0]} {e:.1f}" for n, e in zip(robot.action_names, err)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
