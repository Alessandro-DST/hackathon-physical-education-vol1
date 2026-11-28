"""Compare a policy's actions with a recording, and check how well the follower tracks its commands.

    uv run python observer.py outputs/pulled/stack_1_all_act data/stack_1 --episodes 0,1,2
    uv run python observer.py outputs/pulled/stack_1_all_act data/stack_1 --n-action-steps 25 --plot

Model error:    |policy action - recorded teleop action| for each frame, with the policy fed the recorded
                observations (open loop; like a rollout, it executes n_action_steps of each chunk).
Tracking error: |recorded action at t - follower state at t+lag|: how closely the follower follows its commands.
Joint units as in the dataset (degrees for the arm, 0-100 for the gripper).
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

RENAME = {"front": "top", "top": "front"}  # the camera may have the other name in the model


def load_policy(run: Path, device: str, n_action_steps: int):
    """As orchestrate.py's StagePolicy (tested on the robot): config first, then weights and processors."""
    model = run / "checkpoints/last/pretrained_model"
    if not model.exists():
        model = run  # the pretrained_model folder itself
    cfg = PreTrainedConfig.from_pretrained(model)
    cfg.pretrained_path, cfg.device = model, device
    if n_action_steps:
        cfg.n_action_steps = min(n_action_steps, cfg.chunk_size)
    policy = get_policy_class(cfg.type).from_pretrained(model, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=model,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="pulled run folder (with checkpoints/last/pretrained_model) or a pretrained_model dir")
    ap.add_argument("dataset", type=Path, help="dataset folder, e.g. data/stack_1")
    ap.add_argument("--episodes", default="", help="e.g. 0,3,5 (default: all)")
    ap.add_argument("--n-action-steps", type=int, default=0, help="override the model's (time horizon)")
    ap.add_argument("--lag", type=int, default=3, help="frames between a command and the state it should reach")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--plot", action="store_true", help="save one PNG per episode in outputs/observer/")
    a = ap.parse_args()

    policy, pre, post = load_policy(a.run, a.device, a.n_action_steps)
    print(f"model: chunk {policy.config.chunk_size}, n_action_steps {policy.config.n_action_steps}")

    ds = LeRobotDataset(repo_id=f"local/{a.dataset.name}", root=a.dataset)
    names = ds.meta.features["action"]["names"]
    want = {k for k in policy.config.input_features if k.startswith("observation.images.")}
    eps = [int(e) for e in a.episodes.split(",")] if a.episodes else range(ds.meta.total_episodes)

    model_err, track_err = [], []
    for ep in eps:
        start = ds.meta.episodes[ep]["dataset_from_index"]
        end = ds.meta.episodes[ep]["dataset_to_index"]
        policy.reset()
        for p in (pre, post):
            if hasattr(p, "reset"):
                p.reset()
        pred, rec, state = [], [], []
        for i in range(start, end):
            f = ds[i]
            batch = {}
            for k, v in f.items():
                if k.startswith("observation.images."):
                    cam = k.rsplit(".", 1)[-1]
                    if k not in want and f"observation.images.{RENAME.get(cam, cam)}" in want:
                        k = f"observation.images.{RENAME[cam]}"
                if k.startswith("observation."):
                    batch[k] = v.unsqueeze(0)
            batch["task"] = [f["task"]]
            with torch.inference_mode():
                act = post(policy.select_action(pre(batch)))
            pred.append(act.squeeze(0).float().cpu().numpy())
            rec.append(f["action"].numpy())
            state.append(f["observation.state"].numpy())
        pred, rec, state = map(np.array, (pred, rec, state))
        m = np.abs(pred - rec)
        t = np.abs(rec[:-a.lag] - state[a.lag:]) if len(rec) > a.lag else np.zeros((0, len(names)))
        model_err.append(m)
        track_err.append(t)
        print(f"episode {ep:3d} ({end - start} frames): model {m.mean():6.2f}  tracking {t.mean():6.2f}"
              f"   worst model joint: {names[m.mean(0).argmax()]} ({m.mean(0).max():.1f})")
        if a.plot:
            plot(ep, names, pred, rec, state, Path("outputs/observer"), a)

    m, t = np.concatenate(model_err), np.concatenate(track_err)
    print(f"\n{'joint':16s} {'model MAE':>10s} {'model p95':>10s} {'tracking MAE':>13s}")
    for j, n in enumerate(names):
        print(f"{n:16s} {m[:, j].mean():10.2f} {np.percentile(m[:, j], 95):10.2f} {t[:, j].mean():13.2f}")
    print(f"{'all':16s} {m.mean():10.2f} {np.percentile(m, 95):10.2f} {t.mean():13.2f}")


def plot(ep, names, pred, rec, state, out, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 2 * len(names)), sharex=True)
    for j, (ax, n) in enumerate(zip(axes, names)):
        ax.plot(rec[:, j], label="teleop action", lw=1.5)
        ax.plot(pred[:, j], label="model action", lw=1)
        ax.plot(state[:, j], label="follower state", lw=1, ls="--")
        ax.set_ylabel(n, fontsize=8)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("frame (30 fps)")
    name = f"{a.run.name}_{a.dataset.name}_ep{ep}.png"
    fig.tight_layout()
    fig.savefig(out / name, dpi=80)
    plt.close(fig)
    print(f"  plot: {out / name}")


if __name__ == "__main__":
    main()
