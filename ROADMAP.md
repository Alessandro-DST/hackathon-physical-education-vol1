# Roadmap: box stacking and push

Team `lost-in-actuation`. Plan to go from our recordings to a policy that stacks two cubes and pushes
the stack. Everyday command reference: [laptop/JUST_COMMANDS.md](laptop/JUST_COMMANDS.md).

**Short version:** build a baseline on our own data first, and add another team's data only if a test
on the robot shows it helps. Splitting the task into separate episodes per stage is fine. What makes
mixed data noisy is mismatched camera views, a different task, or poor demonstrations.

## Where we are (28 Nov, morning)

| | Our data | Fun-Cats-East `stack_test` | revived `t1_box_*` | claudeo `pick_reindeer` |
|---|---|---|---|---|
| Episodes | pick 10, pick2 10, push 10 | 5 (14–40 s) | ok 9, **fail 4** | 32 |
| Cameras | front + wrist | **front + wrist** | top + wrist | top + wrist |
| Task (from the names) | stack 2 cubes, push the stack | stacking, "test" | box task | reindeer into box |
| Robot / fps | SO-101 / 30 | SO-101 / 30 | SO-101 / 30 | SO-101 / 30 |

- Our datasets: `pick` = first cube, `pick2` = second cube, `push` = push the stack.
- **Only Fun-Cats-East could match our task.** Mosaico doesn't store the task text, so ask that team
  what their task and camera setup are. That's faster than downloading their data to find out.
- **Never use `revived_t1_box_fail`.** Those are failed demonstrations, and training on them teaches the robot to fail.

## Separate episodes vs one continuous recording

This matters less than it seems. ACT (the default policy in this repo) **ignores the task text**. It decides
what to do only from the camera images and the arm position. "One cube already stacked" looks different
from "two cubes on the table", so the images tell it which stage it's in. Our three stages, merged into
one dataset, teach the same behaviour as a continuous recording.

What actually makes data noise:

1. **Camera position and angle.** If another team's front camera sees the table from a different angle,
   their episodes teach a different view-to-movement mapping. The wrist camera is mounted the same way on every
   SO-101, so wrist views transfer best.
2. **Task and object layout.** A different start position, target or object means a different behaviour.
3. **Demonstration quality.** Hesitating, failed grasps and idle time at the end of an episode all get learned.
4. **Arm calibration.** Each team's arm reads joint positions slightly differently, which adds a little
   noise even when everything else matches.

## Phase 1: baseline on our data

On the cloud machine, once `pick2` and `push` have finished syncing from the laptop, merge the three datasets.
`just train` reads from `outputs/`, not `data/`, so write the merged dataset there:

```bash
cd ~/hackathon-physical-education-vol1/cloud
uv run lerobot-edit-dataset --new_repo_id local/stack_all --new_root outputs/stack_all \
    --operation.type merge \
    --operation.repo_ids "['pick', 'pick2', 'push']" \
    --operation.roots "['data/pick', 'data/pick2', 'data/push']"
tmux new -s train
just train stack_all act 30000
```

- The GPU runs about 10 steps/s, so 30,000 steps takes about 50 min. It has room for two runs at once.
- Watch the loss from the laptop with `just dashboard`. Falling loss only shows that it's learning, not
  that it works. Only a test on the robot tells you that.

## Phase 2: record more while it trains

30 episodes is thin for a three-stage task. The usual rule of thumb for ACT is about **50 episodes per stage**.

- **Keep the setup identical** between recording and testing: camera positions, lighting, the arm's
  start pose. Changes here are the most common reason a trained policy fails.
- **Vary the cube positions a little** (a few cm) so the policy generalizes.
- **Move smoothly and decisively.** If a demonstration goes wrong, press ← and record it again.
- **Press → as soon as a stage is done.** Three episodes ran the full 60 s (pick ep0 and ep1, pick2 ep9)
  and probably end with idle time. Check them with `just viz pick 0` and delete them if they look messy.
- **Record each stage from the end state of the previous one**, as we've been doing.

## Phase 3: test on the robot

On the laptop:

```bash
just pull-model stack_all_act      # only the policy (~200 MB, about 3 min)
just rollout outputs/pulled/stack_all_act "stack the cubes and push"
```

Run about 10 attempts and note which stage fails each time. That tells you what to fix next.

## Phase 4: improve the weakest stage

- **If one stage keeps failing:** record more demonstrations of that stage, including recoveries (start
  from a slightly wrong position and correct it). Then merge and retrain.
- **If the robot mixes up stages,** for example trying to pick when it should push: train one policy per
  stage and run them one after another. Each needs its own folder under `outputs/`:
  ```bash
  ln -s ../data/push outputs/push
  just train push act 20000
  ```

## Phase 5 (optional): test another team's data

Do this only if Fun-Cats-East confirm their task and camera setup match ours.

```bash
just extract fce_stack --locator "Fun-Cats-East_stack_test_*"   # on the cloud machine, writes outputs/fce_stack
```

Merge it with our dataset and train a second model. Compare the two over 10 robot attempts each, and keep
their data only if it clearly wins. Five episodes is small, so expect little gain either way.

## Throughout: share on Mosaico

Push our recordings so other teams can use them:

```bash
just push pick
just push pick2
just push push
```

Do this after cleaning up bad episodes, because a pushed sequence stays in Mosaico.

## Skip for now

- **Language-conditioned policies** (SmolVLA, pi0). They need much more training, and they're slow on a
  laptop at rollout. Stay with ACT until the baseline works.
- **Tuning the training settings.** Better data improves results far more than changing the defaults.
