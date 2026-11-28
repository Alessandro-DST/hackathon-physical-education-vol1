# Overnight training (28–29 Nov) and how to test it

All policies are ACT and were trained on the cloud machine with `cloud/train_overnight.py`, two runs at a time.
This page covers what was trained and why, where the models are, and how to compare them on the robot.

## What we changed and why

We first planned 40k steps for our own datasets and 60k for the pools shared with pulp_friction.
The first two runs (stack_1_all and stack_2_all, 40k each) showed that this was more than needed.
10% of the episodes were held out, and their loss ("eval loss") was measured every 5k steps:

| step | 5k | 10k | 20k | 30k | 40k |
|---|---|---|---|---|---|
| stack_1_all eval loss | .575 | .558 | .543 | .537 | .523 |
| stack_2_all eval loss | .448 | .412 | .398 | .405 | .394 |
| train loss (both) | .49 | .28 | .19 | .15 | .13 |

- **Eval loss stops improving after 10–20k steps, but train loss keeps halving.** The model is memorising our demonstrations, noise included, rather than getting better at the task.
- **All other runs were cut to 30k steps.** This includes the pools, which have about 2.5× more data.
- **The time saved went to a chunk-size comparison.** Chunk size is how many future actions ACT predicts at once (default 100 = 3.3 s at 30 fps).
  - **Smaller chunks** re-plan more often, so the policy reacts faster to what it sees.
  - **Larger chunks** smooth out more of the shakiness in our demonstrations.
  - We don't know which suits our data better, so we trained several sizes on the same data.

Every run: ACT, batch 8, learning rate 1e-5, image augmentation, 10% of episodes held out, checkpoint every 10k steps, seed 1000.

## What was trained

Times are estimates from the restart at 23:30.

| Run (folder in `outputs/train/`) | Data | Chunk | Steps | Done ~ |
|---|---|---|---|---|
| `stack_1_all_act` | our stack_1, 40 ep | 100 | 40k | 23:17 ✓ |
| `stack_2_all_act` | our stack_2, 50 ep | 100 | 40k | 23:18 ✓ |
| `push_all_act` | our push, 40 ep | 100 | 30k | 00:50 |
| `stack_1_pool_act` | ours + pulp_friction, 106 ep | 100 | 30k | 00:50 |
| `stack_2_pool_act` | ours + pulp_friction, 99 ep | 100 | 30k | 02:05 |
| `stack_2_all_chunk50_act` | our stack_2 | **50** | 30k | 02:05 |
| `stack_2_all_chunk25_act` | our stack_2 | **25** | 30k | 03:20 |
| `pick_santa_all_act` | all `pick_santa*` recordings | 100 | 30k | 03:20 |
| `pick_box_all_act` | all `pick_box*` recordings | 100 | 30k | 04:35 |
| `pick_lighthouse_all_act` | all `pick_lighthouse*` recordings | 100 | 30k | 04:35 |
| `stack_1_all_chunk50_act` | our stack_1 | **50** | 30k | 05:55 |

- **Task-3 datasets** (santa, box, lighthouse) were merged just before their run started. Only recordings fully on the cloud by then are included (Santa ~02:05, box and lighthouse ~03:20).
  - `outputs/train/logs/merge_<dataset>.log` lists what was used.
  - `pick_box_all` is skipped if it has no episodes beyond yesterday's `pick_box`, which already has a model (`pick_box_act`).
- **Comparisons this gives us:**
  - stack_2 at chunk 100 / 50 / 25.
  - stack_1 at chunk 100 / 50.
  - Our data alone vs pooled with pulp_friction, for stack_1 and stack_2.

## Morning checklist

**First, on every laptop:** rename the front camera `front`→`top` in `laptop/.env`.
- All tonight's models were trained with the name `top`. `just rollout` and `just run-all` stop with a camera mismatch if `.env` still says `front`.
- After the rename, you can't `--resume` the old `front` datasets anymore, so record into new names.
- Run `uv sync` after pulling: it adds matplotlib for `just observe`.

```bash
sed -i '/^CAMERAS=/ s/ front: / top: /' laptop/.env
```

On the cloud (`cd ~/hackathon-physical-education-vol1/cloud`):

```bash
.venv/bin/python train_overnight.py --status        # every run: checkpoints and current step
grep eval_loss outputs/train/logs/<run>.log         # eval loss every 5k steps, for picking a checkpoint
tail outputs/train/logs/overnight.log               # finished / failed runs, with times
```

- If a run failed (`✗` in `overnight.log`), its own log in `outputs/train/logs/` has the error.
- **Picking a checkpoint:** use the one with the lowest eval loss among the saved ones (10k, 20k, 30k, …), which isn't always `last`. Only compare eval losses between runs with the same chunk size; a smaller chunk always scores lower because it predicts fewer steps.

On the laptop (`cd laptop`), copy a model over, either the last one or a specific checkpoint:

```bash
just pull-model stack_2_all_chunk50_act               # → outputs/pulled/stack_2_all_chunk50_act
just pull-model stack_1_pool_act 020000               # → outputs/pulled/stack_1_pool_act_020000
```

## Comparing on the robot

Use the same starting setup and the same number of tries (e.g. 5) for every model, and write down successes.

```bash
just rollout outputs/pulled/stack_2_all_act "pick the second cube and stack it" --policy.n_action_steps=50
just rollout outputs/pulled/stack_2_all_chunk50_act "pick the second cube and stack it" --policy.n_action_steps=25
just rollout outputs/pulled/stack_2_all_chunk25_act "pick the second cube and stack it"
```

`n_action_steps` is how many predicted actions run before the model looks again. **It can't be larger than the model's chunk size.**

| Chunk | Try n_action_steps |
|---|---|
| 100 | 50 (100 was too sluggish yesterday) |
| 50 | 50, then 25 |
| 25 | 25 |

Suggested order:
1. **stack_2: chunk 100 vs 50 vs 25.** This tells us the chunk size to use everywhere.
2. **Own vs pool:** `stack_1_all_act` vs `stack_1_pool_act`, and `stack_2_all_act` vs `stack_2_pool_act`. This tells us whether pulp_friction's data helps or adds noise.
3. **push_all.**
4. **Task 3:** santa, box, lighthouse.

## Before the robot: compare models offline (`just observe`)

`laptop/observer.py` feeds a recorded episode to a model and measures how far the model's actions are from what you did with the leader arm. It also measures how closely the follower followed its commands. No robot is needed.

```bash
just observe outputs/pulled/stack_2_all_chunk50_act pick_box_dagger_00 --n-action-steps 25 [--episodes 0,1] [--plot]
```

- **Use episodes the model didn't train on**, such as a fresh recording or a DAgger dataset. On its own training episodes every model looks good.
- **Compare models on the same episodes, at the `--n-action-steps` you'll use on the robot.** A lower model error is a hint, not proof.
- **`--plot`** saves one figure per episode in `outputs/observer/`. It shows where in the task the model drifts from your teleop (e.g. always at the grasp), which is where to add demonstrations or DAgger corrections.

First result: `pick_box_act` on the 4 `pick_box_dagger_00` corrections (in degrees):

| n_action_steps | 100 | 25 | 5 |
|---|---|---|---|
| model error (mean) | 11.2 | 5.0 | 3.7 |

- **Re-planning more often roughly halves the error.** This matches the robot behaving better at 50 than at 100. It's also why the chunk 50/25 models are worth testing.
- **Tracking error is 0.7° on average**, lowest at a 3–5 frame lag (~0.1–0.17 s). The follower does what it's told, so a control layer on top (MPC, filters) has nothing to fix. The errors come from the policy, not the arm.

## Then the full sequence

The orchestrator chains pick1 → pick2 → push. The policy folders are set in `STAGES` at the top of `laptop/orchestrate.py`; change them to the winners of the comparison.

```bash
just run-all                       # all three stages
just run-all --n-action-steps 25   # applies to every stage: keep it ≤ the smallest chunk size in use
just run-all --stages pick2,push   # only some stages
```

## Improving a policy with corrections (DAgger)

When a policy almost works, record your corrections instead of new full demonstrations:

```bash
just dagger outputs/pulled/pick_box_act pick_box_dagger_00 "pick the little box and place it in the big box"
```

| Key | What it does |
|---|---|
| `SPACE` | Pause the policy. The leader arm moves to the follower's pose; hands off until it stops. |
| `TAB` | Start a correction: drive the robot with the leader. |
| `TAB` again | Stop the correction and save it as one episode. |
| `SPACE` | Give control back to the policy. |
| `ESC` | Quit. |

- Start a correction just before the policy goes wrong, and finish the task yourself.
- Name these datasets `<task>_dagger_NN`, so that the cloud merge adds them to that task's dataset.
- Then upload them and retrain. See section 11 of `laptop/JUST_COMMANDS.md`.
