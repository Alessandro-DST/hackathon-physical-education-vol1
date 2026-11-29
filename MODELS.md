# Models

All models are ACT policies. On the laptop they live in `laptop/outputs/pulled/<folder>` and on the cloud in `outputs/train/<run>`.
Get one with `just pull-model <run> [step]`. **Local** = on this laptop (✓) or not yet (⏳ downloading / ✗ only on the cloud).

- A folder ending in `_010000`, `_020000`, … holds that checkpoint. Any other folder holds the run's last checkpoint.
- **Eval loss** is the loss on the 10% of episodes held out from training (lower is better).
  - Only compare it between models with the **same chunk size and the same data**. A smaller chunk always scores lower because it predicts fewer steps. The pools hold out other episodes.
  - Models trained before the night had no held-out episodes, so they have no eval loss.
- All overnight models share these settings: batch 8, lr 1e-5, image augmentation, seed 1000, camera `top` + `wrist`.

## Overnight, 28→29 Nov (current)

| Folder | Local | Stage / task | Data (episodes) | Chunk | Steps | Eval loss | Notes |
|---|---|---|---|---|---|---|---|
| `stack_1_all_act` | ✓ | pick1 | stack_1_all (40, ours) | 100 | 40k | .523 | in `STAGES`. Robot: grasps, hovers over the next cube, **doesn't release** |
| `stack_1_all_chunk50_act` | ✓ | pick1 | stack_1_all (40) | 50 | 30k | .337 | chunk-size test |
| `stack_1_all_chunk50_act_010000` | ✓ | pick1 | stack_1_all (40) | 50 | 10k ckpt | .327 | lowest eval of that run |
| `stack_1_pool_act` | ✓ | pick1 | stack_1_pool (106: ours + pulp_friction) | 100 | 30k | .307 | Robot: grasps, hovers over the next cube, **doesn't release** |
| `stack_2_all_act` | ✓ | pick2 | stack_2_all (50, ours) | 100 | 40k | .394 | in `STAGES` |
| `stack_2_all_chunk50_act` | ✓ | pick2 | stack_2_all (50) | 50 | 30k | .311 | chunk-size test |
| `stack_2_all_chunk25_act` | ✓ | pick2 | stack_2_all (50) | 25 | 30k | .230 | chunk-size test |
| `stack_2_pool_act` | ✓ | pick2 | stack_2_pool (99: ours + pulp_friction) | 100 | 30k | .310 | |
| `push_all_act` | ✓ | push | push_all (40, ours) | 100 | 30k | .294 | in `STAGES` |
| `pick_box_all_act` | ✓ | task 3: box | pick_box_all (40: pick_box 30 + pick_box_00 10) | 100 | 30k | .581 | Robot: **fails, always drifts to the left** |
| `pick_santa_all_act` | ✓ | task 3: Santa | pick_santa_all (50: pick_santa_b 30 + pick_santa_00 20) | 100 | 30k | .518 | Robot: **fails, always drifts to the left** |
| `pick_lighthouse_all_act` | ✓ | task 3: lighthouse | pick_lighthouse_all (50: _b 30 + _00 10 + _01 10) | 100 | 30k | .412 | |
| `pick_lighthouse_all_act_020000` | ✓ | task 3: lighthouse | pick_lighthouse_all (50) | 100 | 20k ckpt | .395 | lowest eval of that run |
| `pick_box_all_act_010000` | ✗ | task 3: box | pick_box_all (40) | 100 | 10k ckpt | .595 | earlier checkpoint to try against the left drift: `just pull-model pick_box_all_act 010000` |
| `pick_santa_all_act_010000` | ✗ | task 3: Santa | pick_santa_all (50) | 100 | 10k ckpt | .534 | same: `just pull-model pick_santa_all_act 010000` |

Box and Santa drift the same way on every try. That's more likely a mix of two recording sessions with
the camera or the target box in different places (both merges combine two sessions) than overfitting:
their eval loss barely changes from 10k to 30k. The new high-precision dataset (40 episodes, same
positions) tests this.

Task texts:
- pick1: "pick the first cube and stack it"
- pick2: "pick the second cube and stack it"
- push: "push the tower forward"
- box: "pick the little box and place it in the big box"
- Santa: "pick santa claus and place it in the box"
- lighthouse: "pick the lighthouse and place it in the box"

## Before the night, 28 Nov (older, kept for comparison)

| Folder | Local | Task | Data | Chunk | Steps | Notes |
|---|---|---|---|---|---|---|
| `pick_box_act` | ✓ | box | pick_box (30) | 100 | 60k | First box model, used for the DAgger test. No eval split. |
| `pick_box_act_010000` / `_030000` / `_040000` / `_050000` | ✗ | box | pick_box (30) | 100 | 10k–50k ckpts | Checkpoints of the run above. |
| `stack_all_act` | ✗ | stacking, one model for all stages | stack_all (first merge, old protocol) | 100 | 30k | No augmentation, no eval split. |
| `stack_all_act_b16` | ✗ | same | stack_all | 100 | 30k | Same as above with batch 16. |
| `claudeo_act_final` | ✗ | first test | claudeo_recordings | 100 | 20k | First pipeline test. |

## Robot results (fill in)

| Folder | n_action_steps | Tries | Successes | Notes |
|---|---|---|---|---|
| `stack_1_all_act` | ? | | 0 stacked | Picks the cube and carries it over the next one, then hovers without opening the gripper. |
| `stack_1_pool_act` | ? | | 0 stacked | Same failure: picks, hovers over the next cube, never releases. |
| `pick_box_all_act` | ? | | 0 | Over-corrects to the left. |
| `pick_santa_all_act` | ? | | 0 | Over-corrects to the left. |
| | | | | |
