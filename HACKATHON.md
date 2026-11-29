# Lost in Actuation · Mosaico hackathon "Physical Education vol. 1" (28–29 Nov 2026)

Two days teaching an SO-101 arm to stack cubes, push the tower, and put three Christmas objects into a box. We used imitation learning (ACT), one policy per step chained by an orchestrator, two rounds of DAgger corrections and a voice-controlled demo.

**Setup:** SO-101 leader + follower · LeRobot 0.7 (ACT) · cloud GPU (RTX PRO 4500) · Mosaico data platform · ElevenLabs for voice and music.

| | |
|---|---|
| **6** | stage policies (3 stacking, 3 pick-and-place) |
| **185** | DAgger corrections recorded in 2 rounds |
| **27** | training runs (overnight sweep + fine-tunes) |
| **30×** | smaller uploads by encoding recordings to video |
| **0.7°** | follower tracking error: the errors come from the policy, not the arm |

For the commands see [laptop/JUST_COMMANDS.md](laptop/JUST_COMMANDS.md); for every trained model see [MODELS.md](MODELS.md).

## The tasks

| pick1 | pick2 | push |
|---|---|---|
| ![pick1](docs/hackathon/pick1_still.jpg) | ![pick2](docs/hackathon/pick2_still.jpg) | ![push](docs/hackathon/push_still.jpg) |
| **box** | **santa** | **lighthouse** |
| ![box](docs/hackathon/box_still.jpg) | ![santa](docs/hackathon/santa_still.jpg) | ![lighthouse](docs/hackathon/lighthouse_still.jpg) |

- **Stacking:** pick the first cube and stack it, pick the second cube and stack it, then push the 3-cube tower forward.
- **Task 3:** put a little box, Santa Claus and a lighthouse into a big red box.

Each step was recorded as its own episode, starting and ending at the same HOME pose, so each step became its own policy and the policies can be chained. Every policy sees two cameras: a front view and a wrist camera.

## Approach

```
record with leader arm → rsync / video upload → merge per stage (+ Mosaico) → train ACT on cloud GPU → chain with orchestrator → DAgger corrections ↺
```

- **Stage policies plus an orchestrator.** Other teams recorded one long episode per task; we trained one ACT policy per step. `orchestrate.py` connects the arm once, keeps all policies in GPU memory, and runs each stage until the arm is back at HOME and still (push: still anywhere), then moves back to HOME. Separate rollouts would cut the motor torque at each reconnect and the arm would sag. `orchestrate_task3.py` reuses it for box → santa → lighthouse.
- **Data pipeline.** `just sync` rsyncs recordings to the cloud while recording. Encoding PNG frames to AV1 before uploading cut a 1.1 GB dataset to 38 MB. `merge_and_push.py` merges every recording of a stage into one dataset, aligns camera names and task text, and drops DAgger's extra column.
- **Mosaico.** We queried other teams' sequences, pushed our merged datasets, and pooled our stacking data with team pulp_friction's.

## Night 1: training, and what the curves said

![Held-out loss over training steps](docs/hackathon/chart_eval_loss.png)

We planned two parallel training lanes (40k steps on our data, 60k on the pooled data). The first runs held out 10% of episodes: the held-out loss stopped improving after 10–20k steps while the training loss kept halving, so more steps were only memorising noisy demonstrations. Just after midnight we cut every run to 30k and used the saved hours for a chunk-size sweep (ACT predicting 100, 50 or 25 future actions). By morning 11 runs were done.

## Day 2: the robot meets the models

- **pick1 never let go:** both the own-data and the pooled model carried the cube over the next one and hovered there.
- **Box and Santa drifted left** on every try; lighthouse did worst.

Fed the recorded frames, the pick1 model *did* open the gripper at the right moment. On the real arm it never saw the exact picture that triggers the release: the classic distribution-shift failure of imitation learning, and the reason for DAgger.

### Is it the arm or the policy?

![observer.py output](docs/hackathon/observer_plot.jpg)

`observer.py` replays recordings through a model, compares its actions with the operator's, and measures how well the follower tracks its commands. The follower tracks within 0.7°, so a control layer (MPC, filters) would have nothing to fix. The model error halved when re-planning more often, which matched the arm behaving better at 25–50 steps than the default 100.

![Model error vs re-planning horizon](docs/hackathon/chart_horizon.png)

## DAgger: correcting the policies by hand

[![A pick1 correction](docs/hackathon/dagger_pick1_still.jpg)](docs/hackathon/dagger_pick1.mp4)

LeRobot 0.7's `lerobot-rollout` DAgger mode: the policy drives; when it goes wrong the operator presses Space, the leader arm moves to the follower's pose, and Tab records a correction made with the leader arm. Only the corrections are saved, each starting where the policy failed. We wrapped it as `just dagger`, merged the corrections with the recordings and fine-tuned from the corrected model instead of training from scratch. Clips: [pick1 correction](docs/hackathon/dagger_pick1.mp4), [Santa correction](docs/hackathon/dagger_santa.mp4).

![Episodes per stage before and after DAgger](docs/hackathon/chart_data_growth.png)

- **Round 1:** 15 corrections per stage (25 for lighthouse), 10k-step fine-tunes. Push worked well on the robot from the 5k checkpoint; stacking still showed a bias.
- **Round 2:** 15 more corrections (10 for push), 2–2.5k-step fine-tunes. Held-out loss dropped again: pick1 .318 → .264, pick2 .404 → .309, box .418 → .335, Santa .421 → .336, lighthouse .427 → .373.

## Making it a demo

![Rerun view during the Santa stage](docs/hackathon/rerun.jpg)

- **Voice control (ElevenLabs):** speech-to-text picks the command, the robot answers out loud, "stop" sends it HOME, and it gets angry (eleven_v3 audio tags) when a stage runs out of time. See [laptop/ELEVENLABS.md](laptop/ELEVENLABS.md).
- **Christmas music** composed with ElevenLabs Music plays during the pick stages. Naming a song in the prompt is refused, so the prompt describes the style.
- **Demo page:** `just demo` serves task buttons, STOP, Missed!, Talk, the robot's mood and live camera frames.
- **Rerun view:** `--display` streams both cameras, joints and actions live.

## Main events

Laptop time (the cloud machine ran on UTC, an hour behind); times approximate.

**Saturday 28 November**
- *Morning:* environment set up, continuous rsync to the cloud, team repo; arm permissions and camera bandwidth fixed (stable by-id paths, MJPG on the USB hub).
- *12:30:* first end-to-end test: record, upload, train, roll out.
- *Afternoon:* a single "stack everything" policy and the first box model.
- *Evening:* voice control; stage-policy plan and orchestrator; Mosaico queries and pushes; video uploads; merged datasets per stage; pool with pulp_friction.
- *22:30:* overnight training starts in two lanes while task-3 recording continues.

**Sunday 29 November**
- *00:30:* held-out curves flatten: runs cut to 30k, chunk-size sweep added; observer and DAgger wrapper written.
- *08:25:* all 11 overnight runs done, models pulled, model table started.
- *09:00:* robot tests: pick1 never releases, box and Santa drift left.
- *09:25:* follower board stops answering (power and USB hub); fixed.
- *10:45:* DAgger round 1 for pick1, pick2, push; task-3 orchestrator built in parallel.
- *12:00:* push works well from the 5k checkpoint; stacking still biased.
- *12:35:* cloud disk full with 692 GB of cached dataset copies; cleared.
- *13:45:* DAgger round 2 for stacking and push; task-3 round 1 tested.
- *Afternoon:* task-3 round 2 trained; voice and demo page reworked; the round-2 models made the defaults.

## Final models (demo defaults)

| Stage | Model | Episodes | Held-out loss |
|---|---|---|---|
| pick1 | `stack_1_dagger2_act` | 70 | .264 |
| pick2 | `stack_2_dagger2_act` | 80 | .309 |
| push | `push_dagger2_act` | 65 | .210 |
| box | `pick_box_dagger2_act` | 70 | .335 |
| santa | `pick_santa_dagger2_act` | 80 | .336 |
| lighthouse | `pick_lighthouse_dagger2_act` | 90 | .373 |

Each round holds out different episodes, so losses compare only within a run.

## What we learned

- **Watch held-out loss.** With ~50 noisy demonstrations, ACT stops improving after 10–20k steps. A 10% eval split saved hours of GPU time.
- **Re-plan more often.** Executing 100 actions blind is too long; re-planning every 25 steps halved the error and behaved better on the arm.
- **DAgger targets the failure.** 15 short corrections at the moment of failure fixed push in one round.
- **Measure before adding control.** The arm tracks within 0.7°; the errors are the policy's.
- **Mixed sessions cause bias.** Box and Santa merged recordings from two slightly different setups; a steady drift points there rather than at overfitting.
- **Infrastructure bites.** A USB hub cost us the follower and a camera, a 692 GB cache filled the cloud disk, and port reuse broke the dashboard. Each fix is now in the scripts.
