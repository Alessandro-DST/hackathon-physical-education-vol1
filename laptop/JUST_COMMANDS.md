# Laptop `just` commands

How to record demonstrations, sync them to the cloud machine and run trained policies, using the
recipes in [`justfile`](justfile). Run every command from this `laptop/` folder. `just` on its own lists them all.

| Command | What it does |
|---|---|
| `just setup` | Create `.env` (if missing) and install LeRobot into `.venv` |
| `just find-port` | Find the USB port of each arm |
| `just find-cameras` | List the connected cameras |
| `just calibrate follower\|leader` | Calibrate one arm (once per arm) |
| `just teleop` | Move the follower with the leader, with a live camera view |
| `just record <name> "<task>" [episodes]` | Record episodes into `data/<name>` |
| `just viz <name> [episode]` | Replay a recorded episode |
| `just upload <name>` | One-off copy of `data/<name>` to the cloud machine |
| `just sync [seconds]` | Keep copying all of `data/` to the cloud machine while you record |
| `just upload-video <name> [cloud_name]` | Send a finished dataset as video (~30x smaller), rebuilt as images on the cloud |
| `just sync-skip <name>` / `just sync-resume <name>` | Leave one dataset out of `just sync` / put it back |
| `just sync-status` | Which datasets are completely on the cloud machine (sends nothing) |
| `just pull-model <run> [step]` | Copy only a trained policy (~200 MB) into `outputs/pulled/<run>` (use this) |
| `just pull <path>` | Copy any folder from the cloud machine. A whole training run is ~9 GB, about 2 h on the venue network |
| `just dashboard [port]` | Show the cloud machine's training dashboard at `http://localhost:7860` |
| `just rollout <run> "<task>"` | Let a trained policy drive the follower |
| `just run-all [--retry]` | Run pick1 → pick2 → push as one motion with the three stage policies (see section 8) |
| `just run-task3` | Task 3: put box → santa → lighthouse in the box as one motion (see section 12) |
| `just voice [--dry-run]` | Give spoken commands to the robot through ElevenLabs, Christmas music during the pick stages (see section 7) |
| `just demo [--dry-run]` | The same robot behind a web page at http://localhost:8000: tasks, STOP, Missed!, Talk, live cameras (see section 7 and `ELEVENLABS.md`) |
| `just see [--quiet]` | Describe the cubes the front camera sees, spoken through ElevenLabs (see section 7) |

## 1. One-time setup

```bash
just setup
```

On Linux, add yourself to the `dialout` group so LeRobot can open the arms' serial ports, then **log
out and back in** (a new terminal or a VS Code restart isn't enough):

```bash
sudo usermod -aG dialout $USER
```

If you see `OSError: Permission denied` on `/dev/ttyACM*`, this step is missing or you haven't
logged in again yet. For a quick fix without logging out, run `newgrp dialout` first.

## 2. Prepare the arms and cameras

```bash
just find-port            # unplug and replug each arm when asked, then set FOLLOWER_PORT / LEADER_PORT in .env
just find-cameras         # lists the cameras, then set CAMERAS in .env
just calibrate follower   # once per arm, follow the instructions on screen
just calibrate leader
just teleop               # move the leader, check the follower copies it (Ctrl-C to stop)
```

The arm ports (`/dev/ttyACM0`, `/dev/ttyACM1`) depend on the order the arms are plugged in. Run
`just find-port` again if an arm doesn't respond or the wrong one moves.

### Camera settings in `.env`

- **Use stable paths, not numbers.** `/dev/videoN` numbers change when cameras are replugged.
  Use the `/dev/v4l/by-id/...` paths instead (`ls /dev/v4l/by-id/`). Always pick the name ending in
  **`-video-index0`**: that's the picture stream. `index1` is metadata only, and the number is *not*
  the `/dev/videoN` number.
- **Use `fourcc: MJPG`.** Without it, two cameras on the same USB hub overload it, and the second
  camera fails with `read failed (status=False)` / `exceeded maximum consecutive read failures`.

Working example:

```bash
CAMERAS='{ front: {type: opencv, index_or_path: /dev/v4l/by-id/usb-Logi_C270_HD_WebCam_Logi_C270_HD_WebCam_Logi_C270_HD_WebCam-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: /dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG} }'
```

If frames still drop, plug one camera straight into a laptop USB port instead of the hub. The
by-id paths follow the camera, so `.env` needs no change.

## 3. Record

```bash
just record pick "Pick up the red cube" 10
```

- `pick` is the dataset name. It's saved in `data/pick` and appears on Mosaico as
  `<TEAM>_pick_episode_000000`, `…_000001`, and so on.
- The task sentence is saved with every episode. Use the same sentence for the same task.
- `10` is the number of episodes (default 10).
- Each episode gives you **60 s** to do the task, then **60 s** to reset the scene. You can change both:
  `just record pick "…" 10 --dataset.episode_time_s=30 --dataset.reset_time_s=15`
- Images are stored inside the parquet files (`--dataset.video=false`), as Mosaico requires.
  Don't record with MP4 videos: `just upload` and the cloud's `just push` refuse those datasets.

### Keys while recording

| Key | Effect |
|---|---|
| **→ Right arrow** | End the current episode now, or skip the rest of the reset time |
| **← Left arrow** | Throw away the current episode and record it again |
| **Esc** | Stop the session. Episodes already finished are kept |

On Wayland, or over SSH, LeRobot reads the keys from the terminal it runs in. Click on that terminal first.

### Add episodes to an existing dataset

```bash
just record pick "Pick up the red cube" 5 --resume=true
```

Without `--resume=true`, recording into an existing `data/pick` won't append to it.

### Check a recording

```bash
just viz pick 0           # replay episode 0
```

## 4. Delete recordings

**Don't delete files in `data/<name>/data/` by hand.** `meta/` indexes them (which file and rows hold each
episode, totals, statistics), so a missing file breaks training, merging and `just push`.

```bash
# delete episodes 3 and 7 (the rest are renumbered from 0)
just delete-episodes pick "3,7"

# delete a whole dataset
rm -r data/pick
```

`just delete-episodes`:
- **Uses LeRobot's own tool:** it runs `lerobot-edit-dataset … delete_episodes` into a temporary folder.
- **Checks before swapping:** it confirms the episode count, then swaps the result in.
- **Keeps the original** in `outputs/backups/<name>_<date>`. That's outside `data/`, so it's neither synced nor
  merged. Delete it once you're sure.
- **Don't run it while recording into that dataset.**

Calling `lerobot-edit-dataset` yourself without `--new_root` writes the result to LeRobot's cache
(`~/.cache/huggingface/lerobot/`) and leaves `data/` unchanged.

`just sync` never deletes anything on the cloud machine, so clean up the cloud copy by hand (the command
also prints this when the dataset is already on the cloud):

```bash
# after deleting episodes: make the cloud copy match exactly
rsync -a --delete data/pick/ hackathon:hackathon-physical-education-vol1/cloud/data/pick/
# after deleting a whole dataset
ssh hackathon 'rm -r hackathon-physical-education-vol1/cloud/data/pick'
```

Episodes already merged into `*_all` or pushed to Mosaico stay there. Merge again to drop them from the merged
dataset. Removing them from Mosaico isn't possible with the CLI. Clean a dataset **before** you push it.

## 5. Send recordings to the cloud machine

Continuous, recommended: run it in a second terminal while you record.

```bash
just sync          # every 30 s
just sync 10       # every 10 s (the interval is in seconds)
```

- Copies the whole `data/` folder, so new datasets are picked up automatically.
- The wait starts after each sync finishes, so syncs never overlap.
- A failed sync (network drop) doesn't stop it. It tries again at the next interval.
- **Ctrl-C** does one last sync, then exits. Stop it only after `just record` has finished.
- **Leave a dataset out:** `just sync-skip pick_box` (e.g. a test or a dataset you'll delete). The sync re-reads
  the list on every pass, so it takes effect from the next pass without restarting. `just sync-resume pick_box`
  puts it back. Files already uploaded stay on the cloud: delete them there by hand if needed. The list is
  per laptop (`laptop/.sync-exclude`, not in git).
- A progress line shows the bytes sent, the speed and the time left. Expect it to be slow: datasets are
  several GB, and the venue uplink measured about 1.2 MB/s, so 3 GB takes about 45 min. Start syncing early.
- **Don't press Ctrl-Z** (that suspends it instead of stopping it). Only one `just sync` can run at a
  time. If it says another one is running, find it with `jobs` and stop it with `kill -9 %1`.
- It skips `images/` (LeRobot's temporary frames, packed into the parquet files when an episode ends).
  Half-sent files wait in a hidden `.rsync-partial/` folder, so the cloud never sees a truncated file.
- macOS: the built-in rsync is too old for the progress display. Run `brew install rsync`.

One-off:

```bash
just upload pick   # copies data/pick, after checking its images are stored in parquet
```

Then, on the cloud machine (`ssh hackathon`, `cd hackathon-physical-education-vol1/cloud`), run
`just push pick` to share it on Mosaico and `just train pick act 20000` to train.

## 6. Run a trained policy

```bash
just dashboard                              # optional: watch training at http://localhost:7860
just pull-model pick_act                    # only the policy (~200 MB, ~3 min) -> outputs/pulled/pick_act
just rollout outputs/pulled/pick_act "Pick up the red cube"   # Ctrl-C to stop
```

## 7. Voice commands (ElevenLabs)

Full guide, including the demo page and setting it up on another PC: [ELEVENLABS.md](ELEVENLABS.md).
Demo page: `just demo` (or `just demo --dry-run`), then open http://localhost:8000.

```bash
just voice --mics       # list microphones, then set VOICE_MIC in .env (e.g. your headset)
just voice --dry-run    # try it without moving the robot (add --dry-miss to hear the angry voice)
just voice              # for real (one command at a time; `just teleop` must work first)
just voice --listen 2   # record 2 s after Enter instead of 4: a spoken "stop" is understood sooner
just voice --check      # keep the camera check of run-all (off by default: all cubes look alike to it)
just voice --extra "--stage santa=outputs/pulled/pick_santa_dagger_act_005000"   # more orchestrator options
just voice --extra "--replay pick_santa_00:4"   # real orchestrator on a recording, the arm is not used
```

Press **Enter** and speak for 4 s, or type a command and press Enter. The robot answers out loud
(ElevenLabs text-to-speech) and runs the policy that matches the command:

| Say (English or Italian) | Does |
|---|---|
| "pick up the first cube" / "prendi il primo cubo" | `just run-all --stages pick1 --no-check` |
| "now the second cube" / "il secondo cubo" | `just run-all --stages pick2 --no-check` |
| "push the tower" / "spingi la torre" | `just run-all --stages push --no-check` |
| "stack the cubes and push the tower" / "do everything" / "impila tutto" | `just run-all --no-check`: all three stages as one motion |
| "the little box" / "la scatola" | `just run-task3 --stages box` |
| "santa" / "babbo natale" / "christmas" | `just run-task3 --stages santa` |
| "the lighthouse" / "il faro" | `just run-task3 --stages lighthouse` |
| "all objects" / "every object" / "tutti gli oggetti" | `just run-task3`: box, santa, lighthouse as one motion |
| "stop" / "fermati" / "basta" | stops the robot (it goes back to HOME) and the music |
| "oops" / "missed" / "sbagliato" | the angry voice, by hand (a backup for demos) |
| "what do you see?" / "cosa vedi?" | describes the cubes the front camera sees (not while the robot moves) |
| "what are you doing?" / "descrivi il compito" | says the task, or the current stage |
| "quit" / "esci" | stops everything and exits |

While it works, the robot announces each stage as it starts and says "Done" or "Stopped" at the end. Which
policy each stage uses is set in `STAGES` in [`orchestrate.py`](orchestrate.py) and
[`orchestrate_task3.py`](orchestrate_task3.py) (or per run with `--extra "--stage NAME=PATH"`; a `--stage` for
the other orchestrator's stages is left out automatically). The words are in `COMMANDS` in [`voice.py`](voice.py):
the command with the most matching words wins, ties go to the one listed first. Avoid number words.

- **Christmas music during task 3:** every `run-task3` command plays Christmas music from its first stage to the
  end of the run (it keeps going across stages, loops after `SONG_SECONDS` = 30 s, stops at the end or on
  "stop"). The first time, the song is composed with ElevenLabs Music (`music_v1`, takes a while; the robot
  starts anyway and the music joins in when ready). If it prints `music generation failed` (e.g. the plan
  has no Music access) the robot carries on without music. Prompt and volume: `SONGS`, `SONG_SECONDS`,
  `SONG_VOLUME` in `voice.py` (a new prompt composes a new song; don't name songs or artists: ElevenLabs Music refuses those prompts).
  Stacking commands have no music; to add some, add a line to `SONGS` keyed by `"orchestrate"`.
- **Angry voice:** when a stage ends on its time limit (the policy got stuck) the robot says one of
  `MISS_LINES`; when a run fails (non-zero exit you didn't ask for, or "giving up" with `--extra --retry`) one
  of `GIVE_UP_LINES`. With `--check` also when the camera check fails. Lines with tags like `[angry]`,
  `[frustrated]`, `[annoyed]`, `[sighs]`, `[groans]` are spoken by `eleven_v3`, the others by
  `eleven_multilingual_v2`.
- **Setup:** put `ELEVENLABS_API_KEY` in `.env` (Text to Speech, Speech to Text and Music access). Without it,
  replies are only printed and you must type commands. `ELEVENLABS_VOICE_ID` and `VOICE_LANGUAGE`
  (e.g. `en`, `it`, empty = auto) are optional.
- **Policies:** a command whose stage policies aren't fully pulled yet (`model.safetensors` missing) answers
  "I don't have a trained policy for … yet". Replies are in English.
- **Robot output:** the robot's own output goes to `outputs/voice_rollout.log`.
- **Credits & cache:** each phrase and the song are generated once and cached in `outputs/voice_cache/`.
  Only new phrases, the first composition of a song and each speech-to-text transcription cost credits.
- **Emergency stop: Ctrl-C** (or the arm's power). A spoken "stop" takes about 5 s (4 s recording +
  transcription); typing `stop` + Enter is faster.
- Linux only for now: it uses `arecord` and `aplay` (the song is decoded with PyAV, installed with LeRobot).

### Describing the scene

```bash
just see --quiet          # print what the front camera sees (no credits)
just see                  # and say it out loud
just see photo.png        # describe a saved image instead, and say it (add --quiet to only print)
```

Plain colour detection, no AI model: it finds the orange, green, blue and purple cubes on the white table
and says where they are and which are stacked. Each run saves `outputs/scene.png` with the detected cubes boxed.

- **Reliable:** cubes lying apart, and a complete tower, when the arm isn't in the way.
- **Less reliable:** half-built towers seen at an angle, and anything the arm covers (hidden cubes are
  simply not mentioned).
- **If lighting changes and cubes are missed:** adjust `COLOURS` at the top of [`scene.py`](scene.py)
  and check `outputs/scene.png`.
- It uses only the `front` camera from `CAMERAS` in `.env`, never the laptop's own webcam, and it can't
  look while a policy or a recording is using the camera.

## 8. The whole task as one motion (`just run-all`)

Runs the three stage policies one after another: **pick1 → pick2 → push**. One process connects the arm once
and keeps all three policies loaded, so the arm stays powered between stages. Three `just rollout` runs in a
row would cut the motor torque at every reconnect.

```bash
just pull-model pick1_act; just pull-model pick2_act; just pull-model push_act   # the three stage policies
just run-all                     # start with the arm at HOME
just run-all --stages pick2,push # only some stages
just run-all --retry             # redo a stage when the camera check fails (see below)
just run-all --display           # also show both cameras, joints, actions and stage log live in Rerun
```

**HOME is the pose the arm is in when you start.** Every recorded episode must start *and end* at the same
HOME, gripper open, still for about 1 s. That's how the orchestrator knows a stage is finished.

For each stage:
1. **Run:** the policy is reset and runs at 30 Hz.
2. **Done:** the arm has left HOME, come back within 10° and stayed still for 1 s. Or the stage's time limit
   (`max_seconds` in `STAGES`) runs out.
3. **Back to HOME:** a 2 s scripted move returns the arm exactly to HOME.
4. **Camera check:** the front camera checks the result: a 2-cube tower after pick1, 3 after pick2. By default a
   failed check is only reported. `--retry` redoes the stage, but only use it once you trust the check: a false
   "failed" makes the robot redo a stage that already worked.

**Ctrl-C once:** stop, go back to HOME, release the arm. **Twice:** release immediately.

Policy folders, task sentences and time limits are in `STAGES` at the top of [`orchestrate.py`](orchestrate.py).

**Test without the arm:** replay a recorded episode through a policy:

```bash
just run-all --replay pick --episode 3 --policy outputs/pulled/stack_all_act --stages pick1
```

It prints how far the policy's actions are from what you recorded, per joint. A few degrees means the
pipeline is right; tens of degrees means something is wired wrong.

## 9. Time horizons (no retraining needed)

ACT predicts `chunk_size` = 100 steps ahead (3.3 s at 30 Hz, fixed by training). It then executes
`n_action_steps` of them "blind" before looking at the cameras again. By default that's all 100, so the arm
can react up to 3.3 s late if the box moves or a grasp slips. Two settings change this at run time:

```bash
# re-plan every 25 steps (0.8 s): more reactive, almost free
just rollout outputs/pulled/pick_box_act "pick box" --policy.n_action_steps=25
just run-all --n-action-steps 25

# temporal ensembling: re-plan every step and blend the overlapping predictions (smoothest, most reactive)
just rollout outputs/pulled/pick_box_act "pick box" --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01
just run-all --ensemble
```

Measured on the laptop's RTX 4060: one inference takes about 15 ms (worst 28 ms), and the budget per
control step at 30 Hz is 33 ms. So even re-planning on every step fits.

| Setting | Reaction time | Cost | Try it when |
|---|---|---|---|
| default (100) | up to 3.3 s | lowest | it already works well |
| `n_action_steps=25` | up to 0.8 s | ~15 ms every 25 steps | the arm reacts late or misses a moved object |
| ensembling (`coeff 0.01`) | every step | ~15 ms every step | motion is jerky or hesitant at chunk changes |

Compare them on the robot with the same 5 start positions. An offline replay can't show the difference,
because recorded frames don't react to the arm.

## 10. Faster uploads: send finished datasets as video (`just upload-video`)

```bash
just upload-video push_00             # once a dataset is finished (not while recording into it)
just upload-video push_00 push_00_b   # same, under another name on the cloud (avoid clashes with a teammate)
```

1. **Encode:** the laptop encodes `data/<name>` as AV1 video with `convert_to_video.py` (LeRobot's encoder),
   about 1 min per 1,500 frames.
2. **Upload:** only the video version goes to `data_video/<name>` on the cloud machine. That's about 30x
   smaller: `push_00` went from 472 MB to 16 MB.
3. **Rebuild:** the cloud machine rebuilds the image dataset with `convert_to_images.py` and moves it into
   `data/<name>` only when complete. Mosaico and `just push` need images in the parquet files.
4. **No double upload:** the dataset is added to the `just sync` skip list, so the raw images aren't
   uploaded as well. Restart a `just sync` started before this command existed, since it ignores the list.

Measured on `push_00`: 1 min 56 s in total, against ~6.5 min for the raw upload. The rebuilt dataset is
identical to the original (metadata, stats, tasks, actions, joint states, timestamps) except the images,
which carry video compression at 38–42 dB PSNR (visually the same; LeRobot's public datasets are video too).

It refuses to run if `data/<name>` already exists on the cloud machine. The cloud machine needs FFmpeg for
`torchcodec` (installed with `sudo apt-get install ffmpeg`).

## 11. DAgger: correct the policy with the leader arm (`just dagger`)

The policy drives the robot. When it goes wrong, you pause it and correct it with the leader arm.
**Only your corrections are recorded**, one episode per correction, into `data/<name>`. Run the
command again with the same name to add more (it resumes automatically).

```bash
just dagger outputs/pulled/pick_box_act pick_box_dagger_00 "pick the little box and place it in the big box"
# optional: number of corrections (default 20), then extra flags, e.g. a shorter time horizon:
just dagger outputs/pulled/pick_box_act pick_box_dagger_00 "pick the little box and place it in the big box" 20 --policy.n_action_steps=30
```

| Key | When | What |
|---|---|---|
| `SPACE` | policy running | pause: the follower holds, the **leader is driven to the follower's pose** (keep your hands off until it stops) |
| `TAB` | paused | start a correction: the leader goes limp, you drive the robot, frames are recorded |
| `TAB` | correcting | stop the correction: the episode is saved, the leader holds |
| `SPACE` | paused | give control back to the policy |
| `ESC` | any time | quit (the dataset is finalised, the robot returns to its start pose) |

- Start each correction **just before** the mistake and finish the task in the correction, so the
  episode shows how to recover.
- Reset the scene yourself between attempts; the policy keeps running while not paused.
- The terminal window must have focus for the keys to work (X11).
- Camera names are mapped automatically when the model uses `top` and your `.env` uses `front`.
- Name the dataset `<task>_dagger_NN` (e.g. `pick_box_dagger_00`). The cloud merge then adds it to
  `pick_box_all`, dropping DAgger's extra `intervention` column. Upload it as any other dataset
  (`just upload-video pick_box_dagger_00` or the sync), then retrain, or fine-tune from the last checkpoint.

## 12. Task 3 as one motion (`just run-task3`)

Same orchestrator as `just run-all` (section 8), with three pick-and-place policies, one per object:

| Stage | Policy | Task sentence | Time limit |
|---|---|---|---|
| `box` | `outputs/pulled/pick_box_all_act` | pick the little box and place it in the big box | 40 s |
| `santa` | `outputs/pulled/pick_santa_all_act` | pick santa claus and place it in the box | 50 s |
| `lighthouse` | `outputs/pulled/pick_lighthouse_all_act_020000` | pick the lighthouse and place it in the box | 80 s |

```bash
just run-task3                                    # box -> santa -> lighthouse, start with the arm at HOME
just run-task3 --stages santa,lighthouse          # only some objects, in this order
just run-task3 --stage lighthouse=outputs/pulled/pick_lighthouse_all_act   # another policy for one stage (repeatable)
just run-task3 --n-action-steps 25                # or --ensemble, as in section 9
just run-task3 --display                          # live camera views in Rerun, as in section 8
```

Each stage ends when the arm has left HOME, come back within 10° and stayed there 1 s, or at its time limit
(about 1.5x the longest recorded episode). Then a scripted move puts the arm exactly back at HOME. There is no
camera check. Ctrl-C works as in section 8. Policies, sentences and limits are in `STAGES` at the top of
[`orchestrate_task3.py`](orchestrate_task3.py).

**Test without the arm:** one recording per stage, in the same order as `--stages`:

```bash
just run-task3 --replay pick_box_00:0,pick_santa_00:0,pick_lighthouse_00:0 --n-action-steps 25
just run-task3 --replay pick_santa_00:4 --stages santa     # one stage only
```

Every stage must end and the run must print `■ all stages done`, with inference well under the 33 ms budget
and a few degrees of error per joint.
