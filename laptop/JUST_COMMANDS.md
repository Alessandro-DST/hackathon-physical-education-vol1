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
| `just pull-model <run> [step]` | Copy only a trained policy (~200 MB) into `outputs/pulled/<run>` (use this) |
| `just pull <path>` | Copy any folder from the cloud machine. A whole training run is ~9 GB, about 2 h on the venue network |
| `just dashboard [port]` | Show the cloud machine's training dashboard at `http://localhost:7860` |
| `just rollout <run> "<task>"` | Let a trained policy drive the follower |
| `just voice [--dry-run]` | Give spoken commands to the robot through ElevenLabs (see section 7) |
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

There's no `just` recipe for this, so use LeRobot or `rm`.

```bash
# delete episodes 3 and 7 (the rest get renumbered)
uv run lerobot-edit-dataset --repo_id local/pick --root data/pick \
    --operation.type delete_episodes --operation.episode_indices "[3, 7]"

# delete the whole dataset
rm -r data/pick
```

`just sync` never deletes anything on the cloud machine, so clean up the cloud copy by hand:

```bash
# after deleting episodes: make the cloud copy match exactly
rsync -az --delete data/pick/ hackathon:hackathon-physical-education-vol1/cloud/data/pick/
# after deleting a whole dataset
ssh hackathon 'rm -r hackathon-physical-education-vol1/cloud/data/pick'
```

Once a dataset has been sent to Mosaico with `just push`, local deletes don't remove it from
Mosaico. Clean up a dataset **before** you push it.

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

```bash
just voice --mics       # list microphones, then set VOICE_MIC in .env (e.g. your headset)
just voice --dry-run    # try it without moving the robot
just voice              # for real
```

Press **Enter** and speak for 4 s, or type a command and press Enter. The robot answers out loud
(ElevenLabs text-to-speech) and runs the policy that matches the command:

| Say | Runs |
|---|---|
| "stack the cubes" | `outputs/pulled/stack_act` |
| "push the tower" | `outputs/pulled/push_act` |
| "stack the cubes and push the tower" / "do everything" | `outputs/pulled/stack_all_act` |
| "stop" | stops the running policy |
| "what do you see?" / "look at the table" | describes the cubes the front camera sees (not while a policy runs) |
| "what are you doing?" / "describe the task" | says the task, or the current step |
| "quit" | stops everything and exits |

- **Setup:** put `ELEVENLABS_API_KEY` in `.env`. Without it, replies are only printed and you must type commands.
  `ELEVENLABS_VOICE_ID` and `VOICE_LANGUAGE` (e.g. `en`, `it`) are optional.
- **Policies:** edit `COMMANDS` at the top of [`voice.py`](voice.py) to change which policy each command runs,
  how long it may run, and what the robot says. A command whose policy isn't pulled yet answers
  "I don't have a trained policy for … yet".
- **Robot output:** the robot's own output goes to `outputs/voice_rollout.log`.
- **Cached phrases:** each phrase is generated once and cached in `outputs/voice_cache/`, so repeated replies cost no credits.
- **Emergency stop: Ctrl-C** (or the arm's power). A spoken "stop" takes about a second to be understood.
- Linux only for now: it uses `arecord` and `aplay`.

### Describing the scene

```bash
just see --quiet          # print what the front camera sees (no credits)
just see                  # and say it out loud
just see photo.png        # describe a saved image instead
```

Plain colour detection, no AI model: it finds the orange, green, blue and black cubes on the white table
and says where they are and which are stacked. Each run saves `outputs/scene.png` with the detected cubes boxed.

- **Reliable:** cubes lying apart, and a complete tower, when the arm isn't in the way.
- **Less reliable:** half-built towers seen at an angle, and anything the arm covers (hidden cubes are
  simply not mentioned).
- **If lighting changes and cubes are missed:** adjust `COLOURS` at the top of [`scene.py`](scene.py)
  and check `outputs/scene.png`.
- It uses only the `front` camera from `CAMERAS` in `.env`, never the laptop's own webcam, and it can't
  look while a policy or a recording is using the camera.
