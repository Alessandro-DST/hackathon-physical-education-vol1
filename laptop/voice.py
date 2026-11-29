"""Talk to the robot with ElevenLabs.

Press Enter and say a command (or type it and press Enter), in English or Italian. The robot answers out
loud and runs the matching stage(s) with an orchestrator, announcing each stage as it starts:
the cube stacking with `just run-all` (orchestrate.py), task 3 (box, Santa, lighthouse) with
`just run-task3` (orchestrate_task3.py). During the pick stages (box, Santa, lighthouse) it plays Christmas
music (ElevenLabs Music). `just demo` (demo_web.py) puts the same robot behind a web page with live cameras.

    just voice                       # needs ELEVENLABS_API_KEY in .env (without it, replies are only printed)
    just voice --dry-run             # don't move the robot: pretend instead (--dry-miss: pretend every stage fails)
    just voice --mics                # list the microphones, then set VOICE_MIC in .env
    just voice --listen 2            # record 2 s after Enter instead of 4 (a spoken "stop" is understood sooner)
    just voice --check               # keep the camera check of `just run-all` (off by default: it is unreliable)
    just voice --extra "--stage santa=outputs/pulled/pick_santa_dagger_act_005000"   # extra orchestrator options
    just voice --extra "--replay pick_santa_00:4"   # real orchestrator on a recording: the arm is not used

Commands: first cube, second cube, push, build the tower (stacking); box, santa, lighthouse, all objects (task 3);
stop, what do you see, describe, oops (angry voice), quit. The words are in COMMANDS below; which policy each
stage uses is set in STAGES in orchestrate.py / orchestrate_task3.py (or with --extra "--stage NAME=PATH").

Angry voice, on all six tasks: when a stage ends on its time limit (the policy got stuck) the robot says one of
MISS_LINES; when a run fails (non-zero exit that you didn't ask for) one of GIVE_UP_LINES. With --check also when
the camera check fails. The gripper alone can't tell a missed grasp (it closes the same way on the box or Santa as
on nothing), so if the robot misses but still goes back HOME, say or type "you missed" / "sbagliato" (or press
Missed! on the demo page): it gets angry all the same. In a dry run, stages sometimes "miss" on purpose.

Credits: every phrase and the song are generated once and cached in outputs/voice_cache/. Only new phrases, the
first composition of a song and each speech-to-text transcription cost credits.

Stopping: typing "stop" + Enter stops at once; a spoken "stop" takes about 5 s (4 s recording + transcription).
Ctrl-C stops the robot (it goes back to HOME) and quits. Keep it, or the arm's power, as the emergency stop.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPES = {"orchestrate": "run-all", "orchestrate_task3": "run-task3"}  # orchestrator script -> just recipe


@dataclass
class Command:
    name: str
    keywords: tuple[str, ...]  # words that trigger it; the command with the most matching words wins
    stages: str  # stages for the orchestrator's --stages, e.g. "pick1" ("" = all of them, in order)
    say: str = ""  # optional line before starting (each stage is also announced, see STAGE_LINES)
    script: str = "orchestrate"  # orchestrate (`just run-all`) or orchestrate_task3 (`just run-task3`)


# --- edit here -------------------------------------------------------------------------------
TASK_DESCRIPTION = ("I can stack the cubes into a tower and push it forward, or put the little box, "
                    "Santa Claus and the lighthouse into the big box.")

# Ties go to the command listed first: "push" -> push, but "push the tower" scores 2 for build the tower;
# "all objects" -> all objects (listed before build the tower).
# Avoid number words ("one", "1"): "push it 1 cm" would pick a stage.
COMMANDS = [
    Command("first cube", ("first", "primo"), "pick1"),
    Command("second cube", ("second", "secondo"), "pick2"),
    Command("push", ("push", "spingi", "spingere", "tower", "torre"), "push"),  # "push the tower" -> push (tie, listed first)
    Command("all objects", ("objects", "object", "oggetti", "oggetto"), "", "Let's tidy up. Everything goes in the box.",
            script="orchestrate_task3"),
    Command("box", ("box", "little", "scatola", "scatolina"), "box", script="orchestrate_task3"),
    Command("santa", ("santa", "claus", "babbo", "natale", "christmas"), "santa", "Ho ho ho!",
            script="orchestrate_task3"),
    Command("lighthouse", ("lighthouse", "faro"), "lighthouse", script="orchestrate_task3"),
    Command("build the tower", ("build", "tower", "everything", "whole", "all", "stack", "push", "tutto", "impila",
                                "torre", "costruisci", "spingi"), "", "Let's build the tower."),
]
STAGE_LINES = {  # said when the orchestrator starts a stage
    "pick1": "Picking up the first cube.",
    "pick2": "Now the second cube.",
    "push": "Now pushing the tower forward.",
    "box": "Picking up the little box.",
    "santa": "Now Santa Claus.",
    "lighthouse": "Now the lighthouse.",
}
# Music during a stage, keyed by stage name: it starts with the stage, loops, and stops when the stage ends.
# Changing the prompt (or SONG_SECONDS) composes a new song. Don't name songs or artists in the prompt:
# ElevenLabs Music refuses those ("violated our Terms of Service"), even public-domain ones like Jingle Bells.
JINGLE_BELLS = ("Cheerful instrumental Christmas holiday music with jingling sleigh bells, piano and glockenspiel "
                "over a bouncy bass, festive and joyful winter mood, steady tempo, loops smoothly.")
SONGS = {"box": JINGLE_BELLS, "santa": JINGLE_BELLS, "lighthouse": JINGLE_BELLS}
SONG_SECONDS = 30  # length of the composed song; it loops if the run lasts longer
SONG_VOLUME = 0.4  # the music is played quieter, so the robot's voice stays audible over it
# Tags in [brackets] are spoken by the eleven_v3 model (angry, frustrated, sighs...); other lines by TTS_MODEL.
MISS_LINES = [  # a stage ended on its time limit (or the camera check failed, with --check)
    "[angry] Argh! I missed it!",
    "[frustrated] Come on! That was right there!",
    "[annoyed] Seriously? I had it!",
    "[groans] Not again...",
    "[angry] Who moved it? It was right there!",
]
GIVE_UP_LINES = [  # the run failed
    "[sighs] I give up. This is impossible.",
    "[frustrated] That's it, I'm done trying.",
    "[annoyed] Fine. You do it then.",
]
STOP_WORDS = ("stop", "halt", "freeze", "enough", "wait", "ferma", "fermati", "basta", "alt")
SCENE_WORDS = ("see", "scene", "look", "table", "cubes", "vedi", "guarda", "tavolo", "cubi")
DESCRIBE_WORDS = ("describe", "what", "doing", "explain", "task", "status", "descrivi", "cosa", "stai", "compito")
OOPS_WORDS = ("oops", "missed", "miss", "sbagliato", "sbagliata", "mancato")  # angry voice by hand (demo backup)
QUIT_WORDS = ("quit", "exit", "goodbye", "bye", "esci", "arrivederci")
DRY_MISS_CHANCE = 0.3  # in a dry run, how often a fake stage "misses" (ends on its time limit) on purpose
# -----------------------------------------------------------------------------------------------

TTS_MODEL = "eleven_multilingual_v2"
TAGGED_MODEL = "eleven_v3"  # understands audio tags like [angry]
TAGGED = re.compile(r"\[[a-z ]+\]", re.IGNORECASE)
STT_MODEL = "scribe_v2"
MUSIC_MODEL = "music_v1"
DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"  # any voice id from your ElevenLabs voice library works
RATE = 22050  # text-to-speech sample rate, played as raw 16-bit PCM by aplay (no ffmpeg needed)
SONG_RATE = 44100  # the song (mp3) is decoded with PyAV to raw 16-bit stereo PCM at this rate


class Feed:
    """What happened, for the demo page: spoken lines, what the user said, stages, music, results."""

    def __init__(self, size: int = 200):
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.size, self.seq = size, 0
        self.last: dict[str, float] = {}  # kind -> time of the last event of that kind (for the robot's mood)

    def add(self, kind: str, text: str = "") -> None:
        with self.lock:
            self.seq += 1
            self.events = (self.events + [{"id": self.seq, "t": time.time(), "kind": kind, "text": text}])[-self.size:]
            self.last[kind] = time.time()

    def since(self, seq: int) -> list[dict]:
        with self.lock:
            return [e for e in self.events if e["id"] > seq]

    def ago(self, kind: str) -> float:
        return time.time() - self.last.get(kind, 0)


FEED = Feed()


def words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def brief(e: Exception) -> str:
    """ElevenLabs API errors are long; keep the status code and message."""
    body, code = getattr(e, "body", None), getattr(e, "status_code", None)
    if isinstance(body, dict):
        detail = body.get("detail", body)
        msg = detail.get("message", detail) if isinstance(detail, dict) else detail
        return f"HTTP {code}: {msg}"
    return str(e)[:200]


class Voice:
    """Speech in and out through ElevenLabs. Without an API key it only prints."""

    def __init__(self, api_key: str, voice_id: str, mic: str, language: str | None):
        self.voice_id, self.mic, self.language = voice_id, mic, language
        self.cache = HERE / "outputs" / "voice_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.listening = False
        self.client = None
        if api_key:
            from elevenlabs import ElevenLabs

            self.client = ElevenLabs(api_key=api_key)
        else:
            print("! ELEVENLABS_API_KEY is not set: replies are printed, and you must type commands.")

    def say(self, text: str) -> None:
        print(f"🤖 {text}")
        FEED.add("say", text)
        if not self.client:
            return
        try:
            model = TAGGED_MODEL if TAGGED.search(text) else TTS_MODEL
            key = hashlib.sha1(f"{self.voice_id}|{model}|{text}".encode()).hexdigest()
            audio = self.cache / f"{key}.pcm"  # each phrase is generated once, then reused
            if not audio.exists():
                chunks = self.client.text_to_speech.convert(
                    voice_id=self.voice_id, text=text, model_id=model, output_format=f"pcm_{RATE}"
                )
                audio.write_bytes(b"".join(chunks))
            with self.lock:
                subprocess.run(["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(RATE), "-c", "1", str(audio)],
                               check=False)
        except Exception as e:  # never let audio problems stop the robot loop
            print(f"! text-to-speech failed: {brief(e)}")

    def listen(self, seconds: float) -> str:
        if not self.client:
            return ""
        self.listening = True
        try:
            return self._listen(seconds)
        finally:
            self.listening = False

    def _listen(self, seconds: float) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
            print(f"🎙  listening for {seconds:.0f} s...")
            rec = subprocess.run(["arecord", "-q", "-D", self.mic, "-f", "S16_LE", "-r", "16000", "-c", "1",
                                  "-d", str(max(1, int(seconds))), wav.name], check=False)
            if rec.returncode != 0:
                print(f"! recording failed: check VOICE_MIC ({self.mic}) with `just voice --mics`")
                return ""
            try:
                extra = {"language_code": self.language} if self.language else {}
                with open(wav.name, "rb") as f:
                    result = self.client.speech_to_text.convert(file=f, model_id=STT_MODEL, **extra)
                text = getattr(result, "text", "") or ""
            except Exception as e:
                print(f"! speech-to-text failed: {brief(e)}")
                return ""
        print(f"🗣  {text!r}")
        return text


def mp3_to_pcm(mp3: Path, pcm: Path, volume: float) -> None:
    """Decode an mp3 with PyAV (installed with LeRobot) to raw 16-bit stereo PCM for aplay, quieter."""
    import av
    import numpy as np

    parts = []
    resampler = av.AudioResampler(format="s16", layout="stereo", rate=SONG_RATE)
    with av.open(str(mp3)) as container:
        for frame in container.decode(audio=0):
            parts += [f.to_ndarray() for f in resampler.resample(frame)]
        parts += [f.to_ndarray() for f in resampler.resample(None)]
    samples = np.concatenate(parts, axis=1).astype(np.float32) * volume
    tmp = pcm.with_suffix(".tmp")
    tmp.write_bytes(np.clip(samples, -32768, 32767).astype("<i2").tobytes())
    tmp.replace(pcm)


class Music:
    """A song composed once with ElevenLabs Music, cached, and looped with aplay until stopped."""

    def __init__(self, voice: Voice):
        self.voice = voice
        self.failed: set[str] = set()  # prompts that failed this session: not retried (each try may cost)
        self.prep_lock = threading.Lock()
        self.play_lock = threading.Lock()
        self.stopped = threading.Event()
        self.proc: subprocess.Popen | None = None

    def playing(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None

    def path(self, prompt: str) -> Path:
        key = hashlib.sha1(f"{MUSIC_MODEL}|{SONG_SECONDS}|{SONG_VOLUME}|{prompt}".encode()).hexdigest()
        return self.voice.cache / f"song_{key}.pcm"

    def prepare(self, prompt: str) -> Path | None:
        """The song's PCM file, composing it first if needed (slow: about a minute). None if unavailable."""
        with self.prep_lock:
            pcm = self.path(prompt)
            if pcm.exists():
                return pcm
            if not self.voice.client or prompt in self.failed:
                return None
            print("♪  composing the song with ElevenLabs Music (only the first time, takes a while)...")
            try:
                mp3 = pcm.with_suffix(".mp3")
                chunks = self.voice.client.music.compose(
                    prompt=prompt, music_length_ms=SONG_SECONDS * 1000, model_id=MUSIC_MODEL,
                    force_instrumental=True, output_format="mp3_44100_128",
                )
                mp3.write_bytes(b"".join(chunks))
                mp3_to_pcm(mp3, pcm, SONG_VOLUME)
                print("♪  song ready")
                return pcm
            except Exception as e:  # e.g. the plan has no Music access: carry on without music
                print(f"! music generation failed: {brief(e)} (carrying on without music)")
                FEED.add("info", "music generation failed: carrying on without music")
                self.failed.add(prompt)
                return None

    def prepare_async(self, prompt: str) -> None:
        threading.Thread(target=self.prepare, args=(prompt,), daemon=True).start()

    def play(self, prompt: str) -> None:
        """Loop the song in the background (as soon as it is composed) until stop()."""
        self.stop()
        self.stopped = stopped = threading.Event()
        threading.Thread(target=self._loop, args=(prompt, stopped), daemon=True).start()

    def _loop(self, prompt: str, stopped: threading.Event) -> None:
        pcm = self.prepare(prompt)
        if pcm is None:
            return
        while not stopped.is_set():
            with self.play_lock:
                if stopped.is_set():
                    return
                self.proc = proc = subprocess.Popen(
                    ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(SONG_RATE), "-c", "2", str(pcm)])
            if proc.wait() != 0 and not stopped.is_set():
                print("! music playback failed")
                return

    def stop(self) -> None:
        self.stopped.set()
        with self.play_lock:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
            self.proc = None


def policy_overrides(extra: list[str]) -> tuple[dict[str, str], str | None]:
    """--stage NAME=PATH and --policy PATH given through --extra, for the missing-policy check."""
    stage, single = {}, None
    for i, arg in enumerate(extra):
        flag, eq, value = arg.partition("=")
        if flag not in ("--stage", "--policy"):
            continue
        value = value if eq else (extra[i + 1] if i + 1 < len(extra) else "")
        if flag == "--policy":
            single = value
        else:
            name, _, path = value.partition("=")
            stage[name] = path
    return stage, single


def extra_for(extra: list[str], stage_names: set[str]) -> list[str]:
    """--extra without the --stage NAME=PATH options of the other orchestrator (its parser would refuse them)."""
    out, skip = [], False
    for i, arg in enumerate(extra):
        if skip:
            skip = False
            continue
        flag, eq, value = arg.partition("=")
        if flag == "--stage":
            value = value if eq else (extra[i + 1] if i + 1 < len(extra) else "")
            skip = not eq
            if value.partition("=")[0] not in stage_names:
                continue
            out += [arg] if eq else [arg, value]
        else:
            out.append(arg)
    return out


def has_model(folder: Path) -> bool:
    """A fully pulled policy: its weights are there (not only config.json, as while `just pull-model` runs)."""
    return any((p / "model.safetensors").exists() for p in (folder / "checkpoints" / "last" / "pretrained_model", folder))


class Runner:
    """Runs a command's stages in the background with its orchestrator (`just run-all` or `just run-task3`)."""

    def __init__(self, voice: Voice, dry_run: bool, extra: list[str] | None = None, check: bool = False,
                 dry_seconds: float = 4, dry_miss: bool = False, live: Path | None = None):
        self.voice, self.dry_run, self.check = voice, dry_run, check
        self.live = live  # folder where the orchestrator writes camera frames for the demo page (--live)
        self.extra = extra or []
        self.dry_seconds, self.dry_miss = dry_seconds, dry_miss
        self.music = Music(voice)
        self.proc: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.stopping = threading.Event()
        self.status = "idle"
        self.stage: str | None = None  # the stage running now
        self.angry_said = False  # one angry line per stage attempt
        self.gave_up = False
        self.log = HERE / "outputs" / "voice_rollout.log"

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, cmd: Command) -> None:
        if self.busy():
            self.voice.say("I'm already working. Say stop first.")
            return
        all_stages = importlib.import_module(cmd.script).STAGES
        by_name = {s.name: s for s in all_stages}
        stages = cmd.stages.split(",") if cmd.stages else list(by_name)
        unknown = [s for s in stages if s not in by_name]
        if unknown:
            print(f"   COMMANDS refers to stages {unknown} that are not in STAGES in {cmd.script}.py")
            return
        override, single = policy_overrides(self.extra)
        missing = [p for p in (override.get(s) or single or by_name[s].policy for s in stages)
                   if not has_model(HERE / p)]
        if missing and not self.dry_run:
            self.voice.say(f"I don't have a trained policy for {cmd.name} yet.")
            print(f"   missing or incomplete: {', '.join(missing)} (bring them back with `just pull-model`)")
            return
        limit = sum(by_name[s].max_seconds + 15 for s in stages) + 30  # + moves home, checks, loading
        for prompt in {SONGS[s] for s in stages if s in SONGS}:
            self.music.prepare_async(prompt)  # compose now (first time only), so it is ready sooner
        self.stopping.clear()
        self.thread = threading.Thread(target=self._run, args=(cmd, stages, limit), daemon=True)
        self.thread.start()

    def command_line(self, cmd: Command) -> list[str]:
        args = ["just", RECIPES[cmd.script]] + (["--stages", cmd.stages] if cmd.stages else [])
        if cmd.script == "orchestrate" and not self.check:
            args.append("--no-check")  # the camera check is unreliable (all cubes look alike): see --check
        if self.live:
            args += ["--live", str(self.live)]
        return args + extra_for(self.extra, {s.name for s in importlib.import_module(cmd.script).STAGES})

    def _run(self, cmd: Command, stages: list[str], limit: float) -> None:
        real = self.command_line(cmd)
        if self.dry_run:  # pretend: print the stage lines the orchestrator would print
            print(f"   [dry run] would run: {shlex.join(real)} (stopped after {limit:.0f} s at most)")
            def why() -> str:  # sometimes "miss" on purpose, to show the angry robot
                miss = self.dry_miss or random.random() < DRY_MISS_CHANCE
                return "time limit (60 s)" if miss else f"back at HOME after {self.dry_seconds:g} s"

            fake = "; ".join(f"echo '  ▶ {s} (attempt 1)'; sleep {self.dry_seconds:g}; echo '  {s} ended: {why()}'"
                             for s in stages)
            args = ["bash", "-c", fake + "; echo '■ all stages done'"]
        else:
            args = real
            print(f"   running {shlex.join(real)} (output in {self.log.relative_to(HERE)})")
        FEED.add("run", cmd.name)
        if self.live:
            for old in self.live.glob("*.jpg"):  # no stale frames from the previous run
                old.unlink(missing_ok=True)
        if cmd.say:
            self.voice.say(cmd.say)
        self.gave_up = self.angry_said = False
        started = time.monotonic()
        # own process group, so it can be stopped like Ctrl-C (SIGINT): the robot goes back to HOME
        self.proc = proc = subprocess.Popen(args, cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)

        def watchdog() -> None:
            while proc.poll() is None:
                if self.stopping.is_set() or time.monotonic() - started > limit:
                    self._interrupt()
                    return
                time.sleep(0.1)

        threading.Thread(target=watchdog, daemon=True).start()
        with open(self.log, "a") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                self.on_line(line)
        code = proc.wait()
        self.music.stop()
        self.proc = None
        self.status, self.stage = "idle", None
        self.finish(code)

    def on_line(self, line: str) -> None:
        """React to one line of the orchestrator's output: announce stages, music, angry voice."""
        if m := re.search(r"▶ (\w+)", line):
            self.stage = m.group(1)
            self.status = f"the {self.stage} stage"
            self.angry_said = False
            FEED.add("stage", self.stage)
            if self.stage in SONGS and not self.stopping.is_set():
                self.music.play(SONGS[self.stage])  # this stage sings: starts with it, stops when it ends
            self.voice.say(STAGE_LINES.get(self.stage, f"Starting {self.stage}."))
        elif m := re.search(r"(\w+) ended: (.*)", line):
            if m.group(1) in SONGS:
                self.music.stop()
            if m.group(2).startswith("time limit"):
                self.angry(MISS_LINES)
            FEED.add("info", f"{m.group(1)} ended: {m.group(2).strip()}")
        elif "✗ camera" in line:
            self.angry(MISS_LINES)
        elif "giving up" in line:
            self.gave_up = True
            self.angry(GIVE_UP_LINES, once=False)

    def angry(self, lines: list[str], once: bool = True) -> None:
        """One angry line per stage attempt (none after the user asked to stop)."""
        if self.stopping.is_set() or (once and self.angry_said):
            return
        self.angry_said = True
        FEED.add("angry")
        self.voice.say(random.choice(lines))

    def finish(self, code: int) -> None:
        if self.stopping.is_set():
            FEED.add("stopped")
            self.voice.say("Stopped.")
        elif code == 0:
            FEED.add("done")
            self.voice.say("Done.")
        else:
            FEED.add("failed", f"exit {code}")
            if not self.gave_up:
                self.angry(GIVE_UP_LINES, once=False)
            print(f"   the orchestrator failed (exit {code}): see {self.log.relative_to(HERE)}")

    def oops(self) -> None:
        """The angry voice on demand: the robot missed but didn't notice (a backup for demos)."""
        FEED.add("angry")
        self.voice.say(random.choice(MISS_LINES))

    def _interrupt(self) -> None:
        proc = self.proc
        if not proc or proc.poll() is not None:
            return
        os.killpg(proc.pid, signal.SIGINT)  # the orchestrator moves the arm back to HOME, then releases it
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)

    def stop(self) -> None:
        FEED.add("stop")
        self.stopping.set()
        self.music.stop()
        self._interrupt()
        if self.thread:
            self.thread.join(timeout=20)


def pick_command(text: str) -> Command | None:
    said = set(words(text))
    scores = [(sum(w in said for w in c.keywords), -i, c) for i, c in enumerate(COMMANDS)]
    best = max(scores, key=lambda s: s[:2])
    return best[2] if best[0] > 0 else None


def mood(runner: Runner) -> str:
    """The robot's face on the demo page."""
    if runner.voice.listening:
        return "listening"
    if FEED.ago("angry") < 8:
        return "angry"
    if runner.music.playing():
        return "singing"
    if runner.busy():
        return "working"
    if FEED.ago("done") < 8:
        return "happy"
    return "idle"


def handle(text: str, voice: Voice, runner: Runner) -> bool:
    """Act on one command (spoken or typed, from the terminal or the demo page). False means quit."""
    names = ", ".join(c.name for c in COMMANDS)
    FEED.add("user", text)
    said = set(words(text))
    if said & set(QUIT_WORDS):
        return False
    if said & set(STOP_WORDS):
        if runner.busy():
            runner.stop()
        else:
            voice.say("I'm not doing anything.")
    elif said & set(OOPS_WORDS):
        runner.oops()
    elif said & set(SCENE_WORDS) and not any(said & set(c.keywords) for c in COMMANDS):
        if runner.busy():
            voice.say("I can't look right now: the policy is using the camera.")
        else:
            from scene import describe_live

            voice.say(describe_live())
    elif (cmd := pick_command(text)) is not None:
        runner.start(cmd)
    elif said & set(DESCRIBE_WORDS):
        voice.say(TASK_DESCRIPTION if runner.status == "idle" else f"I'm on {runner.status}.")
    else:
        voice.say(f"Sorry, I didn't understand. You can say {names}, or stop.")
    return True


def make_voice() -> Voice:
    return Voice(
        api_key=os.environ.get("ELEVENLABS_API_KEY", "").strip(),
        voice_id=os.environ.get("ELEVENLABS_VOICE_ID", "").strip() or DEFAULT_VOICE,
        mic=os.environ.get("VOICE_MIC", "").strip() or "default",
        language=os.environ.get("VOICE_LANGUAGE", "").strip() or None,
    )


def add_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by `just voice` and `just demo`."""
    parser.add_argument("--dry-run", action="store_true", help="don't move the robot")
    parser.add_argument("--dry-seconds", type=float, default=4, help="with --dry-run: seconds each fake stage lasts")
    parser.add_argument("--dry-miss", action="store_true",
                        help="with --dry-run: every fake stage ends on its time limit (otherwise about 1 in 3)")
    parser.add_argument("--listen", type=float, default=4, help="seconds to record after Enter (default 4)")
    parser.add_argument("--check", action="store_true",
                        help="keep the camera check between stacking stages (default: run-all --no-check)")
    parser.add_argument("--extra", default="", metavar="OPTIONS",
                        help='more orchestrator options, e.g. --extra "--stage santa=outputs/pulled/X --n-action-steps 25"')


def repl(voice: Voice, runner: Runner, listen: float, prompt: str = "[Enter] to speak, or type a command > ") -> None:
    """The terminal loop: Enter to speak, or type a command."""
    try:
        while True:
            typed = input(f"\n{prompt}").strip()
            text = typed or voice.listen(listen)
            if text and not handle(text, voice, runner):
                break
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if runner.busy():
            print("stopping the robot...")
            runner.stop()
        runner.music.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_options(parser)
    parser.add_argument("--mics", action="store_true", help="list the microphones and exit")
    args = parser.parse_args()

    if args.mics:
        subprocess.run(["arecord", "-L"], check=False)
        print("\nSet VOICE_MIC in .env to one of the names above, e.g. VOICE_MIC=plughw:CARD=Headset,DEV=0")
        return

    voice = make_voice()
    runner = Runner(voice, args.dry_run, shlex.split(args.extra), args.check, args.dry_seconds, args.dry_miss)
    names = ", ".join(c.name for c in COMMANDS)
    print(f"Commands: {names}, stop, what do you see, describe, oops, quit."
          + ("  [DRY RUN: the robot won't move]" if args.dry_run else ""))
    voice.say("Hello! I'm ready. Tell me what to do.")

    repl(voice, runner, args.listen)
    voice.say("Goodbye.")


if __name__ == "__main__":
    sys.exit(main())
