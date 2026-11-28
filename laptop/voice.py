"""Talk to the robot with ElevenLabs.

Press Enter and say a command (or type it and press Enter). The robot answers out loud and runs
the trained policy that matches the command, using `just rollout`.

    just voice              # needs ELEVENLABS_API_KEY in .env (without it, replies are only printed)
    just voice --dry-run    # don't move the robot: pretend for a few seconds instead
    just voice --mics       # list the microphones, then set VOICE_MIC in .env

Edit COMMANDS below to point each command at your trained policies (folders made with `just pull`).
ACT policies ignore the task sentence, so a voice command picks *which* policy runs: one per command.

Ctrl-C stops the running policy and quits. Keep it (or the arm's power) as the emergency stop:
a spoken "stop" takes about a second to be understood.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class Step:
    policy: str  # folder pulled with `just pull`, e.g. outputs/pulled/stack_all_act
    task: str  # task sentence given to the policy (ACT ignores it; language policies use it)
    say: str  # what the robot says when the step starts
    seconds: float  # stop the policy after this long


@dataclass
class Command:
    name: str
    keywords: tuple[str, ...]  # words that trigger it; the command with the most matching words wins
    steps: list[Step] = field(default_factory=list)


# --- edit here -------------------------------------------------------------------------------
TASK_DESCRIPTION = "My task is to stack the cubes into a tower, then push the tower one centimetre forward."

COMMANDS = [
    # one policy per stage (roadmap phase 4), if you train them
    Command("stack", ("stack", "pile", "build"), [
        Step("outputs/pulled/stack_act", "stack the cubes", "Stacking the cubes.", 60),
    ]),
    Command("push", ("push",), [
        Step("outputs/pulled/push_act", "push the tower forward", "Pushing the tower forward.", 30),
    ]),
    # the whole task with the combined policy (roadmap phase 1). Listed last so that
    # "push the tower" picks "push", but "stack the cubes and push the tower" picks this one.
    Command("all", ("everything", "whole", "all", "stack", "push"), [
        Step("outputs/pulled/stack_all_act", "stack the cubes and push the tower",
             "Stacking the cubes and pushing the tower.", 90),
    ]),
]
STOP_WORDS = ("stop", "halt", "freeze", "enough", "wait")
SCENE_WORDS = ("see", "scene", "look", "table", "cubes")  # "what do you see?" -> describe the camera view
DESCRIBE_WORDS = ("describe", "what", "doing", "explain", "task", "status")
QUIT_WORDS = ("quit", "exit", "goodbye", "bye")
# -----------------------------------------------------------------------------------------------

TTS_MODEL = "eleven_multilingual_v2"
STT_MODEL = "scribe_v2"
DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"  # any voice id from your ElevenLabs voice library works
RATE = 22050  # text-to-speech sample rate, played as raw 16-bit PCM by aplay (no ffmpeg needed)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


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
        self.client = None
        if api_key:
            from elevenlabs import ElevenLabs

            self.client = ElevenLabs(api_key=api_key)
        else:
            print("! ELEVENLABS_API_KEY is not set: replies are printed, and you must type commands.")

    def say(self, text: str) -> None:
        print(f"🤖 {text}")
        if not self.client:
            return
        try:
            key = hashlib.sha1(f"{self.voice_id}|{TTS_MODEL}|{text}".encode()).hexdigest()
            audio = self.cache / f"{key}.pcm"  # each phrase is generated once, then reused
            if not audio.exists():
                chunks = self.client.text_to_speech.convert(
                    voice_id=self.voice_id, text=text, model_id=TTS_MODEL, output_format=f"pcm_{RATE}"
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
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
            print(f"🎙  listening for {seconds:.0f} s...")
            rec = subprocess.run(["arecord", "-q", "-D", self.mic, "-f", "S16_LE", "-r", "16000", "-c", "1",
                                  "-d", str(int(seconds)), wav.name], check=False)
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


class Runner:
    """Runs the steps of one command in the background with `just rollout`."""

    def __init__(self, voice: Voice, dry_run: bool):
        self.voice, self.dry_run = voice, dry_run
        self.proc: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.stopping = threading.Event()
        self.status = "idle"
        self.log = HERE / "outputs" / "voice_rollout.log"

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, cmd: Command) -> None:
        if self.busy():
            self.voice.say("I'm already working. Say stop first.")
            return
        missing = [s.policy for s in cmd.steps if not (HERE / s.policy / "checkpoints" / "last").exists()]
        if missing and not self.dry_run:
            self.voice.say(f"I don't have a trained policy for {cmd.name} yet.")
            print(f"   missing: {', '.join(missing)} (bring one back with `just pull`, or edit COMMANDS in voice.py)")
            return
        self.stopping.clear()
        self.thread = threading.Thread(target=self._run, args=(cmd,), daemon=True)
        self.thread.start()

    def _run(self, cmd: Command) -> None:
        for i, step in enumerate(cmd.steps, 1):
            if self.stopping.is_set():
                break
            self.status = f"step {i} of {len(cmd.steps)}: {step.say.rstrip('.').lower()}"
            self.voice.say(step.say)
            if self.dry_run:
                print(f"   [dry run] would run: just rollout {step.policy} {step.task!r} for {step.seconds:.0f} s")
                args, limit = ["sleep", "5"], 5.0
            else:
                args, limit = ["just", "rollout", step.policy, step.task], step.seconds
                print(f"   running {step.policy} for up to {limit:.0f} s (output in {self.log.relative_to(HERE)})")
            started = time.monotonic()
            with open(self.log, "a") as log:
                # own process group, so we can stop the policy with Ctrl-C semantics (SIGINT) cleanly
                self.proc = subprocess.Popen(args, cwd=HERE, stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                while self.proc.poll() is None:
                    if self.stopping.is_set() or time.monotonic() - started > limit:
                        self._interrupt()
                        break
                    time.sleep(0.1)
            code = self.proc.wait()
            self.proc = None
            if code not in (0, -signal.SIGINT, 130) and not self.stopping.is_set() \
                    and time.monotonic() - started < limit:
                self.status = "idle"
                self.voice.say("Something went wrong. Check the rollout log.")
                return
        self.status = "idle"
        self.voice.say("Stopped." if self.stopping.is_set() else "Done.")

    def _interrupt(self) -> None:
        proc = self.proc
        if not proc or proc.poll() is not None:
            return
        os.killpg(proc.pid, signal.SIGINT)  # LeRobot disconnects the arm cleanly on Ctrl-C
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)

    def stop(self) -> None:
        self.stopping.set()
        self._interrupt()
        if self.thread:
            self.thread.join(timeout=15)


def pick_command(text: str) -> Command | None:
    said = set(words(text))
    scores = [(sum(w in said for w in c.keywords), -i, c) for i, c in enumerate(COMMANDS)]
    best = max(scores, key=lambda s: s[:2])
    return best[2] if best[0] > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="don't move the robot")
    parser.add_argument("--listen", type=float, default=4, help="seconds to record after Enter (default 4)")
    parser.add_argument("--mics", action="store_true", help="list the microphones and exit")
    args = parser.parse_args()

    if args.mics:
        subprocess.run(["arecord", "-L"], check=False)
        print("\nSet VOICE_MIC in .env to one of the names above, e.g. VOICE_MIC=plughw:CARD=Headset,DEV=0")
        return

    voice = Voice(
        api_key=os.environ.get("ELEVENLABS_API_KEY", "").strip(),
        voice_id=os.environ.get("ELEVENLABS_VOICE_ID", "").strip() or DEFAULT_VOICE,
        mic=os.environ.get("VOICE_MIC", "").strip() or "default",
        language=os.environ.get("VOICE_LANGUAGE", "").strip() or None,
    )
    runner = Runner(voice, args.dry_run)
    names = ", ".join(c.name for c in COMMANDS)
    print(f"Commands: {names}, stop, what do you see, describe, quit." + ("  [DRY RUN: the robot won't move]" if args.dry_run else ""))
    voice.say("Hello! I'm ready. Tell me what to do.")

    try:
        while True:
            typed = input("\n[Enter] to speak, or type a command > ").strip()
            text = typed or voice.listen(args.listen)
            if not text:
                continue
            said = set(words(text))
            if said & set(QUIT_WORDS):
                break
            if said & set(STOP_WORDS):
                if runner.busy():
                    runner.stop()
                else:
                    voice.say("I'm not doing anything.")
            elif said & set(SCENE_WORDS) and not said & {"stack", "push", "build", "pile"}:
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
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if runner.busy():
            print("stopping the robot...")
            runner.stop()
    voice.say("Goodbye.")


if __name__ == "__main__":
    sys.exit(main())
