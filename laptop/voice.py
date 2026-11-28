"""Talk to the robot with ElevenLabs.

Press Enter and say a command (or type it and press Enter), in English or Italian. The robot answers out
loud and runs the matching stage(s) with the orchestrator (`just run-all`, see orchestrate.py), announcing
each stage as it starts.

    just voice              # needs ELEVENLABS_API_KEY in .env (without it, replies are only printed)
    just voice --dry-run    # don't move the robot: pretend instead
    just voice --mics       # list the microphones, then set VOICE_MIC in .env

Which policy each stage uses is set in STAGES in orchestrate.py; the voice commands are in COMMANDS below.

Ctrl-C stops the robot (it goes back to HOME) and quits. Keep it, or the arm's power, as the emergency
stop: a spoken "stop" takes about a second to be understood.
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
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class Command:
    name: str
    keywords: tuple[str, ...]  # words that trigger it; the command with the most matching words wins
    stages: str  # stages for `just run-all --stages ...`, e.g. "pick1" ("" = all of them, in order)
    say: str = ""  # optional line before starting (each stage is also announced, see STAGE_LINES)


# --- edit here -------------------------------------------------------------------------------
TASK_DESCRIPTION = "My task is to stack the cubes into a tower, then push the tower one centimetre forward."

# Ties go to the command listed first: "push the tower" -> push, but "stack the cubes and push the
# tower" scores 2 for everything. Avoid number words ("one", "1"): "push it 1 cm" would pick a stage.
COMMANDS = [
    Command("first cube", ("first", "primo"), "pick1"),
    Command("second cube", ("second", "secondo"), "pick2"),
    Command("push", ("push", "spingi", "spingere"), "push"),
    Command("everything", ("everything", "whole", "all", "stack", "push", "tutto", "impila", "spingi"), "",
            "Let's build the tower."),
]
STAGE_LINES = {  # said when the orchestrator starts a stage
    "pick1": "Picking up the first cube.",
    "pick2": "Now the second cube.",
    "push": "Now pushing the tower forward.",
}
STOP_WORDS = ("stop", "halt", "freeze", "enough", "wait", "ferma", "fermati", "basta", "alt")
SCENE_WORDS = ("see", "scene", "look", "table", "cubes", "vedi", "guarda", "tavolo", "cubi")
DESCRIBE_WORDS = ("describe", "what", "doing", "explain", "task", "status", "descrivi", "cosa", "stai", "compito")
QUIT_WORDS = ("quit", "exit", "goodbye", "bye", "esci", "arrivederci")
# -----------------------------------------------------------------------------------------------

TTS_MODEL = "eleven_multilingual_v2"
STT_MODEL = "scribe_v2"
DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"  # any voice id from your ElevenLabs voice library works
RATE = 22050  # text-to-speech sample rate, played as raw 16-bit PCM by aplay (no ffmpeg needed)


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
    """Runs a command's stages in the background with the orchestrator (`just run-all`)."""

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
        from orchestrate import STAGES

        if self.busy():
            self.voice.say("I'm already working. Say stop first.")
            return
        by_name = {s.name: s for s in STAGES}
        stages = cmd.stages.split(",") if cmd.stages else list(by_name)
        unknown = [s for s in stages if s not in by_name]
        if unknown:
            print(f"   COMMANDS refers to stages {unknown} that are not in STAGES in orchestrate.py")
            return
        missing = [by_name[s].policy for s in stages
                   if not (HERE / by_name[s].policy / "checkpoints" / "last" / "pretrained_model").exists()]
        if missing and not self.dry_run:
            self.voice.say(f"I don't have a trained policy for {cmd.name} yet.")
            print(f"   missing: {', '.join(missing)} (bring them back with `just pull-model`)")
            return
        limit = sum(by_name[s].max_seconds + 15 for s in stages) + 30  # + moves home, checks, loading
        self.stopping.clear()
        self.thread = threading.Thread(target=self._run, args=(cmd, stages, limit), daemon=True)
        self.thread.start()

    def _run(self, cmd: Command, stages: list[str], limit: float) -> None:
        real = ["just", "run-all"] + (["--stages", cmd.stages] if cmd.stages else [])
        if self.dry_run:  # pretend: print the stage lines the orchestrator would print
            print(f"   [dry run] would run: {' '.join(real)} (stopped after {limit:.0f} s at most)")
            fake = "; ".join(f"echo '  ▶ {s} (attempt 1)'; sleep 2; echo '  {s} ended: dry run'" for s in stages)
            args = ["bash", "-c", fake + "; echo '■ all stages done'"]
        else:
            args = real
            print(f"   running {' '.join(real)} (output in {self.log.relative_to(HERE)})")
        if cmd.say:
            self.voice.say(cmd.say)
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
            for line in proc.stdout:  # announce what the orchestrator is doing
                log.write(line)
                log.flush()
                if m := re.search(r"▶ (\w+)", line):
                    self.status = f"the {m.group(1)} stage"
                    self.voice.say(STAGE_LINES.get(m.group(1), f"Starting {m.group(1)}."))
                elif "✗ camera" in line:
                    self.voice.say("Hmm, that doesn't look right.")
                elif "giving up" in line:
                    self.voice.say("I couldn't do it, sorry.")
        code = proc.wait()
        self.proc = None
        self.status = "idle"
        if self.stopping.is_set():
            self.voice.say("Stopped.")
        elif code == 0:
            self.voice.say("Done.")
        else:
            self.voice.say("Something went wrong. Check the log.")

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
        self.stopping.set()
        self._interrupt()
        if self.thread:
            self.thread.join(timeout=20)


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
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if runner.busy():
            print("stopping the robot...")
            runner.stop()
    voice.say("Goodbye.")


if __name__ == "__main__":
    sys.exit(main())
