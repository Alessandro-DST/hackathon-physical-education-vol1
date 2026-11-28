"""Describe the cubes on the table from the front camera, with plain colour detection (no AI model, no key).

    just see                 # look through the front camera, print and speak the description
    just see --quiet         # print only (no ElevenLabs credits)
    just see photo.png ...   # describe saved images instead (no camera needed), also spoken

Each run saves outputs/scene.png with the detected cubes boxed, to check what it saw.
voice.py uses describe_live() when you say "what do you see?".

Tuned for the hackathon cubes (orange, green, blue, dark purple) on a white table. The arm is orange too,
so anything touching the big orange arm region is ignored. If lighting changes and cubes are
missed, adjust COLOURS below and look at outputs/scene.png.
"""

from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

# HSV ranges (OpenCV: H 0-179, S and V 0-255). Each colour may have several ranges.
COLOURS = {
    "orange": [((3, 120, 80), (22, 255, 255))],
    "red": [((0, 120, 80), (2, 255, 255)), ((170, 120, 80), (179, 255, 255))],
    "green": [((40, 70, 30), (90, 255, 220))],  # real green faces stay >= ~39; darker "green" is a shaded blue face
    "blue": [((90, 110, 18), (130, 255, 255))],  # measured down to H 92 and brightness 28 in dim light
    # the purple cube is so dark on camera that its hue is unreliable: detect it as "dark AND dull" instead.
    # Dark blue/green and the arm's black servos are dark too, but strongly saturated, so they don't match.
    "purple": [((0, 0, 0), (179, 140, 65))],
}
MIN_AREA, MAX_AREA = 300, 9000  # a cube is roughly 40-80 px wide; a cube half-hidden in a tower is a strip
ARM_MIN_AREA = 12000  # orange blobs bigger than this are the arm, not a cube
ARM_MARGIN = 40  # ignore cube candidates within this many pixels of the arm
ORANGE_NEARBY_MAX = 150  # an orange candidate with more orange pixels around it is part of the arm


@dataclass
class Cube:
    colour: str
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def bottom(self) -> int:
        return self.y + self.h


def colour_mask(hsv: np.ndarray, colour: str) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOURS[colour]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)


def arm_mask(hsv: np.ndarray) -> np.ndarray:
    """The large orange regions (the arm), grown by ARM_MARGIN."""
    orange = colour_mask(hsv, "orange")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(orange)
    arm = np.zeros_like(orange)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= ARM_MIN_AREA:
            arm[labels == i] = 255
    if arm.any():
        arm = cv2.dilate(arm, np.ones((ARM_MARGIN * 2 + 1,) * 2, np.uint8))
    return arm


def normalise(bgr: np.ndarray) -> np.ndarray:
    """Scale to 640 px wide: the size thresholds above are tuned for the camera's 640x480 frames."""
    h, w = bgr.shape[:2]
    return bgr if w == 640 else cv2.resize(bgr, (640, round(h * 640 / w)), interpolation=cv2.INTER_LINEAR)


def detect(bgr: np.ndarray) -> list[Cube]:
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    arm = arm_mask(hsv)
    height, width = hsv.shape[:2]
    orange = colour_mask(hsv, "orange")
    cubes = []
    for colour in COLOURS:
        mask = orange if colour == "orange" else colour_mask(hsv, colour)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if not (MIN_AREA <= area <= MAX_AREA):
                continue
            if not (0.33 <= w / h <= 3.0) or area / (w * h) < 0.4:  # cubes are compact (half-hidden ones less so), cables are not
                continue
            if arm[y:y + h, x:x + w].mean() > 40:  # part of / touching the arm
                continue
            if x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2:  # cut by the frame edge: arm base
                continue
            if colour == "orange" and orange_nearby(orange, c, x, y, w, h) > ORANGE_NEARBY_MAX:
                continue  # the orange cube stands alone; arm pieces have more orange around them
            cubes.append(Cube(colour, x, y, w, h))
    return merge_faces(dedupe(cubes))


def merge_faces(cubes: list[Cube]) -> list[Cube]:
    """In dim light a cube's lit top face and its shaded front face can read as two blobs: a short coloured
    one with a dark ("purple") one right under it. Together they are one cube tall, so merge them.
    Real towers are not affected: the top cube shows its full height, and a short middle cube has a cube on it."""
    if len(cubes) < 2:
        return cubes
    full = max(c.h for c in cubes)
    out = list(cubes)
    def covered(c: Cube) -> bool:  # another cube sits right on top of c (c is then the middle of a tower)
        return any(o is not c and abs(o.cx - c.cx) < 0.5 * max(o.w, c.w) and -0.5 * c.h <= c.y - o.bottom <= 12
                   and o.y < c.y for o in cubes)

    for top in cubes:
        if top.colour == "purple" or top.h >= 0.6 * full or covered(top):
            continue
        for face in cubes:
            if face is top or face.colour != "purple" or face not in out or top not in out:
                continue
            aligned = abs(top.cx - face.cx) < 0.35 * max(top.w, face.w)
            touching = -0.5 * face.h <= face.y - top.bottom <= 6
            one_cube = face.bottom - top.y <= 1.3 * full
            if aligned and touching and one_cube:
                x0, y0 = min(top.x, face.x), top.y
                x1, y1 = max(top.x + top.w, face.x + face.w), max(top.bottom, face.bottom)
                out.remove(face)
                out[out.index(top)] = Cube(top.colour, x0, y0, x1 - x0, y1 - y0)
    return out


def orange_nearby(orange: np.ndarray, contour: np.ndarray, x: int, y: int, w: int, h: int, pad: int = 30) -> int:
    """Orange pixels around a candidate, not counting the candidate itself."""
    own = np.zeros_like(orange)
    cv2.drawContours(own, [contour], -1, 255, cv2.FILLED)
    y0, y1, x0, x1 = max(0, y - pad), y + h + pad, max(0, x - pad), x + w + pad
    around = cv2.bitwise_and(orange[y0:y1, x0:x1], cv2.bitwise_not(own[y0:y1, x0:x1]))
    return int(cv2.countNonZero(around))


def dedupe(cubes: list[Cube]) -> list[Cube]:
    """One cube can match two colours (e.g. dark blue also matching purple): keep the clearer colour."""
    def overlap(a: Cube, b: Cube) -> float:
        ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
        iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
        return ix * iy / (a.w * a.h)  # share of a covered by b

    keep: list[Cube] = []
    for c in sorted(cubes, key=lambda c: c.colour == "purple"):  # vivid colours before dark purple
        if all(overlap(c, k) < 0.6 for k in keep):  # drop c only if another colour covers most of it
            keep.append(c)
    return keep


def stacks(cubes: list[Cube]) -> list[list[Cube]]:
    """Group cubes into towers: a cube sits on another when it is right above it, touching."""
    below: dict[int, int] = {}
    full = max(c.h for c in cubes)  # height of a fully visible cube
    for i, a in enumerate(cubes):
        for j, b in enumerate(cubes):
            if i == j:
                continue
            aligned = abs(a.cx - b.cx) < 0.5 * max(a.w, b.w)
            touching = -0.5 * b.h <= b.y - a.bottom <= 12  # a's bottom edge meets b's top edge (perspective overlaps them)
            hidden = b.h < 0.8 * full  # a cube under another is partly hidden; one merely behind is not
            if aligned and touching and hidden and a.y < b.y:
                if i not in below or cubes[below[i]].y > b.y:
                    below[i] = j
    towers = []
    bases = [j for j in range(len(cubes)) if j not in below]
    for base in bases:
        tower, current = [cubes[base]], base
        while True:
            above = [i for i, j in below.items() if j == current]
            if not above:
                break
            current = above[0]
            tower.append(cubes[current])
        towers.append(tower)  # bottom first
    return towers


def where(c: Cube, width: int, height: int) -> str:
    side = "on the left" if c.cx < width / 3 else "on the right" if c.cx > 2 * width / 3 else "in the middle"
    depth = "at the back" if c.bottom < height * 0.45 else "at the front" if c.bottom > height * 0.75 else ""
    return f"{depth} {side}".strip() if depth else side


def describe(cubes: list[Cube], width: int = 640, height: int = 480) -> str:
    if not cubes:
        return "I can't see any cubes on the table."
    towers = stacks(cubes)
    number = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"]
    n = len(cubes)
    parts = [f"I can see {number[n] if n < len(number) else n} cube{'s' if n != 1 else ''}."]
    for t in towers:
        if len(t) > 1:
            names = " on ".join(c.colour for c in reversed(t))  # top first: "blue on orange on purple"
            parts.append(f"There is a tower of {len(t)}, {names}, {where(t[0], width, height)}.")
    single = [t[0] for t in towers if len(t) == 1]
    if single:
        bits = [f"{c.colour} {where(c, width, height)}" for c in sorted(single, key=lambda c: c.cx)]
        lead = "The other cubes are" if len(single) < n else "They are"
        if len(single) == 1:
            lead = "The other cube is" if n > 1 else "It is"
        parts.append(f"{lead} {', '.join(bits[:-1]) + ' and ' + bits[-1] if len(bits) > 1 else bits[0]}.")
    return " ".join(parts)


def annotate(bgr: np.ndarray, cubes: list[Cube]) -> np.ndarray:
    out = bgr.copy()
    for c in cubes:
        cv2.rectangle(out, (c.x, c.y), (c.x + c.w, c.y + c.h), (0, 0, 255), 2)
        cv2.putText(out, c.colour, (c.x, c.y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out


def front_camera() -> str | int:
    """The front camera from CAMERAS in .env. Never guesses: index 0 is often the laptop's own webcam."""
    cams = os.environ.get("CAMERAS", "")
    m = re.search(r"(?:front|top)\s*:\s*\{[^}]*index_or_path\s*:\s*([^,}\s]+)", cams)  # main camera: front or top
    if not m:
        raise RuntimeError("no front camera in CAMERAS (run through `just`, which loads .env)")
    value = m.group(1)
    if not value.isdigit() and not os.path.exists(value):
        raise RuntimeError(f"the front camera is not plugged in ({value})")
    return int(value) if value.isdigit() else value


def grab_frame(camera: str | int | None = None, warmup: int = 15) -> np.ndarray:
    cap = cv2.VideoCapture(front_camera() if camera is None else camera)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError("can't open the front camera (is a recording or the policy using it?)")
        frame = None
        for _ in range(warmup):  # let auto-exposure settle
            ok, f = cap.read()
            if ok:
                frame = f
            time.sleep(0.02)
        if frame is None:
            raise RuntimeError("the front camera gave no picture")
        return frame
    finally:
        cap.release()


def describe_image(bgr: np.ndarray, save: Path | None = HERE / "outputs" / "scene.png") -> str:
    bgr = normalise(bgr)
    cubes = detect(bgr)
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save), annotate(bgr, cubes))
    return describe(cubes, bgr.shape[1], bgr.shape[0])


def describe_live() -> str:
    try:
        return describe_image(grab_frame())
    except Exception as e:
        return f"Sorry, I can't see right now: {e}."


def speak(text: str) -> None:
    """Say the description with ElevenLabs (prints a note if no key is set)."""
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        print("(not spoken: ELEVENLABS_API_KEY is not set; run through `just`, which loads .env)")
        return
    from voice import DEFAULT_VOICE, Voice

    Voice(key, os.environ.get("ELEVENLABS_VOICE_ID", "").strip() or DEFAULT_VOICE, "default", None).say(text)


def main() -> None:
    quiet = "--quiet" in sys.argv
    images = [a for a in sys.argv[1:] if a != "--quiet"]
    if images:
        for path in images:
            bgr = cv2.imread(path)
            if bgr is None:
                print(f"{path}: can't read the image")
                continue
            out = HERE / "outputs" / f"scene_{Path(path).stem}.png"
            text = describe_image(bgr, out)
            print(f"{path}: {text}   (boxes: {out.relative_to(HERE)})")
            if not quiet:
                speak(text)
        return
    text = describe_live()
    print(text if text.startswith("Sorry") else f"{text}   (boxes: outputs/scene.png)")
    if not quiet and not text.startswith("Sorry"):
        speak(text)


if __name__ == "__main__":
    main()
