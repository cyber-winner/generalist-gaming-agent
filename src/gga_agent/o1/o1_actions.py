"""The generic action library for the two-tier agent, and the input state that plays it.

Nothing here knows a game. An option is one line of a small fixed grammar:

    wait                       let go of every key and button
    hold K | hold K1+K2        keep these keys down (the mouse stays as it is)
    tap K                      press K once (keys already held stay held)
    aim T                      move the pointer to T, no button (the keys stay as they are)
    fire T                     pointer at T with the left button held (the keys stay as they are)
    click T                    one left click at T
    toward C | away C          move toward / away from the nearest thing of colour C, with the direction
                               keys the controls name (code finds the colour and the player in the frame)

    T is a region (top-left, top, top-right, left, center, right, bottom-left, bottom, bottom-right),
    a position "X%,Y%" (across, down), or a salient target found in the frame by code:
    salient-near (the rare-colour blob nearest the screen centre) or salient-big (the largest one).
    C is a colour name from o1_perception.COLOURS.

Keys and mouse are two channels: a key option does not release the mouse and a mouse option does
not release the keys. That lets a picker that returns one option per step fly and fire at once.
The 255 options of the host's Drex Max starter are also built here, with the starter's own
labels and the starter's own actions, for the full-action-set arms.
"""
import re
from dataclasses import dataclass, field

from gga.protocol import Action, normalize_key, valid_key
try:
    from .o1_perception import COLOURS, PLAYER_HOLE, direction_keys
except ImportError:
    from o1_perception import COLOURS, PLAYER_HOLE, direction_keys

MAX_OPTIONS = 16
REGIONS = {
    "top-left": (1 / 6, 1 / 6), "top": (1 / 2, 1 / 6), "top-right": (5 / 6, 1 / 6),
    "left": (1 / 6, 1 / 2), "center": (1 / 2, 1 / 2), "right": (5 / 6, 1 / 2),
    "bottom-left": (1 / 6, 5 / 6), "bottom": (1 / 2, 5 / 6), "bottom-right": (5 / 6, 5 / 6),
}
SALIENT = ("salient-near", "salient-big")
MOUSE_KINDS = ("aim", "fire", "click")

@dataclass(frozen=True)
class Option:
    label: str                 # the grammar line; this is what a picker sees
    kind: str                  # wait | hold | tap | aim | fire | click | toward | away | starter_hold | starter_click
    keys: tuple = ()
    target: object = None      # (x_frac, y_frac), a SALIENT name, or a colour name for toward / away
    note: str = ""             # the orchestrator's few words on what the option is for


@dataclass
class Plan:
    goal: str
    options: list
    source: str                       # which orchestrator wrote it, or "default" / "fixed"
    latency_s: float = 0.0
    raw: str = ""
    rejected: list = field(default_factory=list)   # reply lines that are not in the library
    screen: str = ""                  # the text the orchestrator read on the screen
    phase: str = ""                   # menu | playing | gameover | "" (not said)
    player: str = ""                  # the player's colour, "" when unknown
    targets: dict = field(default_factory=dict)    # colour -> follow | take | avoid


def parse_option(line):
    """One grammar line -> Option, or None when the line is not in the library."""
    text = line.strip().strip("-*•`'\" \t")
    text = re.sub(r"^\d+[.)]\s*", "", text)
    note = ""
    if "|" in text:
        text, note = (part.strip() for part in text.split("|", 1))
    words = text.split(None, 1)
    if not words:
        return None
    kind = words[0].lower().rstrip(":")
    kind = {"press": "tap", "move": "toward", "avoid": "away", "shoot": "fire"}.get(kind, kind)
    rest = words[1].strip() if len(words) > 1 else ""
    if kind == "wait" and not rest:
        return Option("wait", "wait", note=note[:80])
    if kind in ("hold", "tap"):
        keys = [normalize_key(k) for k in re.split(r"\s*\+\s*|\s+and\s+|\s*,\s*", rest) if k.strip()]
        if not keys or len(keys) > (1 if kind == "tap" else 3) or not all(valid_key(k) for k in keys):
            return None
        if len(set(keys)) != len(keys):
            return None
        return Option(f"{kind} {'+'.join(keys)}", kind, keys=tuple(keys), note=note[:80])
    if kind in ("toward", "away"):
        colour = rest.lower().replace("the ", "").strip()
        colour = {"gray": "white", "grey": "white", "violet": "purple", "magenta": "pink"}.get(colour, colour)
        return Option(f"{kind} {colour}", kind, target=colour, note=note[:80]) if colour in COLOURS else None
    if kind in MOUSE_KINDS:
        target = rest.lower().replace(" ", "")
        if target in ("centre", "middle"):
            target = "center"
        if target in REGIONS or target in SALIENT:
            return Option(f"{kind} {target}", kind, target=REGIONS.get(target, target), note=note[:80])
        match = re.fullmatch(r"(\d{1,3})%?,(\d{1,3})%?", target)
        if match:
            x, y = (min(max(int(v), 2), 98) for v in match.groups())
            return Option(f"{kind} {x}%,{y}%", kind, target=(x / 100, y / 100), note=note[:80])
    return None


def parse_options(lines):
    """Grammar lines -> at most MAX_OPTIONS distinct options, in the order given."""
    seen, out = set(), []
    for line in lines:
        option = parse_option(line)
        if option and option.label not in seen:
            seen.add(option.label)
            out.append(option)
        if len(out) == MAX_OPTIONS:
            break
    return out


# ---- the first list, before the orchestrator has answered: read from the controls text ----

_KEY_WORDS = {
    "space": ["Space"], "spacebar": ["Space"], "enter": ["Enter"], "return": ["Enter"],
    "shift": ["Shift"], "escape": ["Escape"], "tab": ["Tab"], "ctrl": ["Control"], "control": ["Control"],
}
_DIRECTION_SETS = {"arrow": ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"], "wasd": ["a", "d", "w", "s"]}


def default_options(controls):
    """The fallback option list, from the controls text alone (no model, no screenshot)."""
    text = controls or ""
    low = text.lower()
    start, moves, mouse = [], [], []
    for word, keys in _KEY_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            start += [f"tap {k}" for k in keys]
    if "any key" in low and "tap Space" not in start:
        start.append("tap Space")
    # single keys named in capitals: "press R", "Q, W, E or R"
    for letter in re.findall(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])", text):
        if letter not in "AI" or re.search(rf"\b(press|key)\s+{letter}\b", text):
            start.append(f"tap {letter.lower()}")
    direction_sets = [keys for word, keys in _DIRECTION_SETS.items() if word in low]
    if "arrow" in low and "wasd" in low:
        direction_sets = direction_sets[:1]              # the brief offers either set: one is enough
    for keys in direction_sets:
        moves += [f"hold {k}" for k in keys]
    has_mouse = bool(re.search(r"\b(click|mouse|pointer|hover|drag|cursor)", low))
    if has_mouse:
        mouse += ["click salient-big", "click center"]
        if re.search(r"\b(aim|fire|shoot|hold the left)", low):
            mouse += ["fire salient-near", "fire left", "fire right", "fire top", "fire bottom"]
        else:
            mouse += ["click salient-near", "click left", "click right", "click top", "click bottom"]
    lines = start[:4] + moves + mouse + start[4:] + ["wait"]
    if len(parse_options(lines)) < 3:                    # a brief that names nothing we recognise
        lines = ["tap Space", "tap Enter", "click center", "hold ArrowLeft", "hold ArrowRight",
                 "hold ArrowUp", "hold ArrowDown", "wait"]
    options = parse_options(lines)
    if options[-1].kind != "wait":                       # the cap must not cut the release option
        options[-1] = Option("wait", "wait")
    return options


def movement_keys(controls):
    """(left, right, up, down) as the controls name them: WASD only when arrow keys are not offered."""
    low = (controls or "").lower()
    if "wasd" in low and "arrow" not in low:
        return ("a", "d", "w", "s")
    return ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


# Where a start button usually is: the centre column, swept from the top down, then the columns beside it.
# Top down, because a menu lists its main button first. Measured on a multi-button title (PLAY, SETTINGS,
# CREDITS): a click at the largest salient blob opened CREDITS; a sweep from the top reaches PLAY first.
START_CLICK_GRID = [(x, y) for x in (50, 30, 70) for y in range(20, 93, 6)]


def start_candidates(controls):
    """Inputs that may start or restart a game, from the controls text alone, most likely first.

    Keys the text ties to starting come first. Clicks follow when the text says to click: a sweep
    down the middle of the screen, from the top (a start button's place is not in the text; the
    orchestrator's reading of the screen replaces this guess when it arrives).
    """
    text = controls or ""
    lines = []
    for sentence in re.split(r"(?<=[.;])\s+", text):
        low = sentence.lower()
        if not re.search(r"\b(start|begin|play|restart|again|continue)", low):
            continue
        for word, keys in _KEY_WORDS.items():
            if re.search(rf"\b{word}\b", low):
                lines += [f"tap {k}" for k in keys]
        if "any key" in low:
            lines.append("tap Space")
        for letter in re.findall(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])", sentence):
            lines.append(f"tap {letter.lower()}")
        if "click" in low:
            lines += [f"click {x}%,{y}%" for x, y in START_CLICK_GRID]
    if not lines:
        # Hold-mouse-to-play games without a start/click cue (e.g. hold button to grow/release)
        # must not receive blind 100ms click-grid probes that immediately trigger tiny failing actions.
        hold_mouse_only = (
            bool(re.search(r"\b(hold|press and hold)\b[^.;\n]*\b(mouse|button|touch)\b", text, re.I))
            and not re.search(r"\bclick\b", text, re.I)
        )
        if hold_mouse_only:
            lines = ["tap Space", "tap Enter"]
        else:
            lines = ["tap Space", "tap Enter"] + [f"click {x}%,{y}%" for x, y in START_CLICK_GRID[:13]]
    seen, out = set(), []
    for line in lines:
        option = parse_option(line)
        if option and option.label not in seen:
            seen.add(option.label)
            out.append(option)
    return out


# ---- the host starter's 255 options, with its labels and its actions ----

STARTER_KEYS = [['Space'], ['Enter'], ['ArrowLeft'], ['ArrowRight'], ['ArrowUp'], ['ArrowDown'], ['w'], ['a'], ['s'],
                ['d'], ['Shift'], ['Control'], ['Escape'], ['Tab'], ['Backspace'],
                *[[k] for k in 'bcefghijklmnopqrtuvxyz0123456789'],
                *[[v, h] for v in ['ArrowUp', 'ArrowDown'] for h in ['ArrowLeft', 'ArrowRight']],
                *[[v, h] for v in 'ws' for h in 'ad'], *[[k, 'Space'] for k in ['ArrowLeft', 'ArrowRight', 'a', 'd']]]
STARTER_GRID = 15, 13


def starter_options():
    cells = [((c + 0.5) / STARTER_GRID[0], (r + 0.5) / STARTER_GRID[1])
             for r in range(STARTER_GRID[1]) for c in range(STARTER_GRID[0])]
    options = [Option("wait", "wait")]
    options += [Option("hold " + " and ".join(keys), "starter_hold", keys=tuple(keys)) for keys in STARTER_KEYS]
    options += [Option(f"click {x:.0%} {y:.0%}", "starter_click", target=(x, y)) for x, y in cells]
    assert len(options) == 255
    return options


# ---- playing an option ----

class InputState:
    """What the agent holds: keys, mouse buttons and the pointer. One option changes one channel."""

    def __init__(self):
        self.keys, self.buttons, self.pointer = [], [], None

    def _step(self, width, height, duration_ms, keys=None, buttons=None):
        step = {"keys": list(self.keys if keys is None else keys),
                "buttons": list(self.buttons if buttons is None else buttons), "duration_ms": duration_ms}
        if self.pointer is not None:
            step["x"] = round(self.pointer[0] * (width - 1))
            step["y"] = round(self.pointer[1] * (height - 1))
        return step

    def play(self, option, width, height, scene, world):
        """The harness Action for this option.

        scene is the current frame's o1_perception.Scene. world is what the agent knows of the game:
        {"keys4": (left, right, up, down), "player": colour or None, "player_at": (x, y) or None}.
        """
        kind = option.kind
        if kind == "wait":
            self.keys, self.buttons = [], []
            return Action("wait", {"duration_ms": 1, "release_inputs": True})
        if kind == "starter_hold":      # the starter: let go of everything for a frame, then hold these
            self.keys, self.buttons = list(option.keys), []
            return Action("sequence", {"steps": [{"keys": [], "duration_ms": 50},
                                                 {"keys": list(option.keys), "duration_ms": 0}]})
        if kind == "starter_click":
            x, y = option.target
            return Action("click", {"x": round(x * (width - 1)), "y": round(y * (height - 1))})
        if kind == "hold":
            self.keys = list(option.keys)
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind in ("toward", "away"):  # the colour is found now, in this frame; not on screen: keep the keys
            found = scene.nearest(option.target, world["player_at"] or (0.5, 0.5),
                                  PLAYER_HOLE if option.target == world["player"] else 0.0)
            if found is not None:
                sign = 1 if kind == "toward" else -1
                dx, dy = sign * found[1] * width, sign * found[2] * height      # in pixels: cells are not square
                scale = max(width, height)
                if kind == "away":      # always move: the distance does not matter, only the direction
                    scale = ((dx * dx + dy * dy) ** 0.5) or 1.0
                    dx = dx or (scale if dy == 0 else 0.0)
                self.keys = direction_keys(dx / scale, dy / scale, world["keys4"])
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "tap":
            key = option.keys[0]
            others = [k for k in self.keys if k != key]
            steps = [self._step(width, height, 100, keys=others + [key])]
            if key in self.keys:        # already down: let go first, so the game sees a new press
                steps.insert(0, self._step(width, height, 50, keys=others))
            self.keys = others
            return Action("sequence", {"steps": steps + [self._step(width, height, 0)]})
        # the mouse channel
        target = option.target
        if isinstance(target, str):
            target = scene.salient().get(target)
        if target is not None:
            self.pointer = (min(max(target[0], 0.0), 1.0), min(max(target[1], 0.0), 1.0))
        elif self.pointer is None:      # a salient option with nothing salient and no pointer yet
            self.pointer = (0.5, 0.5)
        if kind == "aim":
            self.buttons = []
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "fire":
            self.buttons = ["left"]
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "click":
            self.buttons = []
            return Action("sequence", {"steps": [self._step(width, height, 50),
                                                 self._step(width, height, 100, buttons=["left"]),
                                                 self._step(width, height, 0)]})
        raise ValueError(f"unknown option kind {kind!r}")



