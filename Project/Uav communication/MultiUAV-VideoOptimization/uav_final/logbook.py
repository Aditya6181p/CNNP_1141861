"""Prints every step and stores it in logs.txt: issues, causes, fixes, actions, results, successes and failures."""
import sys
import time
from datetime import datetime

from settings import ROOT

PATH = ROOT / "logs.txt"
T0 = time.time()


def log(kind: str, text: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [{time.time() - T0:7.1f} s] {kind:<8} {text}"
    print(line, flush=True)
    with open(PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(number: int, title: str) -> None:
    bar = "=" * 100
    for s in ("", bar, f"STEP {number}: {title}", bar):
        print(s, flush=True)
        with open(PATH, "a", encoding="utf-8") as f:
            f.write(s + "\n")


def issue(text): log("ISSUE", text)
def cause(text): log("CAUSE", text)
def fix(text): log("FIX", text)
def action(text): log("ACTION", text)
def result(text): log("RESULT", text)
def note(text): log("NOTE", text)


def check(name: str, ok: bool, detail: str = "") -> bool:
    log("SUCCESS" if ok else "FAILED", name + (f": {detail}" if detail else ""))
    return bool(ok)


def table(df, title: str = "") -> None:
    text = (title + "\n" if title else "") + df.to_string()
    for line in text.splitlines():
        log("TABLE", line)


def crash(kind, value, tb):
    import traceback
    log("FAILED", f"program stopped: {kind.__name__}: {value}")
    with open(PATH, "a", encoding="utf-8") as f:
        f.write("".join(traceback.format_exception(kind, value, tb)))
    sys.__excepthook__(kind, value, tb)


sys.excepthook = crash
