
import contextlib
import shutil
import sys
import threading
import time




from lib.config import HEARTBEAT_S

T0 = time.time()
STATE = {"last_out": time.time(), "inline": False, "activity": "", "since": 0.0, "n_out": 0}
_TTY = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def elapsed():
    s = int(time.time() - T0)
    return f"{s // 60:02d}:{s % 60:02d}"


def _close_inline():
    if STATE["inline"]:
        sys.stdout.write("\r\033[K")
        STATE["inline"] = False


def echo(*args, **kwargs):
    """print() that first clears the in-place progress line, if any."""
    _close_inline()
    print(*args, **kwargs)
    sys.stdout.flush()
    STATE["last_out"] = time.time()
    STATE["n_out"] += 1


def log(msg, indent=0):
    echo(f"[{elapsed()}] {'  ' * indent}{msg}")


def inline(msg):
    """Line updated in place (only on an interactive terminal)."""
    if _TTY:
        sys.stdout.write("\r\033[K" + msg[:shutil.get_terminal_size((120, 20)).columns - 1])
        sys.stdout.flush()
        STATE["inline"] = True
    STATE["last_out"] = time.time()


def is_tty():
    return _TTY


def set_activity(text):
    """Describe what is being done now (used by the heartbeat message)."""
    STATE["activity"], STATE["since"] = text, time.time()


@contextlib.contextmanager
def step(msg, indent=1):
    """
    with step("Searching the sample") as st:
        ...
        st["result"] = "found"
    """
    log(f"{msg}...", indent)
    n_start = STATE["n_out"]
    prev = (STATE["activity"], STATE["since"])
    STATE["activity"], STATE["since"] = msg, time.time()
    t0, info = time.time(), {"result": ""}
    try:
        yield info
    except Exception:
        log(f"FAILED: {msg} ({time.time() - t0:.1f} s)", indent)
        raise
    finally:
        STATE["activity"], STATE["since"] = prev
    dt = time.time() - t0
    res = info["result"]
    if STATE["n_out"] == n_start:          # nothing else printed meanwhile: short line
        log(f"  -> OK{', ' + res if res else ''} ({dt:.1f} s)", indent)
    else:                                  # other messages in between: repeat what this was
        log(f"OK {msg}{': ' + res if res else ''} ({dt:.1f} s)", indent)


def _heartbeat():
    while True:
        time.sleep(1.0)
        act = STATE["activity"]
        if act and time.time() - STATE["last_out"] > HEARTBEAT_S:
            log(f"... still working on: {act} (for {time.time() - STATE['since']:.0f} s). "
                f"Not stuck, still processing.")


def start_heartbeat():
    threading.Thread(target=_heartbeat, daemon=True).start()


def bar(fraction, width=24):
    n = int(round(max(0.0, min(1.0, fraction)) * width))
    return "#" * n + "-" * (width - n)


def format_duration(seconds):
    """12.3 s / 2 min 05 s / 1 h 02 min 05 s"""
    if seconds < 60:
        return f"{seconds:.1f} s"
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min {s:02d} s" if h else f"{m} min {s:02d} s"
