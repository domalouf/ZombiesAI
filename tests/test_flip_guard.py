"""FlipGuard (demos/x11_capture.py): the 1x1 window that stops XWayland flipping the game past its X pixmap.

Whether it works is a fact about XWayland and only the live game can show it (2026-11-29: 83-87% of reads
stale in Nacht without it, 0% with it). What is tested here is the bookkeeping, against a fake Xlib.
"""

from zombiesai.demos import x11_capture
from zombiesai.demos.x11_capture import FlipGuard


class FakeXlib:
    def __init__(self, fail: bool = False):
        self.calls: list[tuple] = []
        self.fail = fail

    def create_simple_window(self, display, parent, x, y, width, height, border, border_pixel, background):
        self.calls.append(("create", parent, x, y, width, height))
        return 0x99

    def set_background_pixmap(self, display, window, pixmap):
        self.calls.append(("background", window, pixmap))

    def map_raised(self, display, window):
        self.calls.append(("map_raised", window))
        if self.fail:
            x11_capture._errors.append("BadWindow on request 1.0 for resource 0x42")

    def raise_window(self, display, window):
        self.calls.append(("raise", window))

    def move_window(self, display, window, x, y):
        self.calls.append(("move", window, x, y))

    def flush(self, display):
        pass

    def sync(self, display, discard):
        pass


def test_the_guard_is_one_unpainted_pixel_in_the_top_right_corner():
    x = FakeXlib()
    guard = FlipGuard(x, None, 0x42, 2560)
    assert guard.window == 0x99 and guard.error is None
    assert ("create", 0x42, 2559, 0, 1, 1) in x.calls
    assert ("background", 0x99, 0) in x.calls  # None: X never paints over the game's pixel
    assert ("map_raised", 0x99) in x.calls
    assert guard.describe() == {"window": "0x99"}


def test_the_guard_is_raised_again_once_a_second_not_every_grab():
    x = FakeXlib()
    guard = FlipGuard(x, None, 0x42, 2560)
    for _ in range(FlipGuard.RAISE_EVERY * 3):
        guard.tick()
    assert sum(call[0] == "raise" for call in x.calls) == 3


def test_the_guard_follows_a_resized_window_into_its_new_corner():
    x = FakeXlib()
    guard = FlipGuard(x, None, 0x42, 1261)
    guard.follow(2560)
    assert ("move", 0x99, 2559, 0) in x.calls


def test_a_guard_that_cannot_be_made_leaves_the_capture_working():
    x = FakeXlib(fail=True)
    guard = FlipGuard(x, None, 0x42, 2560)
    assert guard.window is None and "BadWindow" in guard.error
    guard.tick(), guard.follow(100)  # no window to raise or move: nothing happens, nothing raises
    assert not any(call[0] in ("raise", "move") for call in x.calls)
    assert guard.describe()["window"] is None
