import math
import time


def as_minutes(seconds):
    minutes = math.floor(seconds / 60)
    seconds -= minutes * 60
    return f"{minutes}m {seconds:.0f}s"


def timeSince(since, percent):
    elapsed = time.time() - since
    remaining = elapsed / percent - elapsed
    return f"{as_minutes(elapsed)} (remain {as_minutes(remaining)})"
