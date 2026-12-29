"""Camera lifetime. Snapshot is the sole published result of a camera pair."""

from ..tracking import Tracker


def create(options, *, factory=None):
    build = Tracker if factory is None else factory
    return build(parallel=options.parallel, wrist_radius_px=options.wrist_radius_px)
