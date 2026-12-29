"""Translate operator requests to bounded A1 motion. Never own a second writer."""

from dataclasses import replace
from ...legacy_local_transport import InProcessArm
from ..cartesian import Cartesian
from ..preferences import run_settings


def request(command, limits):
    speed, options = run_settings(command)
    return min(speed, limits.feed_limit), replace(
        options, insert_cap_mm_s=min(options.insert_cap_mm_s, limits.insert_limit)
    )


def create(desktop, geometry, feed, log, limits):
    io = InProcessArm(desktop.arm)
    return Cartesian(io, desktop.op, desktop.cancel, geometry, min(feed, limits.feed_limit), log)
