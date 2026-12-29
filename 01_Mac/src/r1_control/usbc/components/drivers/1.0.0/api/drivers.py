"""The controller choice and speed limits are frozen until disconnect."""

from dataclasses import replace
from ..controller_bank import ADAPTERS, bind as bind, read_profile


def selections():
    return tuple(ADAPTERS)


def request(session, speed, options):
    return min(speed, session.feed_limit), replace(
        options, insert_cap_mm_s=min(options.insert_cap_mm_s, session.insert_limit)
    )


def compare(arm, name, candidate):
    driver = ADAPTERS[name]
    params, digest = read_profile(name, candidate)
    base = driver.reference(arm)
    return dict(
        driver=name,
        profile=candidate,
        sha256=digest,
        offline=True,
        changed=[k for k in base if params[k] != base[k]],
        reference=driver.offline(arm, base),
        candidate=driver.offline(arm, params),
    )


def construct(session, config, factory, *, mock):
    return ADAPTERS[session.name].construct(config, factory, mock=mock)
