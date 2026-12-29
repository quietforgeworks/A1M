"""A1M module and scheduling contracts, no cameras or motors."""

from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace as NS
import json
import threading
import time
import base64
import numpy as np
import pytest
from r1_control.usbc.modules import settings, assembly, workflow, preview
from r1_control.usbc import grip_pose as grip
from r1_control.usbc.geometry_usb import profile
from r1_control.usbc.cartesian import Replan


@pytest.fixture
def configs(tmp_path):
    for k, v in asdict(settings.Settings()).items():
        (tmp_path / (k + ".json")).write_text(json.dumps(v))
    return tmp_path


def test_schema_and_defaults(configs):
    assert json.loads((settings.ROOT / "schema.json").read_text()) == settings.schema()
    assert settings.load(configs) == settings.Settings()
    settings.load()


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        "null",
        '{"feed_limit":6,"insert_limit":6}',
        '{"feed_limit":NaN,"insert_limit":6}',
        '{"feed_limit":true,"insert_limit":6}',
        '{"feed_limit":3,"feed_limit":4,"insert_limit":6}',
        '{"feed_limit":3,"insert_limit":5,"extra":true}',
        "[]",
    ],
)
def test_reject_bad_config(configs, bad):
    (configs / "motion.json").write_text(bad)
    with pytest.raises(ValueError, match="motion.json"):
        settings.load(configs)


def test_limit_and_snapshot(configs):
    base = assembly.Assembly(settings.load(configs))
    (configs / "motion.json").write_text('{"feed_limit":1,"insert_limit":4}')
    limited = assembly.Assembly(settings.load(configs))
    assert base.request({"feed": 3})[0] == 3
    speed, options = limited.request({"feed": 3})
    assert (speed, options.insert_cap_mm_s) == (1, 4)
    assert limited.request({"feed": 0.3})[0] == 0.3
    assert limited.settings.position == base.settings.position
    with pytest.raises(ValueError):
        limited.request({"feed": 8})


def test_swap_one_component():
    custom = replace(assembly.DEFAULT, workflow=NS(run=lambda job, cfg: (job, cfg)))
    assert custom.run(42) == (42, settings.Workflow())
    assert custom.position is assembly.DEFAULT.position


def test_actual_settings():
    a = assembly.Assembly(
        settings.Settings(vision=settings.Vision(False, 21), position=settings.Position(5, 2.5, 95))
    )
    t = a.tracker()
    try:
        assert t._worker is None and t.wrist_track.radius == 21
    finally:
        t.close()
    fit = a.position.create(profile(), a.settings.position)
    assert fit.views.maxlen == 5 and fit.max_rms_px == 2.5
    sensor = a.servo()
    sensor.observe(NS(wrist=NS(ns=1)), None, None, None, None, {}, 1000000000, free=True)
    assert sensor.fresh_ms == 95
    sensor.reading = NS(stamp_ns=500, steerable=(True, True))
    assert sensor.steer(1, 1, 500, 96_000_500) == (1, 1) and sensor.used == 0


@pytest.mark.parametrize(
    "finish,occupied,engaged,target,expected",
    [
        (True, True, True, None, "FINISH"),
        (False, True, True, None, "EXTRACT"),
        (False, False, True, None, "LOCATE"),
        (False, False, False, 1, "REFINE"),
    ],
)
def test_order(finish, occupied, engaged, target, expected):
    assert (
        workflow.stage(NS(finishing=finish, occupied=occupied, engaged=engaged, target=target)).name
        == expected
    )


def test_stop_on_replan_preserves_cleanup():
    def fail():
        raise Replan("mock")

    noop = lambda *a, **kw: None
    job = NS(
        clock=time,
        tr=NS(prediction=1),
        arm=NS(poll=noop),
        io=NS(lease=nullcontext),
        watch=noop,
        occupied=True,
        status=noop,
        force_percent=100,
        force_scale=1,
        d=NS(arm=NS(set_gripper_force=lambda f: dict(gripper={}))),
        log=noop,
        single_stroke=False,
        prepare=noop,
        check_approach_time=noop,
        finishing=False,
        engaged=False,
        target=None,
        locate=fail,
    )
    with pytest.raises(workflow.TerminalReview, match="mock"):
        workflow.run(job, settings.Workflow(stop_on_replan=True))
    assert job.tr.prediction is None and not job.tr.occupied


def test_parallel_packet_and_untrusted_caption():
    barrier = threading.Barrier(2)

    def jpeg(x):
        barrier.wait(timeout=2)
        return x

    data = dict(scene=b"global", wrist=b"hand", note='换行\n"中文"')
    with preview.pool() as pool:
        preview.compress(data, pool, jpeg)
    obj = json.loads(preview.packet(data))
    assert base64.b64decode(obj["scene"]) == b"global"
    assert base64.b64decode(obj["wrist"]) == b"hand"
    assert obj["note"] == data["note"]
    assert json.loads(preview.packet({"scene": 'a"b'}))["scene"] == 'a"b'
    with pytest.raises(ValueError):
        preview.packet({"value": float("nan")})


def test_rejection_preserves_valid_candidates():
    if not hasattr(grip, "_possible_pads"):
        assert grip._jaw_edges(np.full((340, 280), 165, dtype=np.float32)) is None
        return
    rng = np.random.default_rng(115)
    for _ in range(100):
        tile = rng.uniform(20, 255, (340, 280)).astype("f")
        tile[: rng.integers(140, 250), :] = rng.uniform(16, 72)
        if not grip._possible_pads(tile):
            assert grip._finger_corners(tile, grip._JX, grip._JCOL, False) is None
            for tilted in (False, True):
                assert (
                    grip._finger_corners(
                        tile, grip._JX_FINE, grip._JCOL_FINE, True, perspective=tilted
                    )
                    is None
                )


def test_actual_providers_and_owners():
    import ast
    from pathlib import Path
    from importlib import import_module
    from r1_control.usbc import registry, VERSIONS

    owners = {module: owner for owner, group in registry.OWNERS.items() for module in group}
    for owner, version in VERSIONS.items():
        path = registry.location(owner, version)
        api = import_module("r1_control.usbc.modules." + owner)
        assert Path(api.__file__).parent == path / "api"
        for unit in registry.OWNERS[owner]:
            impl = import_module("r1_control.usbc." + unit)
            assert Path(impl.__file__).parent == path
        for file in path.rglob("*.py"):
            tree = ast.parse(file.read_text())
            for stmt in ast.walk(tree):
                if isinstance(stmt, ast.ImportFrom):
                    tokens = (stmt.module or "").split(".")
                    tokens += [a.name for a in stmt.names] if not stmt.module else []
                elif isinstance(stmt, ast.Import):
                    tokens = [part for a in stmt.names for part in a.name.split(".")]
                else:
                    continue
                assert not [t for t in tokens if t in owners and owners[t] != owner], (
                    file,
                    stmt.lineno,
                )
            if owner in ("vision", "position"):
                calls = {s.attr for s in ast.walk(tree) if isinstance(s, ast.Attribute)}
                assert calls.isdisjoint(
                    {"set_gripper_opening", "set_gripper_force", "enable_native", "go", "connect"}
                )


def test_invalid_version_rejected():
    from r1_control.usbc import registry, VERSIONS

    for v in ("../../A1", "latest", None, "1.0", "1.0.0/"):
        with pytest.raises(ValueError):
            registry.validate(dict(VERSIONS, vision=v))
    with pytest.raises(ValueError):
        registry.validate(dict(VERSIONS, extra="1.0.0"))
