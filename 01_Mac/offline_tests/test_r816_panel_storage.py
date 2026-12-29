"""Panel persistence only. Every path, including legacy lookups, is temporary."""
import json
from pathlib import Path

import pytest

from r1_control import arrival, panel_files, protection


@pytest.fixture(autouse=True)
def panel_paths(tmp_path, monkeypatch):
    folder=tmp_path/"panel"
    monkeypatch.setattr(arrival,"FILE",folder/"arrival.json")
    monkeypatch.setattr(protection,"file",folder/"protection541.json")
    monkeypatch.setattr(protection,"jaw_speed_file",folder/"jaw-speeds551.json")
    monkeypatch.setattr(protection,"battery_force_file",folder/"battery-force.json")
    return folder


def save(**changes):
    return protection.save_panel(dict(mm=.8,deg=.9,path=2.,branch=2.5,**changes))


def backups(folder):
    return sorted(folder.glob("*.damaged.bak"))


def no_staging(folder):
    assert not list(folder.glob("*.tmp"))
    assert not list(folder.glob("*.rollback"))


def test_preview_of_first_launch_is_read_only(panel_paths):
    state=protection.inspect_panel()
    assert not state["panelRepairRequired"] and state["panelError"]==""
    assert (state["mm"],state["deg"])==(1.5,1.5)
    assert state["panel"]==protection.defaults
    state["panel"]["temp"]=0
    state["panelMaximum"]["temp"]=0
    assert protection.defaults["temp"]==protection.maximum["temp"]==70
    assert not panel_paths.exists()


def test_normal_save_retains_non_panel_values_and_only_updates_live_keys(panel_paths):
    panel_paths.mkdir()
    protection.file.write_text('{"temp":60,"area":150,"diff":66,"total":770,"close_mm":1,"speed":0.8}')
    protection.jaw_speed_file.write_bytes(b'{"percent":150}')
    protection.battery_force_file.write_bytes(b'{"percent":72}')
    original=protection.limits.copy()
    result=save(temp=64,j2=3.,speed=5.)
    assert result==arrival.load()==arrival.Tolerance(.8,.9)
    assert protection.limits==original|dict(path=2.,branch=2.5)
    assert protection.read_values(protection.file)==protection.defaults|dict(
        temp=64,j2=3.,area=150,diff=66,total=770,path=2.,branch=2.5)
    assert protection.jaw_speed_file.read_bytes()==b'{"percent":150}'
    assert protection.battery_force_file.read_bytes()==b'{"percent":72}'
    assert not backups(panel_paths)
    no_staging(panel_paths)


@pytest.mark.parametrize("bad",[b"{", b"null", b"[]", b"\xff\x00bad",
    b'{"position_mm":true,"rotation_deg":0.6}', b'{"position_mm":0.7}',
    b'{"position_mm":1e999,"rotation_deg":0.6}',
    b'{"position_mm":1.0,"rotation_deg":1.2,"wrong":1}'])
def test_bad_arrival_requires_explicit_action_and_byte_backup(panel_paths,bad):
    panel_paths.mkdir()
    arrival.FILE.write_bytes(bad)
    protection.file.write_text('{"temp":63}')
    limits=protection.limits.copy()
    state=protection.inspect_panel()
    assert state["panelRepairRequired"] and "arrival.json" in state["panelError"]
    assert state["panel"]["temp"]==63
    json.dumps(state,allow_nan=False)
    for choice in (False,None,1,"true"):
        with pytest.raises(ValueError):
            protection.save_panel(dict(mm=.6,deg=.75),repair=choice)
    assert protection.limits==limits and arrival.FILE.read_bytes()==bad
    assert not backups(panel_paths)
    protection.save_panel(dict(mm=.6,deg=.75),repair=True)
    assert [b.read_bytes() for b in backups(panel_paths)]==[bad]
    assert arrival.load()==arrival.Tolerance(.6,.75)
    assert protection.read_values(protection.file)["temp"]==63
    assert not protection.inspect_panel()["panelRepairRequired"]
    no_staging(panel_paths)


@pytest.mark.parametrize("name",["protection541.json","protection55.json","protection411.json","protection.json"])
@pytest.mark.parametrize("bad",[b"[", b"\x90", b'{"temp":100,"j2":4.1,"area":271}',
                                b'{"branch":NaN,"j2":4.1,"unknown":12}'])
def test_corrupt_current_or_legacy_panel(panel_paths,name,bad):
    panel_paths.mkdir()
    source=panel_paths/name
    source.write_bytes(bad)
    arrival.save(arrival.Tolerance(.45,.63))
    state=protection.inspect_panel()
    assert state["panelRepairRequired"] and name in state["panelError"]
    assert (state["mm"],state["deg"])==(.45,.63)
    assert state["panel"]["temp"]==70
    if b'"j2"' in bad:
        assert state["panel"]["j2"]==4.1
    with pytest.raises(ValueError):
        protection.read()
    with pytest.raises(ValueError):
        save()
    assert source.read_bytes()==bad and not backups(panel_paths)
    assert (source==protection.file)==protection.file.exists()
    protection.save_panel(dict(mm=.45,deg=.63,temp=61),repair=True)
    assert [b.read_bytes() for b in backups(panel_paths)]==[bad]
    if source!=protection.file:
        assert source.read_bytes()==bad
    assert protection.read_values(protection.file)==state["panel"]|dict(temp=61)
    assert not protection.inspect_panel()["panelRepairRequired"]
    no_staging(panel_paths)


def test_first_legacy_source_controls_migration_until_explicit_save(panel_paths):
    panel_paths.mkdir()
    (panel_paths/"protection.json").write_text("{")
    (panel_paths/"protection411.json").write_text('{"temp":61}')
    (panel_paths/"protection55.json").write_text('{"temp":65,"hover_mm":6,"speed":77}')
    state=protection.inspect_panel()
    assert not state["panelRepairRequired"]
    assert state["panel"]==protection.defaults|dict(temp=65)
    assert not protection.file.exists()
    save()
    assert protection.file.exists() and not backups(panel_paths)
    (panel_paths/"protection55.json").write_text("{")
    assert protection.inspect_panel()["panel"]["temp"]==65
    assert not protection.inspect_panel()["panelRepairRequired"]


def test_two_damaged_files_keep_distinct_backups_and_valid_values(panel_paths):
    panel_paths.mkdir()
    bad_a=b'{"position_mm":-1, "rotation_deg":0.8}'
    bad_b=b'{"grip":33, "path":0, "area":250}'
    for _ in range(2):
        arrival.FILE.write_bytes(bad_a)
        protection.file.write_bytes(bad_b)
        state=protection.inspect_panel()
        assert "arrival.json" in state["panelError"] and "protection541.json" in state["panelError"]
        assert state["deg"]==.8 and state["panel"]["grip"]==33
        protection.save_panel(dict(mm=1.2,deg=state["deg"],path=1.3),repair=True)
        assert protection.read_values(protection.file)["area"]==250
    assert sorted(p.read_bytes() for p in backups(panel_paths))==sorted([bad_a,bad_b]*2)
    no_staging(panel_paths)


@pytest.mark.parametrize("bad",[dict(mm=0),dict(deg=float("inf")),dict(mm=True),
    dict(temp=70.1),dict(wait=31),dict(track=1),dict(j2=False),dict(path=float("nan"))])
def test_invalid_application_never_creates_a_partial_save(panel_paths,bad):
    with pytest.raises(ValueError):
        protection.save_panel(dict(mm=.65,deg=1.)|bad,repair=True)
    assert not panel_paths.exists()


@pytest.mark.parametrize("fail_at",[1,2])
@pytest.mark.parametrize("old_arrival",[True,False])
@pytest.mark.parametrize("legacy",[True,False])
def test_replace_failure_restores_exact_originals(panel_paths,monkeypatch,fail_at,old_arrival,legacy):
    panel_paths.mkdir()
    if old_arrival:
        arrival.FILE.write_bytes(b'{ "position_mm" :0.7,"rotation_deg":1.3 }\n')
    old=panel_paths/"protection411.json" if legacy else protection.file
    old.write_bytes(b'{ "path" :1.25,"temp": 61 }\n')
    before={p.name:p.read_bytes() for p in panel_paths.iterdir()}
    limits=protection.limits.copy()
    actual=panel_files.os.replace
    calls=[]
    def fail(source,target):
        calls.append(Path(target))
        if len(calls)==fail_at:
            raise OSError("simulated install failure")
        return actual(source,target)
    monkeypatch.setattr(panel_files.os,"replace",fail)
    with pytest.raises(OSError,match="simulated install failure"):
        save(temp=62)
    assert calls[0]==arrival.FILE
    if fail_at==2:
        assert calls[1]==protection.file
    assert {p.name:p.read_bytes() for p in panel_paths.iterdir()}==before
    assert protection.limits==limits
    no_staging(panel_paths)


def test_failed_repair_of_both_preserves_damaged_sources(panel_paths,monkeypatch):
    panel_paths.mkdir()
    arrival.FILE.write_bytes(b'original arrival')
    protection.file.write_bytes(b'original panel')
    actual=panel_files.os.replace
    def fail(source,target):
        if Path(target)==protection.file:
            raise OSError("panel failed")
        return actual(source,target)
    monkeypatch.setattr(panel_files.os,"replace",fail)
    with pytest.raises(OSError,match="panel failed"):
        protection.save_panel(dict(mm=1.,deg=1.,temp=61),repair=True)
    assert arrival.FILE.read_bytes()==b'original arrival'
    assert protection.file.read_bytes()==b'original panel'
    assert sorted(p.read_bytes() for p in backups(panel_paths))==[b'original arrival',b'original panel']
    no_staging(panel_paths)


def test_concurrent_second_writer_does_not_get_overwritten(panel_paths,monkeypatch):
    save()
    before=arrival.FILE.read_bytes()
    actual=panel_files.os.replace
    def race(source,target):
        actual(source,target)
        if Path(target)==arrival.FILE:
            protection.file.write_bytes(b'{"temp":58}')
    monkeypatch.setattr(panel_files.os,"replace",race)
    with pytest.raises(OSError,match="其他程序修改"):
        protection.save_panel(dict(mm=.1,deg=2.,temp=65))
    assert arrival.FILE.read_bytes()==before
    assert protection.file.read_bytes()==b'{"temp":58}'
    no_staging(panel_paths)


def test_unreadable_file_cannot_be_replaced_by_defaults(panel_paths):
    panel_paths.mkdir()
    arrival.FILE.mkdir()
    state=protection.inspect_panel()
    assert state["panelRepairRequired"] and "无法读取" in state["panelError"]
    with pytest.raises(OSError,match="无法备份"):
        protection.save_panel(dict(mm=1.,deg=1.),repair=True)
    assert arrival.FILE.is_dir() and not protection.file.exists()
    assert not backups(panel_paths)


@pytest.mark.parametrize("failure",[1,2,3,4,5,6])
def test_io_failure_while_staging_or_backing_up_never_replaces_targets(panel_paths,monkeypatch,failure):
    panel_paths.mkdir()
    arrival.FILE.write_bytes(b"invalid TCP")
    protection.file.write_bytes(b"invalid limits")
    calls=[]
    def fail(fd):
        calls.append(fd)
        if len(calls)==failure:
            raise OSError("simulated fsync failure")
    monkeypatch.setattr(panel_files.os,"fsync",fail)
    with pytest.raises(OSError,match="simulated fsync failure"):
        protection.save_panel(dict(mm=.6,deg=.9,temp=61),repair=True)
    assert arrival.FILE.read_bytes()==b"invalid TCP"
    assert protection.file.read_bytes()==b"invalid limits"
    assert all(p.read_bytes() in (b"invalid TCP",b"invalid limits") for p in backups(panel_paths))
    no_staging(panel_paths)


def test_failed_rollback_keeps_exact_original_for_recovery(panel_paths,monkeypatch):
    save()
    original=arrival.FILE.read_bytes()
    actual=panel_files.os.replace
    calls=[]
    def fail(source,target):
        calls.append(Path(target))
        if len(calls)>1:
            raise OSError("simulated unavailable disk")
        return actual(source,target)
    monkeypatch.setattr(panel_files.os,"replace",fail)
    with pytest.raises(OSError,match="回滚未完成") as raised:
        protection.save_panel(dict(mm=.25,deg=.4,temp=65))
    saved=list(panel_paths.glob("arrival.json.*.rollback"))
    assert len(saved)==1 and saved[0].read_bytes()==original
    assert saved[0].name in str(raised.value)
    assert not list(panel_paths.glob("*.tmp"))
