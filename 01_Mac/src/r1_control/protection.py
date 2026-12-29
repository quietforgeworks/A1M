from pathlib import Path
import json,math
from . import panel_files

ARM_SPEED_LIMIT_RAD_S=1.5
BATTERY_HOLD_FORCE=.375
BATTERY_FORCE_MIN=.25
BATTERY_FORCE_MAX=1.
BATTERY_CLOSE_OPENING=.1415
PAPER_JAW_OPENING=.56
PAPER_RELEASE_CLEAR_OPENING=.38
PAPER_JAW_FREE_SPEED_RAD_S=3.2
file=Path.home()/"Library/Application Support/R1-7A/protection.json"
file=file.with_name("protection541.json")
jaw_speed_file=file.with_name("jaw-speeds551.json")
battery_force_file=file.with_name("battery-force.json")
defaults=dict(path=1.5,speed=ARM_SPEED_LIMIT_RAD_S,temp=70,j2=2.,tracking=1.95,roll=2.95,branch=1.5,still=.055,grip=58,diff=50,area=135,total=650,wait=4.,hover_mm=10.)
maximum=dict(defaults,path=3.,branch=5.,j2=5.,tracking=2.95,still=.1,diff=100,area=600,total=3000,wait=30.,hover_mm=12.)
limits=defaults.copy()
def _valid_limit(key,value):
    return (key in maximum and type(value) in (float,int)
            and 0<value<=maximum[key])


def _source(path):
    # Match the previous migration order, including the retired speed/close
    # options and the R5.41 replacement of the battery hover tolerance.
    ignored=("speed","close_mm")
    if path==file and not path.exists():
        for name in ("protection55.json","protection411.json","protection.json"):
            legacy=file.with_name(name)
            if legacy.exists():
                path=legacy
                ignored+=("hover_mm",)
                break
    return panel_files.inspect(path,defaults,_valid_limit,ignored=ignored)


def read_values(path):
    with panel_files.lock:
        source=_source(path)
        if source.error:
            raise ValueError(source.error+"，请核对并重新保存保护参数")
        return source.values


def read(path=None):
    with panel_files.lock:
        limits.update(read_values(file if path is None else path))
        return limits


def _panel_sources():
    from . import arrival
    from dataclasses import asdict

    def valid(key,value):
        try:
            arrival.Tolerance(**{key:value})
        except (ValueError,TypeError,OverflowError):
            return False
        return True

    tcp=panel_files.inspect(arrival.FILE,asdict(arrival.Tolerance()),valid,exact=True)
    return tcp,_source(file)


def inspect_panel():
    """Read-only UI draft. An error must block motion until explicit repair."""
    with panel_files.lock:
        tcp,panel=_panel_sources()
        issue="；".join(s.error for s in (tcp,panel) if s.error)
        return dict(mm=tcp.values["position_mm"],deg=tcp.values["rotation_deg"],
                    panel=panel.values,panelDefaults=defaults.copy(),panelMaximum=maximum.copy(),
                    panelError=issue,panelRepairRequired=bool(issue))


def save_panel(values,*,repair=False):
    """Commit explicitly submitted values, preserving other valid settings."""
    from . import arrival
    from dataclasses import asdict
    data=dict(values)
    try:
        tcp=arrival.Tolerance(data.pop("mm"),data.pop("deg"))
    except (KeyError,OverflowError) as exc:
        raise ValueError("位置和姿态误差必须是有限正数") from exc
    data.pop("speed",None)
    if not all(_valid_limit(k,x) for k,x in data.items()):
        raise ValueError("参数超出范围")
    with panel_files.lock:
        old_tcp,old_panel=_panel_sources()
        merged=old_panel.values|data
        panel_files.commit(((old_tcp,arrival.FILE,asdict(tcp)),(old_panel,file,merged)),
                           repair=repair)
        # Only these two live limits may change without reconnecting.
        for key in ("branch","path"):limits[key]=merged[key]
    return tcp


def configured_arm(cfg):
    """One connection-time configuration for GUI, console and AI."""
    active=read()
    base_speed,percent=read_jaw_speed(cfg.gripper)
    return cfg.model_copy(update=dict(
        max_joint_speed_rad_s=ARM_SPEED_LIMIT_RAD_S,
        max_temperature_c=min(cfg.max_temperature_c,active["temp"]),
        gripper=cfg.gripper.model_copy(update={
            "max_speed_rad_s":base_speed, "speed_percent":percent,
            "max_temperature_c":min(cfg.gripper.max_temperature_c,active["grip"])})))


def validate_jaw_percent(percent):
    if type(percent) not in (int,float) or not 0 <= percent <= 500:
        raise ValueError("夹爪速度须在 0%～500%")
    return float(percent)


def read_jaw_speed(gripper):
    fallback=(gripper.max_speed_rad_s,gripper.speed_percent)
    try:
        values = json.loads(jaw_speed_file.read_text())
        base=values.get("base_rad_s")
        if base is None and values.get("open")==values.get("close"):
            base=values.get("open")
        if type(base) not in (float,int) or not 0 < base <= 50:
            base=fallback[0]
        return float(base),validate_jaw_percent(values.get("percent",fallback[1]))
    except (OSError, ValueError, TypeError, KeyError):
        return fallback


def save_jaw_speed(gripper,percent):
    import os
    from tempfile import NamedTemporaryFile

    percent=validate_jaw_percent(percent)
    base,_=read_jaw_speed(gripper)
    jaw_speed_file.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=jaw_speed_file.parent,delete=False) as staged:
        try:
            json.dump(dict(base_rad_s=base,percent=percent),staged,allow_nan=False)
            staged.flush()
            os.replace(staged.name,jaw_speed_file)
        finally:
            Path(staged.name).unlink(missing_ok=True)
    return percent


def validate_battery_force_percent(value):
    if type(value) not in (float,int) or not 0. <= value <= 100.:
        raise ValueError("电池夹持力度须在 0%～100%")
    return float(value)


def battery_force_scale(percent):
    percent=validate_battery_force_percent(percent)
    return max(BATTERY_FORCE_MIN,percent/100.) if percent else 0.


def read_battery_force_percent():
    try:
        return validate_battery_force_percent(json.loads(battery_force_file.read_text())["percent"])
    except (OSError,ValueError,TypeError,KeyError):
        return BATTERY_HOLD_FORCE*100.


def save_battery_force_percent(percent):
    import os
    from tempfile import NamedTemporaryFile
    percent=validate_battery_force_percent(percent)
    battery_force_file.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=battery_force_file.parent,delete=False) as staged:
        try:
            json.dump({"percent":percent},staged,allow_nan=False)
            staged.flush()
            os.replace(staged.name,battery_force_file)
        finally:
            Path(staged.name).unlink(missing_ok=True)
    return percent
