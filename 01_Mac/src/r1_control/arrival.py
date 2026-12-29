"""Shared Mac operator preferences. Snapshot once before each TCP target."""
from dataclasses import dataclass,asdict
import json,math,os,tempfile
from pathlib import Path

FILE=Path.home()/"Library/Application Support/R1-7A/arrival.json"

@dataclass(frozen=True)
class Tolerance:
    position_mm:float=1.5
    rotation_deg:float=1.5

    def __post_init__(self):
        for value in (self.position_mm,self.rotation_deg):
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError("位置和姿态误差必须是有限正数")

    def accepts(self,mm,deg):
        return bool(0<=mm<=self.position_mm and 0<=deg<=self.rotation_deg)

    def report(self,mm,deg):
        return dict(position_mm=float(mm),rotation_deg=float(deg),limits=asdict(self),
                    within=bool(self.accepts(mm,deg)))

def load():
    try:
        data=json.loads(FILE.read_text())
        if set(data)!=set(asdict(Tolerance())):raise ValueError()
        return Tolerance(**data)
    except FileNotFoundError:return Tolerance()
    except (OSError,ValueError,TypeError,OverflowError) as exc:
        raise ValueError("请在工作台重新保存到位误差设置") from exc

def save(value):
    FILE.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=FILE.parent,delete=False) as f:
        json.dump(asdict(value),f,allow_nan=False)
    os.replace(f.name,FILE)
