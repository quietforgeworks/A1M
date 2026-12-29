"""Workbench protocol. Only these whitelisted per-job settings enter the planner."""
from dataclasses import dataclass,asdict
from math import isfinite

def _number(v,lo,hi,name):
    if type(v) not in (float,int) or not lo<=v<=hi or not isfinite(v):
        raise ValueError(f'{name}须在 {lo:g} 至 {hi:g} 之间')
    return float(v)

def _flags(raw,keys):
    if type(raw) is not dict or set(raw)!=set(keys) or any(type(raw[k]) is not bool for k in keys):
        raise ValueError('请检查视觉选项')
    return raw

@dataclass(frozen=True)
class RunOptions:
    trial_entry_mm:float=.5
    converge_mm:float=.8
    insert_cap_mm_s:float=6.
    use_symmetry:bool=True

    @classmethod
    def parse(cls,v):
        if type(v) is not dict or set(v)!=set(asdict(cls())):
            raise ValueError('任务设置字段不完整或版本不匹配，请重新打开工作台')
        return cls(_number(v['trial_entry_mm'],.25,.50,'试插容差（mm）'),
                   _number(v['converge_mm'],.55,.80,'收敛范围（mm）'),
                   _number(v['insert_cap_mm_s'],3.,6.,'轴向限速（mm/s）'),
                   _flags(dict(use_symmetry=v['use_symmetry']),('use_symmetry',))['use_symmetry'])

    def apply(self,cfg):
        cfg.update(asdict(self))
        return asdict(self)

@dataclass(frozen=True)
class PreviewOptions:
    forecast:bool=True
    detail:bool=True
    sections:bool=True
    measurements:bool=True

    @classmethod
    def parse(cls,v):
        return cls(**_flags(v,asdict(cls())))

def run_settings(command):
    speed=_number(command.get('feed'),.2,5.,'动作倍率')
    options=RunOptions.parse(command['usbOptions']) if 'usbOptions' in command else RunOptions()
    return speed,options

