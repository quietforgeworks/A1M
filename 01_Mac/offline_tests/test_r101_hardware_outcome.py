"""Completed hardware evidence survives missing workpiece and offline UI changes."""
import json
from r1_control.r1line.outcome import last_hardware, decision, explain


def test_earlier_completed_run_not_shadowed_by_low_empty_hand_or_sim(tmp_path):
    p=tmp_path/"encoder"/"history"/"legacy"
    p.mkdir(parents=True)
    previous=dict(source="encoder",state="completed",action="calibrateVerify",backend="legacy",
                  passed=0,completed=120,within=False,history=True,previous=dict(mass=.4),
                  fit=dict(accepted=False,selected="baseline"),message="复验未改善，保留原参数。未做低位标定")
    data=dict(schema=1,ticks=4500,source="encoder",result=previous,ended="2026-12-28T20:02:45+08:00",
              events=[dict(kind='score',phase=k,score=v)
                      for k,v in [('baseline',18.76),('gravity',12.03),('follow',12.33)]])
    original=json.dumps(data,ensure_ascii=False)
    (p/"1.json").write_text(original)
    (p/"2.json").write_text(json.dumps(dict(data,result=dict(previous,action="calibrate"))))
    (p/"3.json").write_text(json.dumps(dict(data,result=dict(previous,state="failed",completed=0))))
    (p/"4.json").write_text(json.dumps(dict(data,source="simulation",result=dict(previous,source='simulation'))))
    (p/"5.json").write_text(json.dumps(dict(data,result=dict(previous,completed=0))))
    (p/"6.json").write_text(json.dumps(dict(data,ticks=0)))
    (p/"7.json").write_text("{")
    result=last_hardware(tmp_path)
    assert result["retained"] and result["passed"]==0 and result["completed"]==120
    assert result["fit"]["scoreGravity"]==12.03 and result["fit"]["scoreFollow"]==12.33
    assert not result["history"] and "previous" not in result
    assert "初筛未通过" in result["message"] and "未做低位" in result["message"]
    assert (p/"1.json").read_text()==original


def test_decision_does_not_conflate_screening_retest_and_rollback():
    f=dict(accepted=False)
    assert "未进入" in decision(f,dict(gravity=1.))
    assert "独立复验未改善" in decision(f,dict(check_new=1.))
    assert "已回退" in decision(f,dict(check_new=1.),rollback=True)
    assert not decision(dict(accepted=True),dict(check_new=1.))


def test_missing_history_is_a_clean_start(tmp_path):
    assert last_hardware(tmp_path) is None
    assert not tmp_path.joinpath("encoder").exists()
    s=dict(state="cancelled",message="已停止")
    assert explain(s)==s
