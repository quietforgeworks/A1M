"""Build the local acceptance record from final regression and timing outputs."""
import json
from statistics import median
from pathlib import Path

out = Path(__file__).resolve().parents[1] / '验证/A1M'
def log(name):
    return (out / name).read_text()

rows = [json.loads(r) for r in log('最终性能.jsonl').splitlines()]
assert len(rows)==6 and len({r['trace'] for r in rows})==1
assert all(r['ops']==['insert','remove','insert'] and r['releases']==[1,0,1] and r['frames']==232 for r in rows)
assert 'passed 2568' in log('最终回归.log')
assert 'INTERFACE 148 assertions' in log('界面自检.log')
for key in ['视觉回退实录.log','最终实录.log']:
    assert '实录逐帧 逐字节一致 1682' in log(key) and '运动分段 逐字节一致 264' in log(key)
assert log('当前版本.json')==log('视觉恢复.json')==log('版本初始.json')

lines=['''# A1M 验收摘要　2026-12-29

**仅限开发验证。** 原版 A1 保留。未接入实机、双摄、串口或试发指令。基础运动历史样本 0/264 通过，尚未放行视觉或自动任务实机验收。

| 检查 | 结果 |
| --- | --- |
| [常规后端](常规后端启动.log) | 使用原启动脚本，禁硬件且不给命令，进入 idle 后退出 |
| [界面](界面自检.log) | 设备禁用模式，148 项断言，未连接相机或机械臂。另查看了[模块页](设置预览.png)和[控制器页](控制器预览.png) |
| [签名](应用包验证.log) | 本地临时签名。工作区副本常规签名有效，FinderInfo 目录属性会使严格检查报错。去除附加属性的逐文件等同副本通过严格验证。没有公证 |
| [离线回归](最终回归.log) | 原 2,539 项及新增 29 项，合计 2,568 项通过。首次拆分造成 9 项会话测试失败，已恢复可替换的 Tracker 入口并重跑。没有删除原测试 |
| [历史原件](最终实录.log) | 6 份历史运动采样、368 份历史任务日志、10 份夹爪反馈。日志按摘要、事件和回执核对。运动评分逐段复算，未将日志当成新执行 |
| [实录重放](现场复现/R10.4.1_实录窗口.csv) | 6 组录像、14 个时间窗口、1,682 帧，观测字段与冻结 A1 逐字节一致。包括近场失败与假到位反例。没有 R10.6 三次夹持失败同时段的原视频，只有日志 |
| [版本切换](回退演练.log) | 视觉 1.0.1 → 1.0.0 → 1.0.1，另五个模块摘要不变。两次均走常规后端启动，重放输出一致 |
| [控制器](控制器.log) | 原生 PD 算例及 Robotune 内存单步，候选和 A1 初始值相同。另在临时目录验证更改增益和拒绝不匹配参数 |
| 相机扩展 | 身份隔离与回退、不同安装位、双腕及带尺度深度数据的时效测试。没有新物理相机实测、手眼外参验收或双腕融合 |

## 性能复测

各版本交替执行三次，取墙钟时间中位数。完整流程使用 A1 归档的全流程仿真和固定种子 511，包含合成图像、跟踪、运动控制和虚拟反馈。该仿真固定使用串行双摄。单次插入用另一组 232 帧模拟，六次轨迹摘要相同。预览测两路 1080p 合成高纹理图像的 JPEG、Base64 和 JSON 打包，检查解码结果一致，不含屏幕显示。没有提高电机速度。样本量小，轻微差异可能来自计时波动。

| 指标 | A1 | A1M | 加速比 |
| --- | ---: | ---: | ---: |''']
for field,name,unit in [('journey_s','插入、拔出、再插入','s'),('insert_s','单次插入到松爪抬手','s'),('preview_ms','双路预览编码及打包','ms'),('empty_pad_ms','无夹爪边缘图块快速排除','ms')]:
    a,b=(median(r[field] for r in rows if r['build']==mode) for mode in ('A1','A1M'))
    lines.append(f'| {name} | {a:.4f} {unit} | {b:.4f} {unit} | {a/b:.2f}× |')
lines.append('''
**全流程十倍目标未达到。** 局部加速不能直接换算为现场速度。暂不继续更改识别或运动补偿。下一步先查基础运动参考、下发和回读之间的首个偏差。

[原始计时](最终性能.jsonl) · [复测脚本](compare.sh) · [版本摘要](当前版本.json) · [开发指南](../../先读我.md)
''')
(out/'验收摘要.md').write_text('\n'.join(lines))
print('\n'.join(lines[-5:-1]))
