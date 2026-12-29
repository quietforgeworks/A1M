import os, sys, json

if os.environ.get("R1_SIM_ONLY") != "1":
    raise RuntimeError("只支持离线模式")
from r1_control.usbc.modules import drivers
from r1_control.config import load_config, repo_root

arm = load_config(repo_root() / "config/profile.yaml").get_arm("arm3")
name = sys.argv[1]
candidate = sys.argv[2] if len(sys.argv) > 2 else "candidate"
print(
    json.dumps(
        drivers.compare(arm, name, candidate),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
)
