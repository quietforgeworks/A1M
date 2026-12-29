"""Exclusive ownership shared by the desktop and headless controllers."""

import fcntl
from pathlib import Path


CONTROL_LOCK = (Path.home() / "Documents/ChatGPT/视触融合/工作资料"
                / "2026-12-18_平放笔入盒/现场/.control.lock")


class ControlLease:
    def __init__(self, path=CONTROL_LOCK):
        self.path = path
        self.file = None

    def acquire(self):
        if self.file is not None:
            return
        if not self.path.is_file():
            raise RuntimeError("缺少原机控制锁文件，请检查本机工作资料和文件访问权限")
        file = self.path.open("r+")
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            file.close()
            raise RuntimeError("另一操作台正在独占控制，请先结束旧任务，不要抢占串口") from None
        except OSError:
            file.close()
            raise
        self.file = file

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
