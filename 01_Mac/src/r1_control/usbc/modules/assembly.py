"""The only binding site. Replay hosts may inject one replacement at a time."""

from dataclasses import dataclass
from . import motion, vision, position, workflow
from .settings import Settings, load


@dataclass(frozen=True)
class Assembly:
    settings: Settings = Settings()
    motion: object = motion
    vision: object = vision
    position: object = position
    workflow: object = workflow

    def tracker(self, factory=None):
        return self.vision.create(self.settings.vision, factory=factory)

    def request(self, command):
        return self.motion.request(command, self.settings.motion)

    def bind(self, job, feed):
        job.fit = self.position.create(job.cfg, self.settings.position)
        job.arm = self.motion.create(job.d, job.cfg, feed, job.log, self.settings.motion)
        job.io = job.arm.io

    def servo(self):
        return self.position.servo(self.settings.position)

    def run(self, job):
        return self.workflow.run(job, self.settings.workflow)


DEFAULT = Assembly()


def start():
    return Assembly(load())
