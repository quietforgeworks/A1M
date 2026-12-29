"""Replay the six old native-only cases against the explicit native adapter.

The original files and assertions remain intact. Robotune has its own cycle
suite. Binding a legacy fixture here must not modify the global config.
"""

from types import SimpleNamespace
import importlib
import time
from r1_control.bus import MockBus
import pytest
from r1_control.usbc.controller_bank import Native
from r1_control.config import load_config

CASES = [
    ("cartesian_friction", "cartesian_cycle_emits_compensation_on_only_the_selected_axes"),
    ("cartesian_alignment_friction", "automatic_alignment_opt_in_only"),
    ("cartesian_robotune", "motor_fields_and_restore"),
    ("r6_cartesian_trajectory", "mock_cartesian_executor_completes_and_jog_cancels_the_path"),
    (
        "r6_cartesian_trajectory",
        "paper_descent_trim_preserves_running_prefix_and_reaches_updated_goal",
    ),
    ("pick_handoff", "native_close_keeps_one_goal_with_travel_and_contact_force"),
]


@pytest.mark.parametrize("module,case", CASES)
def test_original_native_contract(monkeypatch, module, case):
    fixture = importlib.import_module("test_" + module)

    def native(path):
        config = load_config(path)
        return SimpleNamespace(get_arm=lambda key: Native.configure(config.get_arm(key)))

    monkeypatch.setattr(fixture, "load_config", native)
    if module == "cartesian_robotune":
        # Legacy fixture performs collision planning synchronously with no
        # running control thread. Let the mock bus produce a real hold cycle
        # after planning, before the unmodified freshness check.
        class SimulatedHost(fixture.ArmController):
            def start_cartesian_trajectory(self, route):
                assert isinstance(self._bus, MockBus)
                self._step_once(0.01, time.monotonic())
                return super().start_cartesian_trajectory(route)

        monkeypatch.setattr(fixture, "ArmController", SimulatedHost)
    run = getattr(fixture, "test_" + case)
    if module == "cartesian_friction":
        run(monkeypatch)
    else:
        run()
