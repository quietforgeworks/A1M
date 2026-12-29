import pytest
from r1_control import arrival

@pytest.fixture(autouse=True)
def isolated_preferences(tmp_path,monkeypatch):
    monkeypatch.setattr(arrival,"FILE",tmp_path/"arrival.json")
    from r1_control import protection
    # Restore the shared mapping in place, including aliases held by the controller.
    saved=protection.limits.copy()
    protection.limits.update(protection.defaults)
    try:
        yield
    finally:
        protection.limits.clear()
        protection.limits.update(saved)
