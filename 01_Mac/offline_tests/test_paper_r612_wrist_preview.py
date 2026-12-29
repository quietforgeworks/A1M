import cv2 as cv
import numpy as np

from r1_control.paper_preview import BATTERY_COLOR, RING_COLOR, draw_paper_wrist


def test_wrist_preview_shows_separate_ring_and_battery_evidence(monkeypatch):
    image = np.full((100, 160, 3), 35, dtype=np.uint8)
    ring = [[42, 46], [53, 35], [66, 38], [71, 50], [63, 58]]
    evidence = dict(ring_number=4, ring_outline=ring, ring_center=[55, 49],
                    battery_rect=[95, 22, 20, 36], battery_bottom=[105, 64])
    logged = []
    put_text = cv.putText

    def record_text(canvas, label, *args):
        logged.append(label)
        return put_text(canvas, label, *args)

    monkeypatch.setattr(cv, "putText", record_text)
    rendered = draw_paper_wrist(image, evidence)
    assert rendered is not image
    assert np.all(image == 35)
    assert np.any(np.all(rendered[30:60, 38:75] == RING_COLOR, axis=2))
    assert np.any(np.all(rendered[20:71, 90:118] == BATTERY_COLOR, axis=2))
    assert np.any(rendered[59:70, 100:111] != image[59:70, 100:111])
    assert logged == ["4", "4"]

    logged.clear()
    draw_paper_wrist(image, dict(battery_bottom=[105, 64], ring_number=4))
    assert logged == []


def test_wrist_preview_ignores_invalid_and_offscreen_evidence():
    image = np.zeros((25, 30, 3), dtype=np.uint8)
    assert draw_paper_wrist(image, None) is image
    evidence = dict(ring_outline=[[1, float("nan")], [10, 12]], ring_center=[-50, 7],
                    battery_rect=[40, 40, 5, 8], battery_bottom="invalid", ring_number=1)
    assert draw_paper_wrist(image, evidence) is image


def test_wrist_preview_clips_without_replacing_missing_marks():
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    evidence = dict(battery_rect=[28, 6, 20, 14],
                    ring_outline=[[-12, 12], [5, 6], [12, 17]])
    rendered = draw_paper_wrist(image, evidence)
    assert rendered.shape == image.shape
    assert np.any(rendered[:, :13] != image[:, :13])
    assert np.any(rendered[:, 27:] != image[:, 27:])
    assert np.array_equal(rendered[:, 20:25], image[:, 20:25])


def test_wrist_preview_does_not_close_a_partial_arc():
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    outline = [[20, 22], [40, 60], [60, 22]]
    partial = draw_paper_wrist(image, dict(ring_outline=outline, ring_outline_closed=False))
    complete = draw_paper_wrist(image, dict(ring_outline=outline, ring_outline_closed=True))
    assert np.array_equal(partial[22, 35:45], image[22, 35:45])
    assert np.any(complete[22, 35:45] != image[22, 35:45])
