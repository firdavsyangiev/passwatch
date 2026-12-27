import numpy as np
import pytest

from passwatch import Config, Detection, PassBoard

CFG = Config(warn_s=10, late_s=20, confirm_s=0.5, grace_s=3)
A = (0.2, 0.2, 0.4, 0.4)
B = (0.6, 0.2, 0.8, 0.4)
RED = np.array([1.0, 0.0, 0.0])
GREEN = np.array([0.0, 1.0, 0.0])


def play(board, script, fps=10):
    """script: list of (start, end, box, track_id, look). Returns every event."""
    events = []
    end = max(s[1] for s in script)
    for n in range(int(end * fps) + 1):
        t = n / fps
        dets = [Detection(b, i, None, 1.0, look) for a, z, b, i, look in script if a <= t < z]
        events += board.update(t, dets)
    return events


def kinds(events):
    return [e.kind for e in events]


def test_flicker_is_not_a_dish():
    assert play(PassBoard(CFG), [(1, 1.2, A, 1, None), (2, 5, B, 2, None)])[0].dish_id == 2


def test_levels_fire_once_and_on_time():
    events = play(PassBoard(CFG), [(0, 25, A, 1, None)])
    assert kinds(events) == ["placed", "warn", "late"]
    assert events[1].at == pytest.approx(10, abs=0.11)
    assert events[2].at == pytest.approx(20, abs=0.11)


def test_pickup_time_excludes_the_grace_period():
    board = PassBoard(CFG)
    events = play(board, [(0, 8, A, 1, None), (0, 15, B, 2, None)])
    taken = [e for e in events if e.kind == "picked_up"]
    assert len(taken) == 1
    assert taken[0].wait_s == pytest.approx(8, abs=0.15)


def test_hand_over_the_plate_keeps_the_clock_running():
    board = PassBoard(CFG)
    events = play(board, [(0, 5, A, 1, RED), (7, 12, A, 9, RED)])
    assert "picked_up" not in kinds(events)
    assert [d.id for d in board.waiting()] == [1]
    assert board.wait_of(board.waiting()[0]) == pytest.approx(12, abs=0.15)


def test_new_plate_in_the_same_spot_gets_its_own_clock():
    board = PassBoard(CFG)
    events = play(board, [(0, 6, A, 1, RED), (7, 12, A, 2, GREEN)])
    assert kinds(events).count("placed") == 2
    assert [e.wait_s for e in events if e.kind == "picked_up"] == [pytest.approx(6, abs=0.15)]


def test_swapped_tracker_numbers_do_not_swap_clocks():
    board = PassBoard(CFG)
    play(board, [(0, 6, A, 1, None), (3, 6, B, 2, None), (6, 9, A, 2, None), (6, 9, B, 1, None)])
    assert [(d.box, round(board.wait_of(d))) for d in board.waiting()] == [(A, 9), (B, 6)]


def test_sliding_a_plate_keeps_its_clock():
    board = PassBoard(CFG)
    for n in range(60):
        x = min(max(0, n - 20) * 0.02, 0.4)
        board.update(n / 10, [Detection((0.1 + x, 0.2, 0.3 + x, 0.4), 1)])
    assert len(board.dishes) == 1


def test_new_plate_arriving_where_the_old_one_left_is_a_new_dish():
    """Found on the first test clip: the tracker reused number 1 for the second plate."""
    board, events = PassBoard(CFG), []
    for n in range(120):
        t = n / 10
        if t < 5:
            y = 0.4  # standing still
        elif t < 5.4:
            y = 0.4 - (t - 5)  # carried off, upwards
        elif t < 7:
            y = None
        else:
            y = min(0.4, t - 7)  # the next one comes in from above
        dets = [] if y is None else [Detection((0.2, y, 0.4, y + 0.2), 1, None, 1.0, RED)]
        events += board.update(t, dets)
    taken = [e for e in events if e.kind == "picked_up"]
    assert [round(e.at, 1) for e in taken] == [pytest.approx(5.0, abs=0.15)]
    assert len(board.waiting()) == 1
    assert board.waiting()[0].placed_at == pytest.approx(7.4, abs=0.15)  # when it stands, not when it appears


def test_dish_that_reappears_half_covered_is_not_a_new_dish():
    """Found on the rendered clips: an arm moving away showed a strange-looking half dish first."""
    sleeve = np.array([0.1, 0.1, 0.8])
    half = (0.2, 0.2, 0.3, 0.4)
    board = PassBoard(CFG)
    script = [(0, 5, A, 1, RED), (7, 8.2, half, 9, sleeve), (8.2, 14, A, 9, RED)]
    events = play(board, script)
    assert kinds(events) == ["placed", "warn"]
    assert board.wait_of(board.waiting()[0]) == pytest.approx(14, abs=0.15)


def test_dish_split_in_two_by_an_arm_stays_one_dish():
    left, whole = (0.2, 0.2, 0.29, 0.4), A
    sleeve = np.array([0.1, 0.1, 0.8])
    board, events = PassBoard(CFG), []
    for n in range(120):
        t = n / 10
        dets = [Detection(whole, 1, None, 1.0, RED)]
        if 5 <= t < 7:  # the detector flips between the half and the whole
            dets = [[Detection(left, 2, None, 0.5, sleeve)], [], [Detection(whole, 1, None, 0.5, sleeve), Detection(left, 2, None, 0.5, sleeve)]][n % 3]
        events += board.update(t, dets)
    assert kinds(events) == ["placed", "warn"]
    assert len(board.dishes) == 1


def test_dish_carried_over_another_does_not_steal_its_clock():
    board, events = PassBoard(CFG), []
    for n in range(100):
        t = n / 10
        dets = [Detection(A, 1, None, 1.0, RED)]
        if 5 <= t < 5.6:  # passes right above A and hides it
            y = 0.5 - (t - 5)
            dets = [Detection((0.22, y, 0.42, y + 0.2), 2, None, 1.0, GREEN)]
        events += board.update(t, dets)
    assert kinds(events) == ["placed"]
    assert [(d.box, round(board.wait_of(d))) for d in board.waiting()] == [(A, 10)]


def test_plate_outside_the_pass_is_ignored():
    cfg = Config(zone=((0.5, 0), (1, 0), (1, 1), (0.5, 1)), confirm_s=0)
    board = PassBoard(cfg)
    board.update(0, [Detection(A), Detection(B)])
    assert [d.box for d in board.waiting()] == [B]


def test_small_things_can_be_ignored():
    board = PassBoard(Config(min_area=0.02, confirm_s=0))
    board.update(0, [Detection(A), Detection((0.7, 0.7, 0.8, 0.8))])  # a dish and a sauce cup
    assert [d.box for d in board.waiting()] == [A]


def test_gap_in_the_video_does_not_revive_an_old_dish():
    board = PassBoard(CFG)
    play(board, [(0, 5, A, 1, None)])
    events = board.update(60, [Detection(A, 1)])
    assert kinds(events) == ["picked_up"]
    assert events[0].wait_s == pytest.approx(4.9, abs=0.15)


def test_label_is_a_majority_vote():
    board = PassBoard(CFG)
    for n, label in enumerate(["kebab", "plov", "plov", "soup", "plov", "plov", "plov"]):
        board.update(n / 10, [Detection(A, 1, label)])
    assert board.waiting()[0].label == "plov"


def test_time_cannot_go_backwards():
    board = PassBoard(CFG)
    board.update(5, [])
    with pytest.raises(ValueError):
        board.update(4, [])


@pytest.mark.parametrize("bad", [{"warn_s": 5, "late_s": 5}, {"zone": ((0, 0), (1, 1))}, {"grace_s": -1}])
def test_config_rejects_nonsense(bad):
    with pytest.raises(ValueError):
        Config(**bad)
