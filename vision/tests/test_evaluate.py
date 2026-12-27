from passwatch.evaluate import Wait, compare, simulate_many, waits_from_csv


def test_split_and_merged_dishes_count_as_wrong():
    truth = [Wait(0, 10), Wait(20, 10)]
    assert compare(truth, [Wait(0, 4), Wait(6, 4)]).matched == 0
    assert compare(truth, [Wait(0, 30)]).matched == 0
    assert compare(truth, [Wait(0.5, 10), Wait(20, 9)]).matched == 2


def test_stopwatch_csv(tmp_path):
    f = tmp_path / "truth.csv"
    f.write_text("placed_s,taken_s\n3.5,20\n8,31.5\n")
    assert waits_from_csv(f) == [Wait(3.5, 16.5), Wait(8.0, 23.5)]


def test_board_beats_plain_tracker_numbers_in_simulation():
    r = simulate_many(scenes=5)
    board, naive = r["board"], r["tracker_ids_only"]
    assert board["matched"] / board["true_dishes"] > 0.95
    assert board["matched"] > naive["matched"]
