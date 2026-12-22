import numpy as np

from robonomous.evaluation import evaluate, format_table
from robonomous.mot import write_mot


def _pred_from_gt(gt):
    return np.hstack([gt[:, :6], np.ones((len(gt), 1))])


def test_perfect_tracking_scores_100(mot_sequence, tmp_path):
    pred = tmp_path / "pred"
    write_mot(pred / f"{mot_sequence['seq']}.txt", _pred_from_gt(mot_sequence["gt"]))
    res = evaluate(pred, mot_sequence["root"], [mot_sequence["seq"]])
    m = res["COMBINED"]
    assert m["HOTA"] > 99.9 and m["MOTA"] > 99.9 and m["IDF1"] > 99.9
    assert m["IDSW"] == 0 and m["FP"] == 0 and m["FN"] == 0 and m["GT_IDs"] == 3
    assert "| COMBINED |" in format_table(res)


def test_identity_swap_is_penalised(mot_sequence, tmp_path):
    pred_rows = _pred_from_gt(mot_sequence["gt"])
    late = pred_rows[:, 0] > 10
    a, b = (pred_rows[:, 1] == 1) & late, (pred_rows[:, 1] == 2) & late
    pred_rows[a, 1], pred_rows[b, 1] = 2, 1   # swap IDs 1 and 2 halfway through
    pred = tmp_path / "pred"
    write_mot(pred / f"{mot_sequence['seq']}.txt", pred_rows)
    m = evaluate(pred, mot_sequence["root"], [mot_sequence["seq"]])["COMBINED"]
    assert m["IDSW"] == 2
    assert m["MOTA"] > 90 and m["IDF1"] < 80 and m["HOTA"] < 90, "swaps hurt identity metrics, not detection"


def test_ignored_gt_rows_are_not_counted_as_misses(mot_sequence, tmp_path):
    # person 3 is marked ignore (consider flag 0)
    gt = mot_sequence["gt"].copy()
    gt[gt[:, 1] == 3, 6] = 0
    np.savetxt(mot_sequence["root"] / mot_sequence["seq"] / "gt" / "gt.txt", gt,
               fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%d,%.2f")
    pred = tmp_path / "pred"
    write_mot(pred / f"{mot_sequence['seq']}.txt", _pred_from_gt(gt[gt[:, 1] != 3]))
    m = evaluate(pred, mot_sequence["root"], [mot_sequence["seq"]])["COMBINED"]
    assert m["FN"] == 0 and m["GT_IDs"] == 2
