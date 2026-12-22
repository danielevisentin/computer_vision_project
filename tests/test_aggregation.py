"""Merging of the measurements of the same piece."""

from lib.aggregation import _round_mm, _round_up_mm, summarize_pieces


def rec(label, w, h, rot=0.0, video=False, color=(70.0, 12.0, 25.0), source="a.jpg"):
    return {"label": label, "source": source, "is_video": video, "width_mm": w, "height_mm": h,
            "rotation_deg": rot, "color_lab": list(color), "eff_mm_per_px": 1.0}


def test_same_piece_in_different_orientations_is_merged_and_filters_work():
    recs = [rec("p1", 695.2, 470.1), rec("p2", 470.3, 694.8),          # rotated by 90 degrees
            rec("p3", 694.9, 469.7), rec("p4", 695.5, 470.4),
            rec("tilted", 700.0, 470.0, rot=12.0),                      # held by hand
            rec("outlier", 703.5, 470.0)]                               # inside the grouping gate, beyond 3 robust sigma
    pieces, isolated = summarize_pieces(recs)
    assert len(pieces) == 1 and not isolated
    p = pieces[0]
    assert p["n"] == 4 and len(p["members"]) == 5
    assert abs(p["a"] - 695.1) < 0.5 and abs(p["b"] - 470.1) < 0.5
    by = {r["label"]: r for r in recs}
    assert by["tilted"]["status"].startswith("excluded: panel tilted")
    assert by["outlier"]["status"].startswith("excluded: outlier")
    assert all(by[k]["status"] == "used" for k in ("p1", "p2", "p3", "p4"))


def test_different_pieces_stay_separate_and_isolated_video_detection_is_dropped():
    recs = [rec("a1", 695, 470), rec("a2", 696, 471), rec("b1", 500, 480, color=(60, 20, 30)),
            rec("b2", 501, 479, color=(60, 20, 30)), rec("ghost", 300, 900, video=True, source="v.mp4")]
    pieces, isolated = summarize_pieces(recs)
    assert sorted(round(p["a"]) for p in pieces) == [500, 696]
    assert len(isolated) == 1 and recs[-1]["status"].startswith("excluded: isolated")


def test_single_photo_piece_is_kept_without_uncertainty():
    pieces, _ = summarize_pieces([rec("only", 300, 900)])
    assert len(pieces) == 1 and pieces[0]["u_a"] is None and pieces[0]["status"].startswith("single")


def test_rounding_to_the_millimetre():
    assert _round_mm(695.4) == 695 and _round_mm(695.5) == 696
    assert _round_up_mm(0.2) == 1 and _round_up_mm(1.1) == 2 and _round_up_mm(2.0) == 2
