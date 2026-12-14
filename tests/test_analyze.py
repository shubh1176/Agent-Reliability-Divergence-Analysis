import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from divergence.analyze import classify, passk  # noqa: E402
from divergence.guarded_agent import _id_values  # noqa: E402

A = ("get_user_details", {"user_id": "mia_li_3668"})
B = ("get_reservation_details", {"reservation_id": "NO6JO3"})


def test_no_divergence():
    assert classify([[A, B], [A, B]]) == (None, None)


def test_premature_end():
    assert classify([[A, B], [A]]) == (1, "premature_end")


def test_policy_branch():
    assert classify([[A, B], [A, ("TEXT", {})]]) == (1, "policy_branch")


def test_id_grounding():
    assert classify([[A], [("get_user_details", {"user_id": "mia_li_3669"})]]) == (0, "id_grounding")


def test_argument():
    s1 = [("book_reservation", {"user_id": "u", "cabin": "economy"})]
    s2 = [("book_reservation", {"user_id": "u", "cabin": "business"})]
    assert classify([s1, s2]) == (0, "argument")


def test_passk_estimator():
    # 3 of 4 trials succeed: pass^1 = .75, pass^2 = C(3,2)/C(4,2) = .5, pass^4 = 0
    d = {"t": [True, True, True, False]}
    assert passk(d, 1) == 0.75 and passk(d, 2) == 0.5 and passk(d, 4) == 0


def test_id_values_nested():
    args = {"user_id": "abc", "passengers": [{"first_name": "A"}], "flights": [{"flight_number": "HAT001"}]}
    assert sorted(_id_values(args)) == [("flight_number", "HAT001"), ("user_id", "abc")]
