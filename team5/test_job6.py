import datetime as dt
from unittest.mock import patch
from team5 import job6
from team5.job6 import GATES, KINDS, gate_failures, load, pdate, posterior, rd, row_for, staff_request


def test_rule_repeats_the_approved_rows():
    C = load("data/dev/D01")
    truth, kinds = rd("data/dev/D01/truth/job6.json")["rows"], rd("data/dev/D01/truth/prefs.json")["staffing"]
    for rid, row in truth.items():
        assert staff_request(C, C["R"][rid], kinds[C["R"][rid]["dept"]]) == {"rid": rid, **row}
    for dept, kind in kinds.items(): assert posterior(C, dept)[kind] >= 0.25


def test_approver_inference():
    people = {"A": {"entity": "E1"}, "B": {"entity": "E2"}}
    def signed(C, r, kind): return {"performers": ["B" if kind == "pm" else "A"], "reviewer": None, "upskill": []}
    with patch.object(job6, "staff_request", side_effect=signed):
        def post(**row): return posterior({"P": people, "R": {"r": {"dept": "D"}}, "post": {}, "evidence": [{"rid": "r", **row}] if row else []}, "D")
        assert post() == dict.fromkeys(KINDS, 0.25)
        assert post(performers=["B"])["pm"] > 0.95
        assert post(performers=["A"])["pm"] < 0.01
        # Only an HR approver consults, and only on people from two entities.
        assert post(performers=["A"], reviewer="B", consult=True)["hr"] > 0.95
        assert post(performers=["A"], reviewer="B", consult=False)["hr"] < 0.01


def test_choice_under_doubt():
    def signed(C, r, kind):
        return {"performers": ["B" if kind == "tech" else "A"], "reviewer": None, "upskill": [], "escalate": False, "consult": kind == "hr"}
    with patch.object(job6, "staff_request", side_effect=signed):
        row = row_for({}, {}, {"tech": 0.4, "pm": 0.35, "hr": 0.25, "wfm": 0})
        assert row["performers"] == ["A"] and not row["consult"]
        assert row_for({}, {}, {"tech": 0.4, "pm": 0, "hr": 0.6, "wfm": 0})["consult"]


def test_dates_and_gates():
    d = dt.date(2028, 5, 27)
    assert all(pdate(s) == d for s in ("2028-05-27", "27/05/2028", "20280527", "27 May 2028", "May 27, 2028"))
    C = load("data/dev/D01", "off")
    r = next(r for r in C["R"].values() if r["kind"] == "live")
    assert all(g in GATES for p in C["P"] for g in gate_failures(C, p, r["rid"]))


if __name__ == "__main__":
    test_rule_repeats_the_approved_rows(); test_approver_inference(); test_choice_under_doubt(); test_dates_and_gates()
    print("ok")
