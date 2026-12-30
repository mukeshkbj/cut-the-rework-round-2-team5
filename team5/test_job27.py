"""python -m team5.test_job27"""
import glob, json
from types import SimpleNamespace
from unittest.mock import patch
from team5 import job27
from team5.job27 import PROFILES, REPORT_W, read_dependency

names = [("fee billing (bulk)", "PR1"), ("pension transfer", "PR2")]
cases = {"Fee billing (bulk) depends on Pension transfer; change Pension transfer first.": ("PR2", "PR1"),
         "Pension transfer feeds Fee billing (bulk), so Pension transfer goes first.": ("PR2", "PR1"),
         "Sequence note: Fee billing (bulk) before Pension transfer.": ("PR1", "PR2"),
         "Hold Fee billing (bulk) until the new Pension transfer is live.": ("PR2", "PR1"),
         "Fee billing (bulk) cannot be redesigned until Pension transfer is settled.": ("PR2", "PR1"),
         "Any redesign of Fee billing (bulk) has to wait for Pension transfer.": ("PR2", "PR1"),
         "E3 must keep its own way of storing the fee in Pension transfer; Wealth Rule 1.1 requires it.": None}
for text, want in cases.items(): assert read_dependency(text, names) == want, text
seen = {tuple(w) for split in ("train", "dev") for f in glob.glob(f"data/{split}/*/truth/job2.json") for w in json.load(open(f))["weights"].values()}
assert seen <= set(PROFILES), seen - set(PROFILES)

def test_step_features():
    co = SimpleNamespace(C={"entities": list("12345")}, notes=[], gpid={"x": "P", "y": "Q"}, kind={"P": "live", "Q": "live"}, dept={"P": "A", "Q": "B"},
                         members={"x": list("abcde"), "y": ["f"]}, rows1={s: {"tags": [], "owner": s in "ab"} for s in "abcdef"},
                         logs=[{"group": "x", "runs": 400, "back": 40, "amend": 80, "wait": 4}] * 5)
    # A small extra record has no counts. A row with no runs is not evidence.
    co.logs = co.logs + [{"group": "x", "runs": 80, "back": 0, "amend": 0, "wait": 0}, {"group": "y", "runs": 0, "back": 0, "amend": 0, "wait": 30}]
    R = job27.step_features(co)
    assert R == {"x": [1, 9/29, 0, 0, 2, 0.4, 0.5, 0], "y": [0.5, 0.5, 0, 0, 0, 0, 0.5, 0]}
    order = job27.hotspot_order(co, R, {"A": PROFILES[2]}, 4)
    assert order["x"] > order["y"] and order == job27.hotspot_order(co, R, {"A": PROFILES[2]}, 4)
    assert job27.hotspot_order(co, R, {"A": PROFILES[2], "B": PROFILES[0]}, 4)["x"] == job27.hotspot(PROFILES[2], R["x"], 4)


def test_variation_scale():
    steps = {f"g{i}": [i / 7, 0, 0, 0, i % 4, 0, 0, 0] for i in range(8)}
    co = SimpleNamespace(group_of={g: g for g in steps}, gpid=dict.fromkeys(steps, "P"), kind={"P": "history"}, dept={"P": "D"}, C={"entities": "1234"})
    weights = job27.PROFILES[2]
    approved = [{"src": g, "score": job27.hotspot(weights, r, 5)} for g, r in steps.items()]
    with patch.object(job27, "hist_rows", return_value=approved): assert job27.learn_profiles("", co, steps) == ({"D": weights}, 5)
    with patch.object(job27, "hist_rows", return_value=[]): assert job27.learn_profiles("", co, steps) == ({}, 3)


def test_note_about_an_unlisted_step():
    co = SimpleNamespace(process_in=lambda text: "P", names=[], gpid={"listed": "P", "unlisted": "P"}, members={"listed": ["PR1"], "unlisted": ["N1"]},
                         step={"PR1": ("send", "report"), "N1": ("file", "fee")})
    with patch.object(job27, "read_step_key", return_value=("file", "fee")):
        assert job27.Co.locate_note(co, "Filing the fee jams everything") == "unlisted"


def test_step_time():
    co = SimpleNamespace(C={"entities": list("12")}, logs=[{"group": "a", "runs": 200, "mins": 10}, {"group": "a", "runs": 200, "mins": 20},
                                                        {"group": "b", "runs": 40, "mins": 30}, {"group": "c", "runs": 10, "mins": 30}])
    time, fill = job27.step_time(co)
    assert time == {"a": 300 * 15, "b": 120 * 30, "c": 40 * 30} and fill == 3600 and job27.step_time(co, max)[1] == 4500
    assert job27.step_time(SimpleNamespace(logs=[]))[1] == 1.0


def test_decode_finish_months():
    step = {"effort": 4, "regulated": False, "deps": [], "earliest": 1, "value": 10, "volume": 10}
    waves, done = job27.decode({"a": step, "b": dict(step, deps=["a"])}, ["b", "a"], 4, 1)
    assert waves == {"1": ["a"], "3": ["b"]} and done == {"a": 2, "b": 4}


def test_rate_percent():
    rework = range(1, 31)
    # 1 of 12 gives 9..16%, 2 of 17 gives 12..17%, together 12..16%.
    rows = [{"runs": 12, "back": 1}, {"runs": 17, "back": 2}]
    assert job27.rate_percent(rows, "back", rework) == 14
    assert job27.rate_percent(rows + [{"runs": 8, "back": 0}], "back", rework) == 12
    # The logs round 200 * 0.29 = 57.99 down, so 57 returns mean 29%.
    assert job27.rate_percent([{"runs": 200, "back": 57}], "back", rework) == 29
    # Rows that no single rate explains fall back to the pooled rate, inside the known range.
    assert job27.rate_percent([{"runs": 100, "back": 10}, {"runs": 300, "back": 90}], "back", rework) == 25
    assert job27.rate_percent([{"runs": 1, "back": 1}], "back", rework) == 30


def test_reported_weights():
    score = lambda w: sum(1 - sum(abs(a - b) for a, b in zip(w, p)) for p in PROFILES) / len(PROFILES)
    assert abs(sum(REPORT_W) - 1) < 1e-9 and score(REPORT_W) >= max(map(score, PROFILES))


def test_capacity_and_reservations():
    # One contested removal takes four retained steps past a capacity boundary.
    sources = {str(i): [str(i)] for i in range(4)}
    sources["mixed"] = ["a", "b", "c"]
    rows = {s: {"tags": ["rekey"] if s == "a" else []} for group in sources.values() for s in group}
    co = SimpleNamespace(C={"score_jobs": [3, 7]}, procs=[{"pid": "p", "kind": "live"}],
                         members=sources, rows1=rows, chk={}, dept={"p": "d"}, reqs=[], logs=[], notes=[],
                         gpid={g: "p" for g in sources}, rules=[{"source": "regulation", "text": "rule"}],
                         process_in=lambda text: "p", locate_note=lambda text: None)
    up = {"job3": [{"src": s, "keep": s.isdigit(), "mode": "augment"} for s in rows]}
    with patch.object(job27, "read_rule_reserved", return_value=True):
        original = job27.build_P(co, up)["p"]
        projected = job27.build_P(co, up, delivery_arm="off")["p"]
        assert original["effort"] == 1 and projected["effort"] == 2
        assert projected["regulated"] and projected["value"] == original["value"]
        co.C["score_jobs"] = [7]
        assert job27.build_P(co, up, delivery_arm="off")["p"]["effort"] == 1


def test_handoff_history():
    co = SimpleNamespace(path="example", members={"old": ["a"], "live": ["b"]},
                         rows1={s: {"tags": []} for s in "ab"}, chk={s: {"name": "step"} for s in "ab"})
    keep = {g: (False, "augment") for g in co.members}
    with (patch.object(job27, "read_step_key", return_value=("notify", "report")),
          patch.object(job27, "hist_rows", return_value=[{"src": "a", "keep": False}]) as history):
        assert "live" in job27.uncertain_steps(co, keep, "off")
        history.assert_not_called()
        assert "live" not in job27.uncertain_steps(co, keep, "full")


def test_forecast_replay():
    step = {"effort": 1, "regulated": False, "deps": [], "earliest": 1, "value": 10, "volume": 10}
    nominal = {"a": step, "b": step}
    delayed = {"a": dict(step, earliest=2), "b": step}
    # A hold propagates through the queue. Preserve the simulated slips when
    # the proposed revision cannot supply an eligible pilot.
    regulated = {p: dict(x, regulated=True) for p, x in delayed.items()}
    with patch.object(job27, "search", side_effect=[{"1": ["a"], "2": ["b"]}, {"2": ["a"], "3": ["b"]}]):
        _, sim = job27.forecast_waves(nominal, regulated, 1, 1)
        assert sim["slips"] == 2 and sim["started"] == {"a": 2, "b": 3}
    with patch.object(job27, "search", side_effect=[{"1": ["a"], "2": ["b"]}, {"1": ["b"], "2": ["a"]}]):
        waves, sim = job27.forecast_waves(nominal, delayed, 1, 1)
        assert waves["1"] == ["b"] and sim["slips"] == 0
    crowded = {"a": dict(step, effort=5), "b": step}
    with patch.object(job27, "search", return_value={"1": ["a"], "2": ["b"]}):
        waves, sim = job27.forecast_waves(crowded, crowded, 2, 1)
        assert job27.pilot_choice(crowded, waves) == "b" and sim["slips"] == 0


if __name__ == "__main__":
    test_step_features()
    test_step_time()
    test_decode_finish_months()
    test_rate_percent()
    test_reported_weights()
    test_capacity_and_reservations()
    test_handoff_history()
    test_forecast_replay()
    test_variation_scale()
    test_note_about_an_unlisted_step()
    print("ok")
