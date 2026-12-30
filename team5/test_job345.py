"""python -m team5.test_job345  (one small check: the history teaches the approver's preferences on a practice company)"""
import json
from team5.job345 import Co, error_rate, learn, mode_low

truth = json.load(open("data/dev/D02/truth/prefs.json"))
got = learn(Co("data/dev/D02"), "full")
for k in ("strict", "rights", "conservative", "deadline", "evidence_strict", "data_strict"): assert got[k] == truth[k], k
assert learn(Co("data/dev/D02"), "off")["rights"] == "P"
rows = [{"runs": 100, "back": 16, "amend": 0}, {"runs": 50, "back": 8, "amend": 0}, {"runs": 9, "back": 0, "amend": 0}]
assert error_rate([{"rows": rows, "runs": 159, "back": 24}]) == [16]
rows = [{"runs": 20, "back": 3, "amend": 0}, {"runs": 6, "back": 0, "amend": 1}]
assert error_rate([{"rows": rows, "runs": 26, "back": 3}]) == [15, 16]
assert mode_low(["R3", "R2"], {"R2": 3, "R3": 4}) == "R2" and mode_low(["R3", "R3", "R2"], {"R2": 3, "R3": 4}) == "R3"
print("ok")
