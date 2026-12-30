from unittest.mock import patch
from team5 import job1


def test_real_steps():
    def entry(src, entity, order, owner="R1", instruction="clear"):
        return {"src": src, "pid": "P", "entity": entity, "name": "check form", "order": order, "stated_owner": owner, "instruction": instruction}
    chk = [entry("a", "E1", 3), entry("b", "E2", 3), entry("c", "E3", 3), entry("copy", "E3", 9), entry("old", "E4", 3)]
    logs = {(e, "P", ("check", "form")): [{"perf": "R1"}] for e in ("E1", "E2", "E3")}
    with patch.object(job1.reader, "pair", return_value=("check", "form")), patch.object(job1.reader, "instr", side_effect=lambda text: text):
        assert job1.real_steps(chk, logs, {"R1": "D"}) == {"a", "b", "c"}
        # The same instruction as the other entities counts more than the position.
        chk[2]["instruction"] = "judgement"
        assert job1.real_steps(chk, logs, {"R1": "D"}) == {"a", "b", "copy"}


if __name__ == "__main__":
    test_real_steps()
    print("ok")
