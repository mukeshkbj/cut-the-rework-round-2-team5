import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from team5 import patterns


def test_later_rules_say_nothing_about_approved_work():
    step, question = ("P", ("check", "form")), ("GUARD", "<STEP1> stays with a person")
    sents = SimpleNamespace(lex=SimpleNamespace(step={"check form": step[1], "send form": ("send", "form")}), how={},
                            chk=[{"src": "a", "pid": "P", "name": "check form", "instruction": ""}, {"src": "b", "pid": "P", "name": "send form", "instruction": ""}],
                            at={"now": step, "later": ("P", ("send", "form"))}, rows={t: ("guard", question[1], {}, None) for t in ("now", "later")})
    with tempfile.TemporaryDirectory() as d:
        Path(d, "given").mkdir()
        Path(d, "given/job3.jsonl").write_text("\n".join(json.dumps({"src": s, "mode": m}) for s, m in (("a", "humanize"), ("b", "automate"))))
        Path(d, "rules.jsonl").write_text(json.dumps({"text": "now"}))
        assert patterns.approved(d, sents)[0].get(question) != "control"
        Path(d, "rules.jsonl").write_text(json.dumps({"text": "now"}) + "\n" + json.dumps({"text": "later"}))
        assert patterns.approved(d, sents)[0][question] == "control"


if __name__ == "__main__":
    test_later_rules_say_nothing_about_approved_work()
    print("ok")
