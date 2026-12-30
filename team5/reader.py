"""One reader for every job. A text's label comes from the cache that team5.patterns fills, else from the training-template parser.

    step(text)    -> "action|object" or "none"
    note(text)    -> "capacity|<real hours>", "leaving|<month>", "clearance", "refusal|<family>", "waiver|<skill>", "dep|a_first", "dep|b_first",
                     "legal|a|o", "habit|a|o", "stuck|a|o", "complaint|a|o", "noteonly|a|o", "fold|<1 or 2>", "approver|<what they want>", "none"
    rule(text)    -> "reserve|a|o", "control|a|o", "sla|<object>|<hours>", "review|<family>", "none"
    instr(text)   -> "clear", "judgement", "ordinary"
    context(text) -> "private", "howto", "sendback", "presentation", "irrelevant"

OPTIONS holds the closed set of answers the reader model chooses from, per question (team5/patterns.py).
"""
import json, os
from team5 import gold

CACHE = {}
V = json.load(open(os.path.join(os.path.dirname(__file__), "..", "baselines", "train_vocab.json")))
ACTS, OBJS = set(V["act"].values()), set(V["obj"].values())
FAMS = {"intake", "verification", "data_entry", "calculation", "approval", "communication", "reconciliation", "scheduling", "exception_handling"}
STEP_HEADS = {"control", "reserve", "legal", "habit", "stuck", "complaint", "noteonly"}
OPTIONS = {"GUARD": ("person", "control"), "HOW": ("clear", "judge", "routine"), "FIRST": ("1", "2"), "MERGED": ("1", "2"), "WANTS": ("proof", "hours", "growth", "style"),
           "ACT": tuple(sorted(ACTS)), "OBJ": tuple(sorted(OBJS))}


def load(path):
    """path: jsonl of {"task", "text", "label"} written by team5.infer."""
    if path and os.path.exists(path): CACHE.update({(r["task"], r["text"]): r["label"] for r in map(json.loads, open(path))})


def _get(task, text, fallback):
    return CACHE.get((task, text)) or fallback(text)


def step(text): return _get("STEP", text, gold.step)
def note(text): return _get("NOTE", text, gold.note)
def rule(text): return _get("RULE", text, gold.rule)
def instr(text): return _get("INSTR", text, gold.instr)
def context(text): return _get("CTX", text, gold.context)


def pair(text):
    """(action, object) or (None, None). For a note or rule with a label, the step comes from that label."""
    lab = CACHE.get(("STEP", text))
    if lab is None:
        parts = (CACHE.get(("NOTE", text)) or CACHE.get(("RULE", text)) or "").split("|")
        if parts[0] in STEP_HEADS and len(parts) == 3: lab = f"{parts[1]}|{parts[2]}"
    a, _, o = (lab or gold.step(text)).partition("|")
    return (a, o) if a != "none" and o else (None, None)
