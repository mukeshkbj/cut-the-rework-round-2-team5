"""Job 1, the scan: the baseline's rules with the shared reader and any log layout."""
import json, os, statistics
from collections import defaultdict
from team5 import reader

FIELDS = ["activity", "performer", "approver", "manual", "runs", "sent_back", "amended", "wait_hours", "minutes"]


def rd(p):
    if not os.path.exists(p): return []
    with open(p) as f: return json.load(f) if p.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def log_rows(co, C):
    """Log rows in one layout. Every system lists the nine fields in the same order after entity and process."""
    for s in C["systems"]:
        for r in rd(f"{co}/logs/{s['id']}.jsonl"):
            v = [r[k] for k in r if k not in ("entity", "process")]
            if len(v) >= 9: yield s["id"], r["entity"], r["process"], dict(zip(FIELDS, v))


def real_steps(chk, logs, dept):
    """Checklist entries that describe work the logs show. When one entity lists a step twice, keep the entry that agrees
    best with the other entities and with the log: instruction, performer, department, stated owner, then position."""
    copies, real = defaultdict(list), set()
    for s in chk: copies[s["pid"], reader.pair(s["name"]), s["entity"]].append(s)
    peers = defaultdict(list)
    for (pid, pair, entity), steps in copies.items():
        if len(steps) == 1 and (entity, pid, pair) in logs: peers[pid, pair].append(steps[0])
    for (pid, pair, entity), steps in copies.items():
        if None in pair:
            real.update(s["src"] for s in steps)
            continue
        evidence, others = logs.get((entity, pid, pair)), peers[pid, pair]
        if not evidence: continue
        position = statistics.median([x["order"] for x in others]) if others else 0

        def support(s):
            instruction, owner = reader.instr(s["instruction"]), s["stated_owner"]
            return (sum(reader.instr(x["instruction"]) == instruction for x in others), sum(r["perf"] == owner for r in evidence),
                    sum(dept.get(r["perf"]) == dept.get(owner) for r in evidence), sum(x["stated_owner"] == owner for x in others),
                    -abs(s["order"] - position))

        real.add(max(steps, key=support)["src"])
    return real


def run_job1(co):
    C = rd(f"{co}/company.json"); procs = rd(f"{co}/processes.jsonl"); chk = rd(f"{co}/checklists.jsonl"); notes = rd(f"{co}/notes.jsonl")
    # A group role may share a title with the department role that owns the work.
    # Keep group-only titles as fallbacks regardless of the input order.
    tid = {r["title"].lower(): r["id"] for r in C["roles"]}
    tid.update({r["title"].lower(): r["id"] for r in C["roles"] if r["dept"]})
    dept = {r["id"]: r["dept"] for r in C["roles"]}
    pname = sorted(((p["name"].lower(), p["pid"]) for p in procs), key=lambda x: -len(x[0]))
    find_pid = lambda t: next((pid for n, pid in pname if n in t.lower()), None)
    role_in = lambda t: next((i for n, i in sorted(tid.items(), key=lambda x: -len(x[0])) if n in t.lower()), None)
    logs = {}
    for sid, ent, pid, v in log_rows(co, C):
        c = reader.pair(str(v["activity"]))
        if None in c or not v["runs"]: continue
        logs.setdefault((ent, pid, c), []).append({"sys": sid, "perf": tid.get(str(v["performer"]).lower()), "appr": tid.get(str(v["approver"]).lower()) if v["approver"] else None,
                                                  "manual": v["manual"] in (True, "Y", 1, "yes"), "runs": v["runs"]})
    real = real_steps(chk, logs, dept)
    j1, prev = [], {}
    for s in sorted(chk, key=lambda r: (r["pid"], r["entity"], r["order"])):
        if s["src"] not in real: continue
        c = reader.pair(s["name"]); L = logs.get((s["entity"], s["pid"], c), [])
        top = max(L, key=lambda x: (not x["manual"], x["runs"])) if L else None
        own = (top and top["perf"]) or s["stated_owner"]
        tags = (["approval"] if top and top["appr"] else []) + (["rekey"] if len({x["sys"] for x in L}) > 1 else [])
        pk = (s["pid"], s["entity"])
        if pk in prev and dept.get(prev[pk]) != dept.get(own): tags.append("handoff")
        prev[pk] = own
        j1.append({"src": s["src"], "process": s["pid"], "group": f"{s['pid']}|{c[0]}|{c[1]}" if None not in c else s["src"], "owner": own,
                   "reviewer": top["appr"] if top else None, "system": top["sys"] if top else "PAPER", "tags": sorted(tags)})
    for n in notes:
        kind, _, step = reader.note(n["text"]).partition("|")
        pid = find_pid(n["text"]) if kind == "noteonly" else None
        if pid and "none" not in step.split("|"):
            j1.append({"src": n["nid"], "process": pid, "group": f"{pid}|{step}", "owner": role_in(n["text"]), "reviewer": None, "system": "PAPER", "tags": []})
    return j1
