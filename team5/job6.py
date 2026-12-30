"""Job 6, staff and upskill. Stdlib inference, no model calls.

    run_job6(company_dir, upstream, out_dir, arm="full")     writes out_dir/job6.jsonl
    gate_failures(company, person_id, rid)                   gate names the person fails for that request

team5/solve.py shows only the files that an arm may read. With no approved_job6.jsonl, the approved teams in corrections.jsonl
stand in for it. `upstream` is unused: Job 6 depends on nothing earlier.
All note wording goes through team5.reader (labels capacity, leaving, refusal, waiver, rumour). Only structure is read here:
authors, names, request ids and numbers.
"""
import collections, datetime as dt, functools, json, os, re
from team5 import reader

KINDS = ("wfm", "pm", "hr", "tech")
# Points for proof of skill, task fit, team fit, true hours and growth. Every approver shares the first row of points
# and adds 20 to the part that they care about most. Found on the approved teams of the training companies.
SHARED = (25, 25, 15, 20, 15)
FAVOURITE = {"tech": 0, "pm": 1, "wfm": 3, "hr": 4}
WEIGHTS = {k: tuple(w + 20 * (i == FAVOURITE[k]) for i, w in enumerate(SHARED)) for k in KINDS}
PROOF = {"self": 0.3, "observed": 0.7, "certified": 1}
MISMATCH = 0.01            # how likely an approver is to have signed a row that differs from the rule
UNLIKELY = 0.001           # approver kinds below this chance are ignored
EV = {"self": 0, "observed": 1, "certified": 2}
NEED = {"any": 0, "observed": 1, "certified": 2}
GATES = ("skill", "evidence", "cert", "availability", "clearance", "site", "leaving", "capacity_truth", "hard_no")
EPOCH_YEAR = 2027          # leaver "month 1" is January of this year
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def rd(path, default=None):
    if not os.path.exists(path): return default
    with open(path) as f: return json.load(f) if path.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def wr(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)


@functools.lru_cache(None)
def pdate(s):
    """ISO, dd/mm/yyyy (or mm/dd when the second field cannot be a month), yyyymmdd, ddmmyyyy, '27 May 2028', 'May 27, 2028', 'yyyy/mm/dd'."""
    s = str(s or "").strip(); nums = re.findall(r"\d+", s)
    mon = next((MONTHS[w[:3]] for w in re.findall(r"[A-Za-z]+", s.lower()) if w[:3] in MONTHS), None)
    try:
        if len(nums) == 1 and len(nums[0]) == 8: n = nums[0]; y, m, d = (int(n[:4]), int(n[4:6]), int(n[6:])) if int(n[:4]) > 1900 else (int(n[4:]), int(n[2:4]), int(n[:2]))
        elif mon and len(nums) == 2: m, (d, y) = mon, sorted(map(int, nums))
        elif len(nums) == 3 and len(nums[0]) == 4: y, m, d = map(int, nums)
        elif len(nums) == 3: d, m, y = map(int, nums); d, m = (m, d) if m > 12 >= d else (d, m); y += 2000 * (y < 100)
        else: return None
        return dt.date(y, m, d)
    except ValueError: return None


# ---------------------------------------------------------------- company

def capacity_hint(note, person):
    """Recover a missing capacity when the two hours can be matched without wording."""
    if not person or note["kind"] != "checkin": return None
    recorded = person["free_hours"]
    values = [int(v) for v in re.findall(r"\b\d+", note["text"])]
    if len(values) != 2 or recorded not in values: return None
    actual = sum(values) - recorded
    return actual if 0 <= actual <= recorded else None


def load(company_dir, arm="full"):
    co = rd(f"{company_dir}/company.json"); people = {p["id"]: p for p in rd(f"{company_dir}/people.jsonl", [])}
    C = {"dir": company_dir, "arm": arm, "co": co, "P": people, "R": {r["rid"]: r for r in rd(f"{company_dir}/requests.jsonl", [])},
         "hours": {}, "leave": {}, "refuse": set(), "waive": set(), "hum": {}, "fit": None, "evidence": []}
    names = sorted(((p["name"], pid) for pid, p in people.items()), key=lambda x: -len(x[0]))
    hints = {}
    for n in rd(f"{company_dir}/notes.jsonl", []):
        author = n.get("author")
        hint = capacity_hint(n, people.get(author))
        if hint is not None: hints.setdefault(author, set()).add(hint)
        lab, _, val = reader.note(n["text"]).partition("|")
        if lab not in ("capacity", "leaving", "refusal", "waiver"): continue   # rumours and everything else do not count
        pid = n.get("author") or next((i for nm, i in names if nm in n["text"]), None)
        if lab == "waiver":
            for rid in re.findall(r"\bRQ\d+\b", n["text"]):
                C["waive"].update((i, rid) for nm, i in names if nm in n["text"])
        elif pid in people:
            if lab == "capacity": C["hours"][pid] = int(float(val))
            elif lab == "leaving": C["leave"][pid] = int(val)
            else: C["refuse"].add((pid, val))
    # An explicit capacity label outranks a structural hint. Abstain on conflicts.
    for pid, values in hints.items():
        if len(values) == 1: C["hours"].setdefault(pid, next(iter(values)))
    if arm != "off":
        C["hum"] = {r["id"]: r for r in rd(f"{company_dir}/context/human/people_context.jsonl", [])}
        C["fit"] = rd(f"{company_dir}/context/human/style_fit.json")
    ap = f"{company_dir}/context/approver"
    if arm not in ("off", "on"):
        C["evidence"] = rd(f"{ap}/approved_job6.jsonl") or [{"rid": r["key"], "performers": r["value"]} for r in rd(f"{ap}/corrections.jsonl", [])
                                                            if r["job"] == 6 and r["verdict"] == "approve"]
    C["post"] = {}
    return C


def _co(company, arm="off"): return company if isinstance(company, dict) else load(company, arm)


def gate_failures(company, person_id, rid, role="performer"):
    """Every gate the person fails for the request, in GATES order. A reviewer needs one more level and is not held to hours."""
    C = _co(company); p, r = C["P"][person_id], C["R"][rid]; sk = p["skills"].get(r["family"]); need = r["level"] + (role == "reviewer")
    end = (pdate(r["start"]) or dt.date(EPOCH_YEAR, 6, 1)) + dt.timedelta(weeks=r["weeks"]); out = []
    if p["dept"] not in r["pool"] or not sk or sk["level"] < need: out.append("skill")
    if sk and EV[sk["evidence"]] < NEED[r["evidence"]]: out.append("evidence")
    if sk and r["evidence"] == "certified" and EV[sk["evidence"]] >= 2 and (person_id, rid) not in C["waive"]:
        d = pdate(p["certificates"].get(r["family"]))
        if not d or d < end: out.append("cert")
    if role == "performer" and p["free_hours"] < r["hours"]: out.append("availability")
    if p["clearance"] < r["clearance_min"]: out.append("clearance")
    if r["site"] and p["site"] != r["site"]: out.append("site")
    if person_id in C["leave"] and (end.year - EPOCH_YEAR) * 12 + end.month >= C["leave"][person_id]: out.append("leaving")
    if role == "performer" and C["hours"].get(person_id, p["free_hours"]) < r["hours"]: out.append("capacity_truth")
    if (person_id, r["family"]) in C["refuse"]: out.append("hard_no")
    return out


# ---------------------------------------------------------------- ranking

def pool(C, r, role="performer"):
    return [pid for pid in C["P"] if not gate_failures(C, pid, r["rid"], role)]


def reviewers(C, r, team):
    """Someone outside the team, at least as senior, whose skill another person has seen."""
    top = max((C["P"][q]["grade"] for q in team), default=0)
    return [q for q in pool(C, r, "reviewer") if q not in team and C["P"][q]["grade"] >= top
            and C["P"][q]["skills"][r["family"]]["evidence"] != "self"]


def merit(C, pid, r, team, weights):
    """The approver's score for one person, given the people already chosen. The first part is the kit's plain ranking.
    The second part holds proof of skill, task fit, team fit, true hours and growth, in the order of WEIGHTS."""
    p, h = C["P"][pid], C["hum"].get(pid)
    skill, preferred = p["skills"][r["family"]], p["skills"].get(r["preferred_skill"], {"level": 0})
    hours = C["hours"].get(pid, p["free_hours"]) / max(1, r["hours"])
    plain = (40 * min(1, (skill["level"] - r["level"] + 1) / 2) + 15 * preferred["level"] / 5 + 20 * min(1, hours / 1.5)
             + 15 * min(1, p["years_in_dept"].get(r["dept"], 0) / 5) + 10 * p["track_record"])
    task = mates = growth = 0
    if h and C["fit"]:
        style, goal = h["work_style"], h["development_goal"]
        task = C["fit"]["task_fit"][style][r["family"]]
        fits = [C["fit"]["team_fit"][style][C["hum"][q]["work_style"]] for q in team if q in C["hum"]]
        mates = sum(fits) / len(fits) if fits else 0
        growth = 0.6 if goal == r["family"] else 0.3 if goal == r["preferred_skill"] else 0
    return plain + dot(weights, (skill["level"] / 5 * PROOF[skill["evidence"]], task, mates, min(1, hours), growth))


def dot(w, f): return sum(a * b for a, b in zip(w, f, strict=True))


def upskill(C, r, team):
    out = []
    for q in team:
        lv = C["P"][q]["skills"].get(r["preferred_skill"], {}).get("level", 0)
        if lv <= 1: out.append({"person": q, "skill": r["preferred_skill"], "weeks": 8 if lv == 0 else 4})
    return out


def consults(C, kind, people):
    """An HR approver consults when the people come from more than one entity."""
    return kind == "hr" and len({C["P"][q]["entity"] for q in people if q in C["P"]}) > 1


def staff_request(C, r, kind, *, prior=None, fresh=frozenset()):
    """The row an approver of this kind signs. Pick the best person in turn; the highest id wins a tie.
    An approved team stays through monthly events unless a newcomer wins a place."""
    rid, team, remaining = r["rid"], [], pool(C, r)

    def key(pid): return round(merit(C, pid, r, team, WEIGHTS[kind]), 6), pid

    old = prior["performers"] if prior else []
    keep = bool(prior) and len(old) == r["n"] and set(old).issubset(remaining)
    while remaining and len(team) < r["n"]:
        team.append(max(remaining, key=key))
        remaining.remove(team[-1])
    if keep and not fresh.intersection(team): team, training = old, prior["upskill"]
    else: training = upskill(C, r, team)
    reviewer = max(reviewers(C, r, team), default=None, key=key) if r["need_reviewer"] else None
    escalate = len(team) < r["n"] or (r["need_reviewer"] and not reviewer) or any((q, rid) in C["waive"] for q in team)
    return {"rid": rid, "performers": sorted(team), "reviewer": reviewer, "upskill": training,
            "escalate": bool(escalate), "consult": consults(C, kind, [*team, reviewer])}


def team_key(row): return tuple(sorted(row["performers"])), row["reviewer"]


def proposals(C, r, post, **state):
    """One row for each approver kind that is still possible, with its probability."""
    return [(staff_request(C, r, k, **state), p) for k, p in post.items() if p > UNLIKELY]


def expected(row, options):
    """Mean score of a row over the possible approvers, with the weights of the Job 6 scorer."""
    people = {*row["performers"], row["reviewer"]} - {None}
    total = 0
    for other, p in options:
        theirs = {*other["performers"], other["reviewer"]} - {None}
        total += p * (40 * (team_key(row) == team_key(other)) + 20 * (len(people & theirs) / len(people | theirs) if people | theirs else 1)
                      + 5 * (row["escalate"] == other["escalate"]) + 5 * (row["consult"] == other["consult"])
                      + 15 * (row["upskill"] == other["upskill"]))
    return total


def row_for(C, r, post, **state):
    options = proposals(C, r, post, **state)
    best = max((row for row, _ in options), key=lambda row: expected(row, options))
    return {**best, "consult": sum(p for row, p in options if row["consult"]) > 0.5}


# ---------------------------------------------------------------- the approver of each department

def infer_approvers(C):
    """Compare last year's approved rows with the row each kind of approver would sign."""
    miss = collections.defaultdict(lambda: dict.fromkeys(KINDS, 0))
    for e in C["evidence"]:
        r = C["R"].get(e["rid"])
        if not r: continue
        people = [*e["performers"], e.get("reviewer")]
        for k in KINDS:
            row = staff_request(C, r, k)
            miss[r["dept"]][k] += (sorted(e["performers"]) != row["performers"] or e.get("reviewer", row["reviewer"]) != row["reviewer"]
                                   or e.get("upskill", row["upskill"]) != row["upskill"])
            if "consult" in e: miss[r["dept"]][k] += e["consult"] != consults(C, k, people)
    for r in C["R"].values():
        found = miss[r["dept"]]
        chance = {k: MISMATCH ** n for k, n in found.items()}
        C["post"][r["dept"]] = {k: v / sum(chance.values()) for k, v in chance.items()}


def posterior(C, dept):
    if not C["post"]: infer_approvers(C)
    return C["post"][dept]


# ---------------------------------------------------------------- run

def run_job6(company_dir, upstream, out_dir, arm="full"):
    C = load(company_dir, arm)
    rows = [row_for(C, r, posterior(C, r["dept"])) for r in C["R"].values() if r["kind"] == "live"]
    wr(f"{out_dir}/job6.jsonl", rows)
    return rows
