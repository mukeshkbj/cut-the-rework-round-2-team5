"""Jobs 2 (hotspots) and 7 (transformation plan) for team 5. Stdlib only.

run_job2(company_dir, job1_rows, out_dir, arm, features=None)
run_job7(company_dir, upstream, out_dir, arm)
python -m team5.job27 --set data/dev

Everything that depends on the wording of free text lives in the read_* functions in the READER section,
so a trained reader can replace them one by one. The rest works on what they return.
"""
import argparse, functools, json, math, os, random, re, statistics as st, tempfile
from collections import Counter, defaultdict
from baselines.plain_code import rd, wr
from ctr2.simulate import simulate, outcome
from team5 import reader

# ---------- constants learned from data/train + data/dev (113 departments, 4 distinct sponsor vectors) ----------
# One vector per sponsor: volume, rework, complaints, re-keying, variation, approval wait, amendments, employee signal.
PROFILES = [(0.1, 0.15, 0.35, 0.05, 0.05, 0.2, 0.05, 0.05), (0.05, 0.3, 0.15, 0.05, 0.1, 0.05, 0.25, 0.05),
            (0.3, 0.2, 0.05, 0.15, 0.1, 0.1, 0.05, 0.05), (0.1, 0.1, 0.05, 0.15, 0.1, 0.1, 0.05, 0.35)]
DRAWS = 200                 # random sponsors tried for the departments that have no history
VARIATION_COUNTS = (2, 3, 4, 5, 6)  # largest number of extra ways to do one step seen in a company
REPORT_W = (0.1, 0.2, 0.15, 0.15, 0.1, 0.1, 0.15, 0.05)  # what to state for a department without a history: nearest in L1 to the four vectors
APPETITE_PRIOR = 1          # approved regulated starts per month when the sponsor history is not readable
VOLUME_SCALE = 1.132        # log runs vs true step volume
VOLUME_LEVELS = (40, 120, 300, 800, 2000)  # the only true step volumes in train and dev; each entity logs about 1/entities of them
TOTAL_SCALE = 1.0975        # log runs vs true volume, for processes whose steps we do not know
BAG_MIN, BAG_MARGIN = 1.0, 1.2  # synonym-bag matcher: minimum score and lead over the runner-up
WAIT_LEVELS = (0, 1, 4, 12, 30, 60)  # observed approval wait hours
AUTO_SHARE_PRIOR = 0.287    # mean automatable share over the train and dev companies
MODE_W = {"automate": 1.0, "augment": 0.3, "humanize": 0.0}
APPROVER_ARMS = ("full", "card_off")


def has_approver(arm): return arm in APPROVER_ARMS or arm.startswith(("runs", "curve"))


# ======================= READER: every wording-dependent rule is one of these functions =======================
STOP = set("the a an of to for on in and or at by with from each every this that it is its their then so as be do todo".split())
LAYOUT_SKIP = ("entity", "process")


def read_step_key(text):
    """(action, object) of a step name, log label or note phrase. Either part may be None when the wording is unseen."""
    return reader.pair(str(text))


def read_log_row(row):
    """A log row in any system layout. Field names change per system; the nine fields always follow entity and process in the same order."""
    v = [row[k] for k in row if k not in LAYOUT_SKIP]
    if len(v) < 9: return None
    flag = v[3] in (True, 1, "Y", "y", "yes", "Yes", "true", "True")
    return {"entity": row.get("entity"), "pid": row.get("process"), "label": str(v[0]), "perf": str(v[1]), "appr": v[2], "manual": flag,
            "runs": v[4] or 0, "back": v[5] or 0, "amend": v[6] or 0, "wait": v[7] or 0, "mins": v[8] or 0}


def read_dependency(text, names):
    """(prerequisite_pid, dependent_pid) from a memo, or None. `names` = [(lowercase process name, pid)] longest first."""
    label = reader.note(text)
    if not label.startswith("dep|"): return None
    first = {}
    for pos, pid, n in mentions(text, names): first.setdefault(pid, (pos, pid, n))
    spots = sorted(first.values())
    if len(spots) != 2: return None
    (_, a, _), (_, b, _) = spots
    return (a, b) if label == "dep|a_first" else (b, a)


def read_rule_reserved(text):
    """True when a regulation reserves a step to a person (not a mere 'keep this control' rule)."""
    return reader.rule(text).startswith("reserve|")


def read_instruction_clear(text): return reader.instr(text) == "clear"


def read_instruction_judgement(text): return reader.instr(text) == "judgement"


# ======================= generic helpers =======================
def mentions(text, names):
    """Process names found in text, longest first and never inside a longer name: [(position, pid, name)] by position."""
    t = text.lower(); taken = [False] * len(t); out = []
    for n, pid in names:
        for m in re.finditer(re.escape(n), t) if n in t else ():
            if not any(taken[m.start():m.end()]):
                out.append((m.start(), pid, n)); taken[m.start():m.end()] = [True] * len(n)
    return sorted(out)


@functools.lru_cache(None)
def tokens(text, skip=()):
    out = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in STOP or w in skip: continue
        for suf in ("ing", "ed", "es", "s", "e"):
            if len(w) > 4 and w.endswith(suf): w = w[:-len(suf)]; break
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiouls": w = w[:-1]
        out.add(w)
    return frozenset(out)


def jaccard(a, b): return len(a & b) / len(a | b) if a | b else 0.0


def maj(vals):
    c = Counter(json.dumps(v, sort_keys=True) for v in vals)
    return json.loads(c.most_common(1)[0][0]) if c else None


def mean(xs): xs = list(xs); return sum(xs) / len(xs) if xs else 0.0


class Co:
    """One company, loaded once. `rows1` are job 1 rows (submission format) for the processes we work on."""

    def __init__(self, path, rows1):
        self.path = path
        g = lambda f, d=None: rd(f"{path}/{f}") if os.path.exists(f"{path}/{f}") else d
        self.C = g("company.json"); self.procs = g("processes.jsonl"); self.chk = {s["src"]: s for s in g("checklists.jsonl", [])}
        self.notes = g("notes.jsonl", []); self.rules = g("rules.jsonl", []); self.reqs = g("requests.jsonl", [])
        self.title = {r["id"]: r["title"].lower() for r in self.C["roles"]}
        self.kind = {p["pid"]: p["kind"] for p in self.procs}; self.dept = {p["pid"]: p["dept"] for p in self.procs}
        self.names = sorted(((p["name"].lower(), p["pid"]) for p in self.procs), key=lambda x: -len(x[0]))
        self.rows1 = {r["src"]: r for r in rows1 if "src" in r and r.get("group") is not None}
        self.group_of = {s: r["group"] for s, r in self.rows1.items()}
        self.members = defaultdict(list)
        for s, gid in self.group_of.items(): self.members[gid].append(s)
        self.gpid = {gid: self.rows1[ss[0]]["process"] for gid, ss in self.members.items()}
        said = {n["nid"]: n["text"] for n in self.notes}
        self.step = {s: read_step_key(self.chk[s]["name"] if s in self.chk else said.get(s, "")) for s in self.rows1}
        self._attach_logs()

    def _attach_logs(self):
        """Join every log row to a source step of job 1: the real performer and system first, then how well the label reads like the step's synonyms."""
        self.logs = []
        step_name = lambda s: self.chk[s]["name"] if s in self.chk else ""
        by_ep = defaultdict(list)
        for s, r in self.rows1.items():
            if s in self.chk: by_ep[(self.chk[s]["entity"], r["process"])].append(s)
        keys = {s: read_step_key(step_name(s)) for s in self.chk}
        names = {g: set().union(*[tokens(step_name(s)) for s in ss]) for g, ss in self.members.items()}
        df = defaultdict(Counter)
        for g, bag in names.items(): df[self.gpid[g]].update(bag)
        npg = Counter(self.gpid.values())
        def sim(s, lt):
            g = self.group_of[s]; pid = self.gpid[g]; idf = lambda t: math.log(1 + npg[pid] / df[pid][t]) if df[pid][t] else 0.0
            return sum(idf(t) for t in lt & names[g]) / math.sqrt(1 + sum(idf(t) for t in names[g]))
        for sysd in self.C["systems"]:
            fn = f"{self.path}/logs/{sysd['id']}.jsonl"
            for raw in (rd(fn) if os.path.exists(fn) else []):
                x = read_log_row(raw)
                if not x: continue
                cands = by_ep.get((x["entity"], x["pid"]))
                if not cands: continue
                k = read_step_key(x["label"]); lt = tokens(x["label"])
                score = lambda s: (3.0 * (None not in k and keys[s] == k) + jaccard(lt, tokens(step_name(s))) + sim(s, lt) + 1.5 * (self.rows1[s].get("system") == sysd["id"])
                                   + 1.5 * (self.title.get(self.rows1[s].get("owner")) == x["perf"].lower()))
                cands = None not in k and [s for s in cands if keys[s] == k] or cands
                best = max(cands, key=lambda s: (score(s), s))
                if score(best) < 2.5: continue
                x["src"], x["sys"], x["group"] = best, sysd["id"], self.group_of[best]; self.logs.append(x)

    def process_in(self, text):
        m = mentions(text, self.names); return m[0][1] if m else None

    def locate_note(self, text):
        """Group of the step a note talks about, or None."""
        pid = self.process_in(text)
        if not pid: return None
        gids = [g for g, p in self.gpid.items() if p == pid]
        k = read_step_key(text)
        for _, _, n in mentions(text, self.names): text = re.sub(re.escape(n), " ", text, flags=re.I)
        if None in k: k = read_step_key(text)
        if None not in k:
            hit = [g for g in gids if any(self.step[s] == k for s in self.members[g])]
            return hit[0] if hit else self.best_group(pid, tokens(text), 2 * BAG_MIN, 1.1 * BAG_MARGIN)
        return self.best_group(pid, tokens(text))

    def bags(self):
        """Per group, every word its variants use for it (checklist names and log labels): the company's own synonym list for that step."""
        if not hasattr(self, "_bags"):
            self._bags = {g: set().union(*[tokens(self.chk[s]["name"]) for s in ss if s in self.chk] or [set()]) for g, ss in self.members.items()}
            for x in self.logs: self._bags[x["group"]] |= tokens(x["label"])
            self._df = defaultdict(Counter)
            for g, bag in self._bags.items(): self._df[self.gpid[g]].update(bag)
        return self._bags

    def best_group(self, pid, tt, lo=None, lead=None):
        """The group of process pid whose synonym bag overlaps the phrase most, weighted by how rare each word is among that process's steps."""
        bags = self.bags(); gids = [g for g, p in self.gpid.items() if p == pid]; df = self._df[pid]
        idf = lambda t: math.log(1 + len(gids) / df[t]) if df[t] else 0.0
        sc = sorted(((sum(idf(t) for t in tt & bags[g]) / math.sqrt(1 + sum(idf(t) for t in bags[g])), g) for g in gids), reverse=True)
        return sc[0][1] if sc and sc[0][0] >= (lo or BAG_MIN) and (len(sc) == 1 or sc[0][0] > (lead or BAG_MARGIN) * sc[1][0]) else None


def step_volumes(co):
    """True volume of every step. A step that no log covers gets the average level."""
    runs = defaultdict(list)
    for x in co.logs:
        if x["runs"]: runs[x["group"]].append(x["runs"])
    return {g: estimate_volume(co, runs[g]) if g in runs else mean(VOLUME_LEVELS) for g in co.members}


# ======================= Job 2 =======================
def volume_level(co, runs, rows):
    """True volume of a step from its log rows: the level nearest to the mean runs per row scaled up to all entities."""
    return min(VOLUME_LEVELS, key=lambda v: abs(math.log(v / max(1.0, VOLUME_SCALE * len(co.C["entities"]) * runs / max(1, rows)))))


def estimate_volume(co, runs):
    """The step volume that best explains its log rows. A main row holds 0.6 to 1.4 times one entity's share of the volume.
    About one row in twelve is a small extra record that holds 0.12 to 0.28 times that share."""
    n = len(co.C["entities"])

    def likelihood(volume):
        def chance(r, low, high):
            return max(0, min((r + 1) * n / volume, high) - max(r * n / volume, low)) / (high - low)
        return sum(math.log(max(1e-12, 0.92 * chance(r, 0.6, 1.4) + 0.08 * chance(r, 0.12, 0.28))) for r in runs)

    best = max(VOLUME_LEVELS, key=likelihood)
    return best if any((r + 1) * n > .6 * best and r * n < 1.4 * best for r in runs) else volume_level(co, sum(runs), len(runs))


def main_logs(co, rows, volume):
    """Leave out the small extra records. They have no counts of returned or amended work."""
    return [r for r in rows if (r["runs"] + 1) * len(co.C["entities"]) > .6 * volume] or rows


def rate_percent(rows, field, levels):
    """The whole percentage behind counts that every log row rounds down. Rows can allow several: take their mean."""
    rates = [p for p in levels if all(int(r["runs"] * (p / 100)) == r[field] for r in rows)]
    # A noisy group can mix steps with different rates.
    return mean(rates) if rates else min(levels[-1], max(levels[0], 100 * sum(r[field] for r in rows) / sum(r["runs"] for r in rows)))


def step_features(co):
    """The eight criteria of each step, on the fixed scales that the sponsors share. Variation stays a count of entities
    that work differently. A step that no log covers gets the middle of the scale for volume and rates."""
    logs = defaultdict(list)
    for x in co.logs:
        if x["runs"]: logs[x["group"]].append(x)
    count = {"complaint": Counter(), "stuck": Counter()}
    for n in co.notes:
        about = reader.note(n["text"]).partition("|")[0]
        if about in count: count[about][co.locate_note(n["text"])] += 1
    R = {}
    for g, members in co.members.items():
        volume = rework = amend = 0.5; varied = wait = 0
        if g in logs:
            level = estimate_volume(co, [r["runs"] for r in logs[g]]); rows = main_logs(co, logs[g], level)
            volume = VOLUME_LEVELS.index(level) / (len(VOLUME_LEVELS) - 1)
            rework, amend = (rate_percent(rows, "back", range(1, 31)) - 1) / 29, rate_percent(rows, "amend", range(41)) / 40
            varied = len(co.C["entities"]) - max(Counter(co.rows1[s].get("owner") for s in members).values())
            hours = max(r["wait"] for r in rows)
            wait = WAIT_LEVELS.index(min(WAIT_LEVELS, key=lambda h: abs(h - hours))) / (len(WAIT_LEVELS) - 1)
        R[g] = [volume, rework, min(3, count["complaint"][g]) / 3, mean("rekey" in co.rows1[s]["tags"] for s in members),
                varied, wait, amend, min(3, count["stuck"][g]) / 3]
    return R


def hist_rows(path, f):
    p = f"{path}/context/approver/approved_job{f}.jsonl"; return rd(p) if os.path.exists(p) else []


def hotspot(weights, r, most):
    """Score of one step. Variation is a count of ways to do the step, measured against the company's largest count."""
    return sum(w * x for w, x in zip(weights, r)) - weights[4] * r[4] * (1 - 1 / most)


def learn_profiles(path, co_all, R_all):
    """The sponsor vector of each department (one of the four known) and the company's largest variation count that together best reproduce last year's approved ranking."""
    approved = defaultdict(list)
    for r in hist_rows(path, 2):
        g = co_all.group_of.get(r["src"])
        if g and co_all.kind[co_all.gpid[g]] == "history": approved[g].append(r["score"])
    steps = defaultdict(list)
    for g, scores in approved.items(): steps[co_all.dept[co_all.gpid[g]]].append((R_all[g], mean(scores)))
    steps = {d: known for d, known in steps.items() if len(known) >= 4}
    if not steps: return {}, usual_variation(co_all)
    error = {(d, w, most): sum(min(abs(hotspot(w, r, most) - t), 0.03) for r, t in known) for d, known in steps.items() for w in PROFILES for most in VARIATION_COUNTS}
    most = min(VARIATION_COUNTS, key=lambda m: sum(min(error[d, w, m] for w in PROFILES) for d in steps))
    return {d: min(PROFILES, key=lambda w: error[d, w, most]) for d in steps}, most


def usual_variation(co): return max(3, len(co.C["entities"]) - 1)


def reserved_groups(co):
    """Groups of steps that a regulation reserves to a person."""
    return {g for r in co.rules if r["source"] == "regulation" and read_rule_reserved(r["text"]) for g in [co.locate_note(r["text"])] if g}


def estimate_modes(co, rows3):
    """p(automate) per source step: the given job 3 when there is one, else the learned rule (clear instruction, typed in a system, not reserved: 88%)."""
    manual = {x["src"] for x in co.logs if x["manual"]}; reserved = reserved_groups(co); p = {}
    for s in co.rows1:
        if s in rows3: p[s] = float(rows3[s].get("keep", True) and rows3[s].get("mode") == "automate")
        else: p[s] = 0.88 * (read_instruction_clear(co.chk[s]["instruction"] if s in co.chk else "") and s not in manual and co.group_of[s] not in reserved)
    return p


def reader_blind(co):
    """True when the instruction readers recognise fewer than half of the instructions: the wording is new, so the learned rule cannot be trusted."""
    ins = [co.chk[s]["instruction"] for s in co.rows1 if s in co.chk]
    return mean(read_instruction_clear(i) or read_instruction_judgement(i) for i in ins) < .5


def step_time(co, agg=st.median):
    """One step, one weight: true volume times minutes per run. Steps with no log row get the typical one."""
    lg = defaultdict(list)
    for x in co.logs:
        if x["runs"]: lg[x["group"]].append(x)
    time = {g: estimate_volume(co, [x["runs"] for x in v]) * sum(x["runs"] * x["mins"] for x in v) / max(1, sum(x["runs"] for x in v)) for g, v in lg.items()}
    return time, agg(time.values()) if time else 1.0


def hotspot_order(co, R, prof, most):
    """A score per live step. A department without a sponsor history gets a random known sponsor in every draw. The steps that
    are most often in the top tenth go first, and the mean rank orders the rest."""
    dept = {g: co.dept[p] for g, p in co.gpid.items() if co.kind[p] == "live"}
    unknown = sorted(set(dept.values()) - set(prof)); size = max(1, len(dept) // 10)
    score = {g: [hotspot(w, R[g], most) for w in (PROFILES if d in unknown else [prof[d]])] for g, d in dept.items()}
    if not unknown: return {g: x[0] for g, x in score.items()}
    rng = random.Random(7); hits, rank = Counter(), Counter()
    for _ in range(DRAWS):
        sponsor = dict(zip(unknown, rng.choices(range(len(PROFILES)), k=len(unknown))))
        order = sorted(score, key=lambda g: score[g][sponsor.get(dept[g], 0)])
        hits.update(order[-size:])
        for i, g in enumerate(order): rank[g] += i / DRAWS / len(order)
    top = sorted(score, key=lambda g: (hits[g], rank[g]))[-size:]
    return {g: (rank[g] + (g in top)) / 2 for g in score}


def run_job2(company_dir, job1_rows, out_dir, arm="full", features=None):
    features = features or {}
    live_pids = {p["pid"] for p in rd(f"{company_dir}/processes.jsonl") if p["kind"] == "live"}; live_rows = [r for r in job1_rows if r.get("process") in live_pids]
    approver = has_approver(arm) and os.path.exists(f"{company_dir}/context/approver/approved_job1.jsonl")
    allrows = live_rows + (hist_rows(company_dir, 1) if approver else [])
    co = Co(company_dir, allrows); R = step_features(co)
    prof, most = learn_profiles(company_dir, co, R) if approver else ({}, usual_variation(co))
    gscore = hotspot_order(co, R, prof, most)
    wr(f"{out_dir}/job2.jsonl", [{"src": s, "score": round(gscore[co.group_of[s]], 5)} for s in co.rows1 if co.group_of[s] in gscore])
    pa = estimate_modes(co, features.get("job3") or {}); blind = reader_blind(co) and not features.get("job3"); tm = defaultdict(float); ta = defaultdict(float)
    time, fill = step_time(co)
    for g, ss in co.members.items():
        tm[co.gpid[g]] += time.get(g, fill); ta[co.gpid[g]] += time.get(g, fill) * mean(pa[s] for s in ss)
    pids = [p["pid"] for p in co.procs if p["kind"] == "live"]
    weights = {d["id"]: [round(x, 4) for x in (prof.get(d["id"]) or REPORT_W)] for d in co.C["depts"]}
    wr(f"{out_dir}/job2_meta.json", {"weights": weights, "automatable": {p: round(ta[p] / tm[p], 4) if tm[p] and not blind else AUTO_SHARE_PRIOR for p in pids}})
    return gscore


# ======================= Job 7 =======================
def sponsor_appetite(path, arm):
    p = f"{path}/context/approver/sponsor_history.jsonl"
    if has_approver(arm) and os.path.exists(p):
        ok = [x["regulated_processes_started_in_one_month"] for x in rd(p) if x["verdict"] == "approve"]
        if ok: return max(ok)
    return APPETITE_PRIOR


def uncertain_steps(co, keep, arm):
    """Allow capacity for steps whose removal depends on conflicting or missing evidence."""
    from team5.job345 import FORWARD
    history = {r["src"]: r for r in hist_rows(co.path, 3)} if has_approver(arm) else {}
    mixed, forwards = set(), set()
    approved_drop = False
    for g, sources in co.members.items():
        rekeys = sum("rekey" in co.rows1[s]["tags"] for s in sources)
        if rekeys:
            # A minority of variants need retyping. The original step may survive.
            if 2 * rekeys < len(sources) and not keep[g][0]: mixed.add(g)
            continue
        if not any(s in co.chk and read_step_key(co.chk[s]["name"]) in FORWARD for s in sources):
            continue
        if any(s in history and not history[s]["keep"] for s in sources):
            approved_drop = True
        if not keep[g][0]: forwards.add(g)
    return mixed if approved_drop else mixed | forwards


def build_P(co, up, *, delivery_arm=None):
    """Build nominal inputs, or projected delivery constraints for a specified arm."""
    rows3 = {r["src"]: r for r in up.get("job3", [])}
    live = [p["pid"] for p in sorted(co.procs, key=lambda p: p.get("name", "")) if p["kind"] == "live"]
    keep = {}
    for g, ss in co.members.items():
        rs = [rows3[s] for s in ss if s in rows3]
        keep[g] = (maj([bool(r.get("keep")) for r in rs]) if rs else True, maj([r.get("mode") for r in rs]) if rs else "augment")
    time, fill = step_time(co, mean); volume = step_volumes(co)
    reserved, unmatched, extra = set(), Counter(), set()
    for r in co.rules:
        if r["source"] != "regulation" or not read_rule_reserved(r["text"]): continue
        group = co.locate_note(r["text"])
        if group is not None:
            reserved.add(group)
        elif delivery_arm is not None:
            # A reservation can identify a process even if the reader missed
            # the exact step. Count that obligation only at process level.
            unmatched[co.process_in(r["text"])] += 1
    esc = Counter(q["dept"] for q in co.reqs if q["kind"] == "live" for r in up.get("job6", []) if r["rid"] == q["rid"] and r.get("escalate"))
    if delivery_arm is not None:
        # Earlier jobs supplied by the organizer are already approved.
        if 3 in co.C["score_jobs"]:
            extra = uncertain_steps(co, keep, delivery_arm)
    deps = defaultdict(set)
    for n in co.notes:
        if n["kind"] == "memo":
            d = read_dependency(n["text"], co.names)
            if d and co.kind.get(d[0]) == "live" and co.kind.get(d[1]) == "live": deps[d[1]].add(d[0])
    P = {}
    for pid in live:
        gs = [g for g in co.members if co.gpid[g] == pid and keep[g][0]]
        if not gs: continue
        # Contingency work consumes capacity but earns no extra projected savings.
        workload = gs + [g for g in extra if co.gpid[g] == pid]
        n = len(workload); effort = (n + 3) // 4; e = esc[co.dept[pid]]
        P[pid] = {"value": sum(time.get(g, fill) / 60 * MODE_W.get(keep[g][1], 0.3) for g in gs), "effort": effort, "deps": sorted(deps[pid] & set(live)),
                  "regulated": (sum(g in reserved for g in workload) + unmatched[pid]) * 5 >= n, "earliest": 1 + (0 if e == 0 else 1 if e <= 2 else 2),
                  "volume": sum(volume[g] for g in gs)}
    for pid, p in P.items(): p["deps"] = [d for d in p["deps"] if d in P and d != pid]
    return P


def decode(P, order, cap, ap):
    """Priority order -> waves and finish months, starting each process in the first month it can run without slipping."""
    waves, done, todo = {}, {}, list(order)
    for m in range(1, 13):
        if not todo: break
        c, regs, left = cap, 0, []
        for pid in todo:
            x = P[pid]
            if m >= x["earliest"] and all(done.get(d, 99) < m for d in x["deps"]) and (x["effort"] <= c or c == cap) and not (x["regulated"] and regs >= ap):
                done[pid] = m + (1 if x["effort"] > 3 else 0); c -= min(c, x["effort"]); regs += x["regulated"]; waves.setdefault(str(m), []).append(pid)
            else: left.append(pid)
        todo = left
    return waves, done


def pilot_choice(P, waves):
    if not waves: return None
    med = st.median([x["effort"] for x in P.values()]); first = waves[min(waves, key=int)]
    ok = [p for p in first if not P[p]["deps"] and not P[p]["regulated"] and P[p]["effort"] <= med]
    return max(ok, key=lambda p: (P[p]["value"], P[p]["volume"], -P[p]["effort"])) if ok else None


def search(P, cap, ap, seed=7, iters=3000):
    if not P: return {}
    rnd = random.Random(seed)
    ids = sorted(P, key=lambda p: (-P[p]["value"] / P[p]["effort"], P[p]["earliest"], P[p]["effort"], P[p]["regulated"], -P[p]["volume"]))
    penalty = 0.2 * sum(x["value"] for x in P.values())

    def fit(order):
        w, done = decode(P, order, cap, ap)
        value = sum(P[p]["value"] * max(0, 12 - f) for p, f in done.items())
        return value - (0 if pilot_choice(P, w) else penalty), w

    best, waves = fit(ids)
    if len(ids) == 1: return waves
    for restart in range(3):
        if restart == 0: cur = ids[:]
        elif restart == 1: cur = sorted(ids, key=lambda p: -P[p]["value"])
        else:
            cur = [p for ps in waves.values() for p in ps]
            cur.extend(p for p in ids if p not in cur)
        curf, w = fit(cur)
        if curf > best: best, waves = curf, w
        for it in range(iters):
            order = cur[:]; i, j = rnd.sample(range(len(order)), 2)
            if rnd.random() < .5: order[i], order[j] = order[j], order[i]
            else: order.insert(j, order.pop(i))
            score, w = fit(order)
            if score >= curf or rnd.random() < math.exp((score - curf) / (0.002 * max(1, best) * (1 - it / iters))):
                cur, curf = order, score
                if score > best: best, waves = score, w
    return waves


def forecast_waves(nominal, delivery, cap, ap):
    """Replay the intended waves under delivery constraints, then try to avoid projected slips."""
    if not nominal: return {}, simulate({}, {}, cap, ap)
    waves = search(nominal, cap, ap)
    sim = simulate(delivery, {"waves": waves}, cap, ap)
    if sim["slips"] or not pilot_choice(delivery, waves):
        revised = search(delivery, cap, ap) if delivery != nominal else waves
        if not pilot_choice(delivery, revised):
            # A large process can crowd the only feasible pilot out of wave one.
            # Move an eligible pilot first and repack the remaining priorities.
            order = [p for ps in revised.values() for p in ps]
            order.extend(p for p in delivery if p not in order)
            first = min(revised, key=int, default="1")
            ready = [p for p in order if delivery[p]["earliest"] <= int(first)]
            pilot = pilot_choice(delivery, {first: ready})
            if pilot:
                revised = decode(delivery, [pilot] + [p for p in order if p != pilot], cap, ap)[0]
        replay = simulate(delivery, {"waves": revised}, cap, ap)
        if pilot_choice(delivery, revised) and replay["slips"] <= sim["slips"]:
            waves, sim = revised, replay
    return waves, sim


def run_job7(company_dir, upstream, out_dir, arm="full"):
    g = lambda n: upstream.get(n) if n in upstream else upstream.get(str(n)) or []
    co = Co(company_dir, g(1)); up = {"job3": g(3), "job6": g(6)}
    P = build_P(co, up); cap = co.C["capacity_per_month"]; ap = sponsor_appetite(company_dir, arm)
    delivery = build_P(co, up, delivery_arm=arm)
    waves, sim = forecast_waves(P, delivery, cap, ap)
    history = hist_rows(company_dir, 1) if has_approver(arm) else []
    K = {"support": co.C["support_staff"], "front": co.C["front_line"], "base_rework": co.C["current_rework_rate"],
         "total_volume": total_volume(Co(company_dir, g(1) + history) if history else co)}
    plan = {"pilot": pilot_choice(delivery, waves), "waves": waves, "forecast": outcome(sim, K)}
    wr(f"{out_dir}/job7.json", plan)
    return plan


def total_volume(co):
    """Volume of the whole company: steps we know by their true level, processes we have no steps for by their scaled runs."""
    known = set(co.gpid.values()); runs = 0
    for s in co.C["systems"]:
        fn = f"{co.path}/logs/{s['id']}.jsonl"
        rows = filter(None, map(read_log_row, rd(fn) if os.path.exists(fn) else []))
        runs += sum(x["runs"] for x in rows if x["pid"] not in known)
    return sum(step_volumes(co).values()) + TOTAL_SCALE * runs


# ======================= evaluation on data with answers =======================
def approved_upstream(co_dir):
    """The approved earlier jobs as submission rows (truth + map.json), live processes only. Same shape as given/ in hidden job-alone companies."""
    mp = rd(f"{co_dir}/truth/map.json"); T1, T3, T6 = (rd(f"{co_dir}/truth/job{j}.json") for j in (1, 3, 6))
    live = {p["pid"] for p in rd(f"{co_dir}/processes.jsonl") if p["kind"] == "live"}; exc = set(T3["exceptions"])
    j1 = [{"src": s, "process": v["pid"], "group": v["group"], "owner": v["owner"], "reviewer": v["reviewer"], "system": v["system"], "tags": v["tags"]}
          for s, v in T1.items() if v["real"] and v["pid"] in live]
    j3 = [{"src": s, "keep": T3["rows"][c]["keep"], "mode": T3["rows"][c]["mode"], "exception": s in exc} for s, c in mp["src"].items()
          if c and c in T3["rows"] and mp["cid"][c]["pid"] in live]
    reqs = {q["rid"]: q for q in rd(f"{co_dir}/requests.jsonl")}
    j6 = [{"rid": r, **v} for r, v in T6["rows"].items() if reqs[r]["kind"] == "live"]
    return {1: j1, 3: j3, 6: j6}


def evaluate(data, arm="full", baseline=True, verbose=True):
    from ctr2.score import job2 as score2, job7 as score7
    from baselines import plain_code
    res = []
    for c in sorted(os.listdir(data)):
        co_dir = f"{data}/{c}"
        if not os.path.isdir(co_dir): continue
        mp = rd(f"{co_dir}/truth/map.json"); T2 = rd(f"{co_dir}/truth/job2.json"); T7 = rd(f"{co_dir}/truth/job7.json"); up = approved_upstream(co_dir)
        with tempfile.TemporaryDirectory() as tmp:
            run_job2(co_dir, up[1], f"{tmp}/me", arm, {"job3": {r["src"]: r for r in up[3]}}); run_job7(co_dir, up, f"{tmp}/me", arm)
            row = {"company": c}
            for tag, d in (("me", f"{tmp}/me"), ("base", f"{tmp}/base")):
                if tag == "base":
                    if not baseline: continue
                    plain_code.run(co_dir, d)
                s2, p2 = score2(T2, mp, rd(f"{d}/job2.jsonl"), rd(f"{d}/job2_meta.json"), [])
                s7, p7 = score7(T7, rd(f"{d}/job7.json"), None)
                row[tag] = {"j2": round(s2, 2), "j7": round(s7, 2), "p2": {k: round(v, 3) for k, v in p2.items()},
                            "p7": {k: round(v, 3) if isinstance(v, float) else v for k, v in p7.items() if k in ("value_vs_best_known", "sponsor_checks_passed", "forecast")}}
        res.append(row)
        if verbose: print(c, json.dumps(row), flush=True)
    return res


def summary(res):
    out = {}
    for tag in ("me", "base"):
        rs = [r[tag] for r in res if tag in r]
        if rs: out[tag] = {j: round(mean(r[j] for r in rs), 2) for j in ("j2", "j7")}; out[tag].update({f"p2.{k}": round(mean(r["p2"][k] for r in rs), 3) for k in rs[0]["p2"]}); out[tag].update({f"p7.{k}": round(mean(r["p7"][k] for r in rs), 3) for k in rs[0]["p7"]})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set"); ap.add_argument("--arm", default="full"); ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--company"); ap.add_argument("--out"); ap.add_argument("--job", type=int)
    a = ap.parse_args()
    if a.set:
        res = evaluate(a.set, a.arm, not a.no_baseline)
        print(json.dumps(summary(res), indent=1))
    else:
        co = a.company; g = f"{co}/given"; up = {int(f[3]): rd(f"{g}/{f}") for f in os.listdir(g) if f.startswith("job") and f.endswith(".jsonl")}
        if a.job == 2: run_job2(co, up[1], a.out, a.arm)
        else: run_job7(co, up, a.out, a.arm)
