"""What each sentence of a company says, worked out from what it names. The reader decides only what the names leave open.

A note that names a person, a request and a kind of work is a waiver; one that names an entity, a step and a regulation is a
legal exception, in any wording. Five questions stay open. Each goes to the reader once per sentence pattern, with every name
masked, so one answer serves all texts of the pattern in every company:

    GUARD   a regulation on a step      person (a person must do it) or control (it must stay)
    HOW     a step instruction          clear, judge or routine
    FIRST   a memo on two processes     1 or 2: the one that changes first
    MERGED  a memo on two roles         1 or 2: the one that ends
    WANTS   a new staffing approver     proof, hours, growth or style

    settle(view, lex)      write every label to the reader cache; lex is the company's Lexicon
    unsettled(view, sents) the (question, masked pattern) pairs settle needs the reader for
"""
import collections, glob, os, re
from team5 import reader
from team5.job1 import rd

SENTENCE = re.compile(r"(?<=[.!?])\s+")
FULL_NAME = re.compile(r"\b(?=((?:[A-Z]['’])?[A-Z][\w-]+ (?:[A-Z]['’])?[A-Z][\w-]+))")
either = lambda words: "|".join(sorted(map(re.escape, words), key=len, reverse=True)) or r"(?!)"


def masker(view, step, things=()):
    """A function that gives a text's masked form and what stands behind each mask. `step` finds a step named in a text."""
    C = rd(f"{view}/company.json"); events = [r for f in glob.glob(f"{view}/events/m*.jsonl") for r in rd(f)]
    people = {p["name"] for p in rd(f"{view}/people.jsonl") + [r for r in events if r.get("type") == "person"]}
    fams = {f.replace("_", " ") for f in reader.FAMS} | reader.FAMS; domains = {d.replace("_", " ") for d in C["data_domains"]} | set(C["data_domains"])
    first = re.compile(rf"(?<!\w)(?:(?P<PROC>{either(p['name'] for p in rd(f'{view}/processes.jsonl'))})|(?P<FAMILY>{either(f for f in fams if ' ' in f)}))(?!\w)", re.I)
    rest = re.compile("|".join([rf"(?<!\w)(?:(?P<ROLE>{either({r['title'] for r in C['roles']})})|(?P<SYSTEM>{either(s['name'] for s in C['systems'])}|[A-Z]\w+ [A-Z]\w+(?= \(system id))|(?P<DEPT>{either(d['name'] for d in C['depts'])})|(?i:(?P<FAMILY>{either(fams)})|(?P<DOMAIN>(?:{either(domains)})(?= data))|(?P<THING>{either(things)})))(?!\w)",
                                r"(?P<ORG>\b[A-Z]\w+(?= joins the group))", r"(?P<RULE>\b[A-Z]\w+ [A-Z]\w+ \d+\.\d+)", r"\b(?:(?P<REQ>RQ\d+)|(?P<ENTITY>E\d+)|(?P<SYSID>S\d+))\b", r"(?P<NUM>\d+(?:\.\d+)?)"]))

    def names(text):
        out, i = [], 0
        for m in FULL_NAME.finditer(text):
            if m.start() >= i and m[1] in people: out.append((m.start(), m.end(1), "PERSON")); i = m.end(1)
        return out
    finders = [lambda x: [(*m.span(), m.lastgroup) for m in first.finditer(x)], lambda x: [(*m.span(), "STEP") for m in step.finditer(x)], names, lambda x: [(*m.span(), m.lastgroup) for m in rest.finditer(x)]]

    def mask(text):
        parts = [text]
        for find in finders:
            new = []
            for x in parts:
                if isinstance(x, tuple): new.append(x); continue
                i = 0
                for a, b, tag in find(x): new += [x[i:a], (tag, x[a:b])]; i = b
                new.append(x[i:])
            parts = new
        n, out, vals = collections.Counter(), "", {}
        for x in parts:
            if isinstance(x, str): out += x; continue
            k = next((k for k, v in vals.items() if v == x[1] and k.startswith(f"<{x[0]}")), None)
            if not k: n[x[0]] += 1; k = f"<{x[0]}{n[x[0]]}>"; vals[k] = x[1]
            out += k
        return out, vals
    return mask


def records(view):
    """(source, text, author) of every sentence the jobs use, but not the step instructions."""
    for r in rd(f"{view}/notes.jsonl"): yield r["kind"], r["text"], r.get("author")
    for r in rd(f"{view}/rules.jsonl"): yield r["source"], r["text"], None
    for r in rd(f"{view}/context_items.jsonl"): yield "item", r["text"], None
    for f in sorted(glob.glob(f"{view}/events/m*.jsonl")):
        for r in rd(f):
            if r.get("text"): yield r.get("kind") or r.get("source") or r["type"], r["text"], r.get("author")


NOTES = {"checkin", "manager", "memo", "complaint", "hr"}
QUESTION = {"dep": "FIRST", "fold": "MERGED", "approver": "WANTS", "guard": "GUARD"}


def kind_of(source, tags):
    """The kind of fact, from the record's source and the names in it. Kinds in QUESTION are open."""
    has = lambda *ts: all(t in tags for t in ts)
    if source == "item": return "private" if has("PERSON") else "sendback" if has("ROLE", "FAMILY") else "presentation" if has("ROLE") else "howto" if has("DOMAIN") else "irrelevant"
    if source == "sla": return "sla" if has("NUM") else "none"
    if source == "policy": return "review" if has("FAMILY", "ROLE") else "none"
    if source == "regulation": return "guard" if has("STEP") else "none"
    if source == "complaint": return "complaint" if has("STEP") else "none"
    if source == "hr": return "none" if not has("PERSON") else "leaving" if has("NUM") else "clearance"
    if source == "manager": return "waiver" if has("PERSON", "FAMILY") else "none"
    if source == "checkin":
        if has("STEP", "PROC"): return "noteonly" if has("ROLE") else "stuck"
        if has("FAMILY"): return "refusal"
        return "capacity" if tags["NUM"] == 2 and not has("PERSON") else "none"
    if source == "memo":
        if tags["PROC"] == 2 and not has("STEP"): return "dep"
        if has("ENTITY", "STEP"): return "legal" if has("RULE") else "habit"
        if tags["ROLE"] == 2 and not has("PERSON"): return "fold"
        if has("DEPT", "PERSON"): return "approver"
    return "none"


class Sentences:
    """Every text of a company with its kind, its masked pattern and the values behind the masks. Work that gets stuck is on a checklist
    and is mentioned often, so a rare sentence, or one on steps no checklist holds, counts as a rumour."""
    def __init__(self, view, lex):
        self.lex, self.view = lex, view; mask = masker(view, lex.near, lex.obj); rows = {}; seen = collections.defaultdict(set); cut = {}
        for source, text, author in records(view): rows.setdefault(text, (source, author))
        bare = lambda s: re.sub(r"\d>", ">", s)
        for text, (source, _) in rows.items():
            if source not in NOTES: continue
            cut[text] = [(bare(mask(s)[0]), s) for s in SENTENCE.split(text)]
            for m, _ in cut[text]: seen[m].add(source)
        filler = {m for m, ss in seen.items() if len(ss) > 1 and not re.search("<(?!NUM)", m)}
        self.rows = {}
        for text, (source, author) in rows.items():
            core = " ".join(s for m, s in cut[text] if m not in filler) if text in cut else text
            pattern, vals = mask(core); tags = collections.Counter(k[1:-2] for k in vals)
            self.rows[text] = (kind_of(source, tags), pattern, vals, author)
        listed = collections.defaultdict(set); procs = {p["name"].lower(): p["pid"] for p in rd(f"{view}/processes.jsonl")}
        self.chk = rd(f"{view}/checklists.jsonl")
        for s in self.chk: listed[s["pid"]].add(lex.step.get(s["name"]))
        self.at = {t: (procs.get(v.get("<PROC1>", "").lower()), lex.read(v["<STEP1>"])) for t, (_, _, v, _) in self.rows.items() if "<STEP1>" in v}
        odd = collections.defaultdict(list)
        for t, (k, p, _, _) in self.rows.items():
            if k == "stuck": odd[p].append(self.at[t][1] not in listed[self.at[t][0]])
        rumour = {p for p, xs in odd.items() if sum(xs) > len(xs) / 2 or len(xs) * 10 < max(map(len, odd.values()))}
        self.rows = {t: ("none" if k == "stuck" and p in rumour else k, p, v, a) for t, (k, p, v, a) in self.rows.items()}
        self.how = {s["instruction"]: lex.wording[s["instruction"]] for s in self.chk if s["instruction"] in lex.wording}

    def questions(self):
        return sorted({(QUESTION[k], p) for k, p, _, _ in self.rows.values() if k in QUESTION} | {("HOW", p) for p in self.how.values()})


def past_modes(view):
    """{checklist or note id: approved mode} from last year's work and from the approved upstream of a job-alone company."""
    return {r["src"]: r["mode"] for f in ("context/approver/approved_job3.jsonl", "given/job3.jsonl") for r in rd(f"{view}/{f}")}


def approved(view, sents):
    """({question: answer}, {question whose answer is not clear}), both from approved work. A step the approver let an agent
    take is not reserved to a person, and only a clear instruction leads to automation. A rule that arrives in a later month was
    not in force when the work was approved, so it says nothing here."""
    past = past_modes(view); in_force = {r["text"] for r in rd(f"{view}/rules.jsonl")}; modes, by = collections.defaultdict(set), collections.defaultdict(list)
    for s in sents.chk:
        if s["src"] not in past: continue
        modes[(s["pid"], sents.lex.step.get(s["name"]))].add(past[s["src"]])
        if s["instruction"] in sents.how: by[("HOW", sents.how[s["instruction"]])].append(past[s["src"]])
    for t, (k, p, _, _) in sents.rows.items():
        if k == "guard" and t in in_force: by[("GUARD", p)] += modes.get(sents.at[t], ())
    known = {q: "control" if set(ms) - {"humanize"} else "person" for q, ms in by.items() if q[0] == "GUARD" and (len(ms) > 1 or set(ms) - {"humanize"})}
    often = {q: ms for q, ms in by.items() if q[0] == "HOW" and len(ms) >= 5}
    return known | {q: "clear" for q, ms in often.items() if "automate" in ms}, {q for q, ms in often.items() if "automate" not in ms}


def unsettled(view, sents):
    """The questions of a company that its approved work leaves to the reader."""
    known, _ = approved(view, sents)
    return [q for q in sents.questions() if q not in known]


def settle(view, lex):
    sents = Sentences(view, lex); known, unclear = approved(view, sents); put = reader.CACHE.__setitem__
    said = {q: known.get(q) or reader.CACHE.get(q) for q in sents.questions()}; said |= {q: "routine" for q in unclear if said[q] == "clear"}
    hours = {p["id"]: p["free_hours"] for p in rd(f"{view}/people.jsonl")}; fam = lambda v: v["<FAMILY1>"].lower().replace(" ", "_")
    for text, (kind, pattern, v, author) in sents.rows.items():
        got = said.get((QUESTION.get(kind), pattern)); step = sents.at.get(text, (None, None))[1]; at = "|".join(step) if step else "none"
        if kind == "guard": put(("RULE", text), f"{'reserve' if got == 'person' else 'control'}|{at}" if got else "none")
        elif kind == "sla":
            thing = step[1] if step else lex.obj.get(v.get("<THING1>", "").lower())
            put(("RULE", text), f"sla|{thing}|{v['<NUM1>']}" if thing else "none")
        elif kind == "review": put(("RULE", text), f"review|{fam(v)}")
        elif kind in ("private", "sendback", "presentation", "howto", "irrelevant"): put(("CTX", text), kind)
        elif kind in ("complaint", "noteonly", "stuck", "legal", "habit"): put(("NOTE", text), f"{kind}|{at}")
        elif kind in ("refusal", "waiver"): put(("NOTE", text), f"{kind}|{fam(v)}")
        elif kind == "leaving": put(("NOTE", text), f"leaving|{v['<NUM1>']}")
        elif kind == "capacity":
            a, b = int(v["<NUM1>"]), int(v["<NUM2>"]); put(("NOTE", text), f"capacity|{a if hours.get(author) == b else b}")
        elif kind == "dep": put(("NOTE", text), {"1": "dep|a_first", "2": "dep|b_first"}.get(got, "none"))
        elif kind in ("fold", "approver", "clearance"): put(("NOTE", text), f"{kind}|{got}" if got else kind)
        else: put(("NOTE", text), "none"); put(("RULE", text), "none")
    label = {"clear": "clear", "judge": "judgement", "routine": "ordinary"}
    for text, pattern in sents.how.items():
        if got := said.get(("HOW", pattern)): put(("INSTR", text), label[got])
