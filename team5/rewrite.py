"""New wordings for the sentences of the training and practice companies, written by local open models.

A fact sentence becomes a template: names, steps, ids and numbers are placeholders. A writer model rewords each template, and
a rewording counts only when it keeps every placeholder. render makes the hard test: copies of whole companies with new sentences,
step words, log fields and process ids. team5.train_data uses other writers for the training rows.

    python -m team5.rewrite write gpt-oss:20b 4            write team5/rewrites/gpt-oss-20b.jsonl (Ollama)
    python -m team5.rewrite render gpt-oss-20b data/dev out/hard/dev
"""
import collections, glob, json, os, random, re, shutil, sys, urllib.request
from team5 import patterns, reader
from team5.gold import STEP
from team5.job1 import rd
from team5.lexicon import Lexicon, pattern
from team5.solve import wr

COMPANIES = sorted(glob.glob("data/train/*") + glob.glob("data/dev/*"))
HERE = os.path.join(os.path.dirname(__file__), "rewrites")
SENTENCE, SLOT = re.compile(r"(?<=[.!?])\s+"), re.compile(r"<[A-Z]+\d>")
TEXTS = {"notes": ("NOTE", "text"), "rules": ("RULE", "text"), "context_items": ("CTX", "text"), "checklists": ("INSTR", "instruction"), "context/human/presentation_items": ("CTX", "text")}
ASK = """You reword sentences from a company's internal records. Tags such as <STEP1>, <PROC1>, <PERSON1>, <ROLE1>, <NUM1> stand for names and numbers: <STEP..> is an activity in -ing form ("checking the invoice"), <PROC..> is the name of a process, <THING..> is a document or object, <FAMILY..> is a kind of work, <RULE..> is the name of a regulation, <ENTITY..> is a business unit.
Give {n} rewordings of the sentence. Each one must state exactly the same fact, keep who does what to whom, and use every tag, unchanged. Change the words and the sentence structure as much as you can: do not reuse the main verbs or nouns of the original. Vary the style from formal to casual. Reply with the {n} rewordings, one per line, no numbering and no comments."""


def all_rows(c):
    """(path, rows, task, field) for every file of a company that holds sentences."""
    for f, (task, field) in TEXTS.items():
        if os.path.exists(f"{c}/{f}.jsonl"): yield f"{f}.jsonl", rd(f"{c}/{f}.jsonl"), task, field
    for f in sorted(glob.glob(f"{c}/events/m*.jsonl")): yield f"events/{os.path.basename(f)}", rd(f), "EVENT", "text"


def fillers():
    """Masked sentences that three or more kinds of record share."""
    seen = collections.defaultdict(set)
    for c in COMPANIES:
        mask = patterns.masker(c, STEP, reader.V["obj"])
        for n in rd(f"{c}/notes.jsonl"):
            for s in SENTENCE.split(n["text"]): seen[re.sub(r"\d>", ">", mask(s)[0])].add(n["kind"])
    return {s for s, ks in seen.items() if len(ks) >= 3 and not re.search("<(?!NUM)", s)}


def chunks(text, mask, drop):
    """[(is filler, raw text)]: the fact sentences of a text stay together as one chunk."""
    out = []
    for s in SENTENCE.split(text):
        f = re.sub(r"\d>", ">", mask(s)[0]) in drop
        if out and not f and not out[-1][0]: out[-1] = (False, f"{out[-1][1]} {s}")
        else: out.append((f, s))
    return out


def templates():
    drop, count = fillers(), collections.Counter()
    for c in COMPANIES:
        mask = patterns.masker(c, STEP, reader.V["obj"])
        for _, rows, task, field in all_rows(c):
            for r in rows:
                if r.get(field):
                    for f, s in chunks(r[field], mask, drop): count[("FILLER" if f else task, mask(s)[0])] += 1
    return count


def chat(model, system, text, seed, heat=1.0):
    body = {"model": model, "stream": False, "options": {"temperature": heat, "seed": seed, "num_ctx": 4096}, "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
    if model.startswith("gpt-oss"): body["think"] = "low"
    elif model.startswith("qwen3"): body["think"] = False
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"]


def lines(reply): return [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).strip().strip('"') for l in reply.replace("**", "").splitlines() if l.strip()]
def slug(model): return re.sub(r"[^a-z0-9.]+", "-", model.lower())


def write(model, n):
    os.makedirs(HERE, exist_ok=True); path = f"{HERE}/{slug(model)}.jsonl"; done = {(r["task"], r["old"]) for r in rd(path)} if os.path.exists(path) else set()
    todo = [k for k, c in sorted(templates().items()) if k not in done]; kept = 0
    with open(path, "a") as f:
        for task, old in todo:
            good = []
            for seed in (1, 2, 3):
                good += [t for t in lines(chat(model, ASK.format(n=n), old, seed)) if set(SLOT.findall(t)) == set(SLOT.findall(old)) and t not in good and t.lower() != old.lower() and len(t) < 3 * len(old) + 40]
                if len(good) >= n: break
            for t in good[:n]: f.write(json.dumps({"task": task, "old": old, "new": t}) + "\n")
            f.flush(); kept += len(good[:n])
    print(model, "templates", len(todo), "rewordings", kept, flush=True)


def swaps(company, share):
    """{old step word: new word} for one company, from step_words.json; a verb brings its -ing form along."""
    new = json.load(open(os.path.join(os.path.dirname(__file__), "step_words.json"))); rnd = random.Random(os.path.basename(company)); out = {}
    for kind in ("act", "obj"):
        by = collections.defaultdict(list); words = list(reader.V[kind])
        for w in words[::2] if kind == "act" else sorted(set(words) - set(reader.V["act"])): by[reader.V[kind][w]].append(w)
        for c, olds in by.items():
            fresh = rnd.sample(new[kind][c], len(new[kind][c]))
            for w in olds:
                if w in out or not fresh or rnd.random() >= share: continue
                n = fresh.pop()
                if kind == "act": out[w], out[words[words.index(w) + 1]] = n
                else: out[w] = n
    return out


def render(name, company, dst, share=2 / 3):
    """A copy of a company in new words: sentences from rewrites/<name>.jsonl, new step words, new log fields and process numbers in a new order."""
    rnd = random.Random(os.path.basename(company)); mask = patterns.masker(company, STEP, reader.V["obj"]); drop, new = fillers(), collections.defaultdict(list); word = swaps(company, share); missed = 0
    for r in rd(f"{HERE}/{name}.jsonl"): new[(r["task"], r["old"])].append(r["new"])
    pick = {k: rnd.choice(v) for k, v in sorted(new.items())}; find = pattern(word) if word else re.compile("(?!)")
    swap = lambda text: find.sub(lambda m: (w[0].upper() + w[1:] if m[0][0].isupper() else w) if (w := word.get(m[0].lower())) else m[0], text)
    shutil.rmtree(dst, ignore_errors=True); shutil.copytree(company, dst)
    for f, rows, task, field in all_rows(company):
        for r in rows:
            if not r.get(field): continue
            out = []
            for is_filler, s in chunks(r[field], mask, drop):
                old, vals = mask(s); t = pick.get(("FILLER" if is_filler else task, old), old); missed += t == old
                for k, v in vals.items(): t = t.replace(k, swap(v) if k[1:3] in ("ST", "TH") else v)
                out.append(t[:1].upper() + t[1:])
            r[field] = " ".join(out)
            if f == "checklists.jsonl": r["name"] = swap(r["name"])
        wr(f"{dst}/{f}", rows)
    for f in glob.glob(f"{dst}/logs/*.jsonl"):
        wr(f, [{k if k in ("entity", "process") else f"col_{i}": swap(v) if i == 2 else v for i, (k, v) in enumerate(r.items())} for r in rd(f)])
    pids = sorted(p["pid"] for p in rd(f"{company}/processes.jsonl")); mixed = dict(zip(pids, rnd.sample(pids, len(pids))))
    for f in glob.glob(f"{dst}/**/*.json*", recursive=True):
        text = re.sub(r"\bPR\d+\b", lambda m: mixed.get(m[0], m[0]), open(f).read()); open(f, "w").write(text)
    return missed


if __name__ == "__main__":
    if sys.argv[1] == "count": t = templates(); print(collections.Counter(k[0] for k in t)); [print(n, *k) for k, n in sorted(t.items())]
    elif sys.argv[1] == "write": write(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "render":
        for co in sorted(glob.glob(f"{sys.argv[3]}/*")): print(os.path.basename(co), "sentences kept in the old words:", render(sys.argv[2], co, f"{sys.argv[4]}/{os.path.basename(co)}"), flush=True)
