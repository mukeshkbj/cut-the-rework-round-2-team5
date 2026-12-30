"""Training rows for the reader, all from the 14 training companies: their open questions with the answers from the truth files,
rewordings of those by local open models, sentences written from the meaning of each answer, and step words.

    python -m team5.train_data write qwen3.5:9b 12     reword the open questions (Ollama) into training/<writer>.jsonl
    python -m team5.train_data build out/reader/data   train.jsonl and valid.jsonl for mlx_lm.lora with team5/lora.yaml

The rows hold a plain prompt and one word. mlx-lm puts prompts through the model's chat template, so train on a copy of the base
model whose tokenizer_config.json has chat_template "{% for m in messages %}{{ m['content'] }}{% endfor %}", and restore the
original tokenizer files after mlx_lm.fuse."""
import collections, glob, json, os, random, re, sys
from team5 import gold, patterns, reader
from team5.job1 import rd
from team5.lexicon import Lexicon
from team5.rewrite import ASK, SLOT, chat, fillers, lines, slug

OUT, TRAIN = "training", sorted(glob.glob("data/train/*"))
GOLD = {"reserve": "person", "control": "control", "clear": "clear", "judgement": "judge", "ordinary": "routine", "dep|a_first": "1", "dep|b_first": "2"}
STYLE = {"tech": "proof", "wfm": "hours", "hr": "growth", "pm": "style"}
MEANING = {
    ("GUARD", "person"): ("a regulation (<RULE1>) says that only a human being may do <STEP1> in the process <PROC1>; no software, robot or AI agent may do it or decide it", ("<RULE1>", "<STEP1>", "<PROC1>")),
    ("GUARD", "control"): ("a regulation (<RULE1>) says that <STEP1> is a required check in the process <PROC1>, so the process may never leave it out", ("<RULE1>", "<STEP1>", "<PROC1>")),
    ("HOW", "clear"): ("a work instruction for a step on the <THING1> in which a fixed, objective test gives the outcome: conditions are met or not met, with no opinion involved", ("<THING1>",)),
    ("HOW", "judge"): ("a work instruction for a step on the <THING1> in which the worker must use personal judgement, because the outcome depends on circumstances", ("<THING1>",)),
    ("HOW", "routine"): ("a work instruction that only says to do the step on the <THING1> in the usual way the team does it, with no test and no judgement mentioned", ("<THING1>",)),
    ("FIRST", "1"): ("a planning memo says that the redesign of <PROC1> has to be finished before the redesign of <PROC2> can start", ("<PROC1>", "<PROC2>")),
    ("MERGED", "1"): ("a memo says that the job title <ROLE1> no longer exists and everyone who held it now holds the title <ROLE2>", ("<ROLE1>", "<ROLE2>")),
    ("MERGED", "2"): ("a memo says that the job title <ROLE1> takes in everyone who held the title <ROLE2>, and that <ROLE2> is closed; every sentence names <ROLE1> before <ROLE2>", ("<ROLE1>", "<ROLE2>")),
    ("WANTS", "proof"): ("<PERSON1> now approves staffing for <DEPT1> and cares most about certificates and observed evidence of skill", ("<PERSON1>", "<DEPT1>")),
    ("WANTS", "hours"): ("<PERSON1> now approves staffing for <DEPT1> and cares most about who really has free hours and capacity", ("<PERSON1>", "<DEPT1>")),
    ("WANTS", "growth"): ("<PERSON1> now approves staffing for <DEPT1> and cares most about how the assignment develops the person's career and skills", ("<PERSON1>", "<DEPT1>")),
    ("WANTS", "style"): ("<PERSON1> now approves staffing for <DEPT1> and cares most about whether the person's way of working fits the task", ("<PERSON1>", "<DEPT1>"))}
IMAGINE = """You write short internal records for a simulated company. Tags such as <STEP1>, <PROC1>, <PERSON1>, <RULE1> stand for names: <STEP..> is an activity in -ing form ("checking the invoice"), <PROC..> is the name of a process, <THING..> is a document or object, <RULE..> is the name of a regulation, <DEPT..> is a department.
The user describes a fact. Write 10 different sentences (or pairs of short sentences) that a real employee, manager or lawyer could write to state that fact. Every one must use each tag of the fact, unchanged. Make them as different from each other as you can: vary length, word order, vocabulary and tone, and avoid the words of the description. Reply with the 10 records, one per line, no numbering and no comments."""
WORD_REPEATS, FILLER_SHARE = 3, 0.1


def known():
    """{(question, masked pattern): answer} for the training companies, from their truth files and the training templates."""
    out = {}
    for c in TRAIN:
        reader.CACHE.clear(); s = patterns.Sentences(c, Lexicon(c)); events = [e for es in json.load(open(f"{c}/truth/job8.json"))["events"].values() for e in es]
        new = {e[1]: STYLE[e[2]] for e in events if e[0] == "approver"}; ends = {e[1] for e in events if e[0] == "conflict"}
        title, dept = {r["title"]: r["id"] for r in rd(f"{c}/company.json")["roles"]}, {d["name"]: d["id"] for d in rd(f"{c}/company.json")["depts"]}
        for t, (k, p, v, _) in s.rows.items():
            if k == "guard": out[("GUARD", p)] = GOLD[gold.rule(t).split("|")[0]]
            elif k == "dep": out[("FIRST", p)] = GOLD[gold.note(t)]
            elif k == "fold": out[("MERGED", p)] = "1" if title[v["<ROLE1>"]] in ends else "2"
            elif k == "approver": out[("WANTS", p)] = new[dept[v["<DEPT1>"]]]
        for t, p in s.how.items(): out[("HOW", p)] = GOLD[gold.instr(t)]
    return out


def in_order(text, answer):
    """Number each kind of tag by first mention, as the solver does, and move a 1 or 2 answer along."""
    new, n = {}, collections.Counter()
    for tag in SLOT.findall(text):
        if tag not in new: n[tag[1:-2]] += 1; new[tag] = f"<{tag[1:-2]}{n[tag[1:-2]]}>"
    if answer in ("1", "2"): answer = next(new[t][-2] for t in new if t in (f"<PROC{answer}>", f"<ROLE{answer}>"))
    return SLOT.sub(lambda m: new[m[0]], text), answer


def ask_for(model, system, text, tags, seeds, enough):
    """Different sentences from one writer that use every tag."""
    good = set()
    for seed in seeds:
        good |= {t for t in lines(chat(model, system, text, seed)) if set(SLOT.findall(t)) == set(tags) and t.lower() != text.lower() and len(t) < 400}
        if len(good) >= enough: break
    return sorted(good)


def write(model, n):
    """Goes on where an earlier run stopped."""
    os.makedirs(OUT, exist_ok=True); path = f"{OUT}/{slug(model)}.jsonl"; done = {(r["task"], r["old"]) for r in rd(path)}
    todo = [(q, old, a, ASK.format(n=10), old, SLOT.findall(old), range(1, 7)) for (q, old), a in sorted(known().items())] + [(q, f"meaning {a}", a, IMAGINE, fact, tags, range(1, 9)) for (q, a), (fact, tags) in MEANING.items()]
    with open(path, "a") as f:
        for q, old, answer, system, text, tags, seeds in todo:
            if (q, old) in done: continue
            for t in ask_for(model, system, text, tags, seeds, n if seeds.stop == 7 else 3 * n):
                new, a = in_order(t, answer); f.write(json.dumps({"task": q, "old": old, "text": new, "label": a}) + "\n")
            f.flush()
    print("wrote", model, len(rd(path)), flush=True)


def build(out, hold=0):
    """hold > 0 keeps every third pattern of each question, with its rewordings, for a test of unseen sentences."""
    rnd = random.Random(0); have = known(); held = {k for q in reader.OPTIONS for i, k in enumerate(sorted(k for k in have if k[0] == q)) if hold and i % 3 == hold - 1}
    rows = [{"task": q, "old": p, "text": p, "label": a} for (q, p), a in have.items() for _ in range(5)] + [r for f in sorted(glob.glob(f"{OUT}/*.jsonl")) for r in rd(f)]
    extra = sorted(fillers()); parts = {"train": [], "valid": []}
    for r in rows:
        text = r["text"]
        if rnd.random() < FILLER_SHARE: x = rnd.choice(extra).replace("<NUM>", "3"); text = rnd.choice((f"{text} {x}", f"{x} {text}"))
        parts["valid" if (r["task"], r["old"]) in held else "train"].append((r["task"], text, r["label"]))
    more = json.load(open(f"{OUT}/step_words.json"))
    for q in ("ACT", "OBJ"):
        by = collections.defaultdict(list)
        for w, l in reader.V[q.lower()].items(): by[l].append(w)
        for l, ws in by.items():
            ws += [w for x in more[q.lower()].get(l, ()) for w in ([x] if q == "OBJ" else x) if w not in ws]
            for i, w in enumerate(ws): parts["valid" if hold and i % 3 == hold - 1 else "train"] += [(q, w, l)] * (1 if hold and i % 3 == hold - 1 else WORD_REPEATS)
    if not parts["valid"]: parts["valid"] = rnd.sample(parts["train"], 200)
    os.makedirs(out, exist_ok=True)
    for name, rs in parts.items():
        rnd.shuffle(rs)
        with open(f"{out}/{name}.jsonl", "w") as f: f.writelines(json.dumps({"prompt": f"{t[0]} {x}\n", "completion": l}) + "\n" for t, x, l in rs)
        print(name, len(rs), dict(collections.Counter(t for t, _, _ in rs)))


if __name__ == "__main__":
    if sys.argv[1] == "write": write(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "build": build(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else: [print(*k, "->", a) for k, a in sorted(known().items())]
