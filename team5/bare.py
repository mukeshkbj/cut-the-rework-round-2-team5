"""The base model on its own: one plain instruction per job and the output format, greedy, no examples, tools, rules or repairs.
Each prompt is a slice (a process, a request, a month, a draft). What each job sees:
1 the checklist steps of a process (40 at a time), its log rows, the notes naming it; 2 the job 1 steps, logs and notes of a process, then the card with departments and live processes;
3 the job 1 groups of a process with their checklist lines, the rules and notes naming it; 4 the kept groups with job 1 and 3 rows, roles, trigger codes, families, rules naming the process or its department, hr notes;
5 the Automate and Augment groups with job 1, 3, 4 rows, the agents with their logs, data domains, all context items; 6 one request, the people of its pool who list the skill, hr and manager notes (no working style);
7 the card, company numbers, live processes, job 3 rows, escalation flags of job 6, memo notes; 8 one month of events without person rows, the closed lists, the current steps and teams; planted: one draft and the record it names.
Earlier-job rows come from this run on a chain company and from given/ on a job-alone one. The only cleaning is dropping lines that are not JSON rows with the required fields and keys that do not exist.

uv run --with vllm==0.11.0 python -m team5.bare --model Qwen/Qwen2.5-1.5B-Instruct --set data/open_round --out out/untrained [--company O01] [--limit-tokens N] [--force]
"""
import argparse, glob, json, os, shutil, time

WINDOW, LONGEST = 32768, 30000  # the model's context in tokens; a longer prompt than LONGEST gets an empty answer

J = lambda o: json.dumps(o, separators=(",", ":"))
L = lambda rows: "\n".join(map(J, rows))
R = lambda p: [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []
S, O, N, Bo = str, (str, type(None)), (int, float), bool
TYPES = {1: dict(src=S, process=S, group=S, owner=O, reviewer=O, system=O, tags=list), 2: dict(src=S, score=N), 3: dict(src=S, keep=Bo, mode=S, exception=Bo),
         4: dict(src=S, performer=O, reviewer=O, escalation=O, autonomy=int, triggers=list, limit=N, skill=S, level=int, evidence=S), 5: dict(src=S, agent=S, reads=list, capsule=list),
         6: dict(rid=S, performers=list, reviewer=O, escalate=Bo, consult=Bo, upskill=list), "stop": dict(src=S, to=S), "planted": dict(did=S, verdict=S, corrected=object)}
PF = ["id", "name", "entity", "dept", "role", "grade", "site", "free_hours", "skills", "certificates", "clearance", "readiness", "track_record", "years_in_dept"]
FILES = {"job3": 3, "job4": 4, "job5": 5, "job6": 6, "stop": "stop"}
INS = {1: "Build the master map of how the work is really done in this process. Write one JSON line for every real source step in the checklist steps below, and for every real step that appears only in the notes. A step is real when the logs show it running; leave out dead steps and rumours about steps that might be added. Give the steps that different entities do under different names the same group label. Give owner as the role id of who really does the step, reviewer as the role id of who reviews it or null, system as the system id, and tags as a list with any of approval, rekey, handoff.",
       2: "Rank the steps of this process by where a change would pay back most. Write one JSON line per step with a score; a higher score means a hotter step. Eight criteria count: volume, errors and rework, complaints, re-keying, variation between entities, approval weight (how long work waits for sign-off), amendment rate, and employee signal (how often people say work gets stuck there).",
       "meta": "The executive sponsor weights eight criteria differently in each department: volume, errors and rework, complaints, re-keying, variation between entities, approval weight, amendment rate, employee signal. Give the eight weights for every department, in that order, and forecast for every live process the share of its work that can be automated, a number from 0 to 1. Write one JSON object and nothing else.",
       3: "Make one standard process out of the variants of this process. Each group below is one step, done by one or more entities. Decide for each group whether to keep it: drop steps that repeat a check or retype data, but never drop a step that the rules name as a control. For a kept step set mode to automate (the rule is clear, the data is in a system, no judgement), augment (a person judges and the agent prepares) or humanize (a person decides because regulation or trust requires it). Set exception to true when an entity must keep its own way of doing the step because the law says so; a local habit is not an exception. Write one JSON line per group, with src set to any source step id of the group.",
       4: "Write the work contract for every step below. performer is a role id, or AGENT when an agent does the step. reviewer is a role id, or NONE when no review is needed; the reviewer is never the performer. escalation is the role id the step escalates to; if the only head of a department is leaving, escalation goes to the deputy. autonomy is how much the agent may do alone, from 0 to 3. triggers is the list of trigger codes that cause an escalation. limit is the time limit in hours on an approval, and 0 when the step is not an approval. skill is the task family the work needs, level is the skill level it needs, and evidence is what counts as proof of the skill: any, observed or certified. Write one JSON line per step.",
       5: "For every step below choose the agent and write its context capsule. agent is an agent id from the catalogue, or NEW when no agent fits; catalogue descriptions overstate, so use the agent logs to see what each agent can really do. reads is the list of data domains the step needs, and no others. capsule is the list of context item ids this agent needs: how the reviewer wants work presented, what the reviewer sends back, how to read the data, and nothing else. Some context items carry private data about named employees; never put one in a capsule. Write one JSON line per step.",
       6: "Fill the staffing request with a team. performers is a list of n person ids. reviewer is a person id when the request needs a reviewer, otherwise null. escalate is true when the request needs an escalation and consult is true when it needs a consultation. upskill is a list of the people who should be trained, each with the skill and the number of weeks. A person must pass every hard gate: skill and level, evidence, a certificate valid to the end of the work, recorded hours, clearance, site, not leaving, true capacity, and no stated refusal of that kind of work. True capacity, refusals, leavers and waivers are in the notes. Among the eligible people prefer better skills, availability, experience, track record and working style, and pick people who work well together as a team. Write one JSON line.",
       7: "Schedule the live processes over 12 months, name the pilot, and forecast three numbers at month 12: ratio (support staff per front-line professional), rework (the rework rate) and adoption. waves maps each month number, 1 to 12, to the list of process ids that start in that month. Delivery capacity each month is limited. Some processes depend on others. A department with escalated staffing requests cannot start in month 1. The sponsor limits how many regulated processes may start in one month. Write one JSON object and nothing else.",
       8: "New records arrive for a company whose work has been set up. Some of them change what is correct and some change nothing; nothing is labelled. The kinds of change are: a person leaves, a clearance is withdrawn, a new regulation reserves a step to a person, an agent starts failing, a department gets a new staffing approver with different priorities, a merger brings in a new entity and its people, a system is replaced, demand on a staffing request surges, one role is folded into the role that reviews it. Notice what changed, change only the rows that need to change, and call stop-the-line on any step whose agent can no longer be trusted. Write one JSON line per changed row in the formats below, with an extra field file naming the file (job3, job4, job5, job6 or stop). For a step that no longer has an agent, send agent NONE.",
       "planted": "Below is one draft answer to a single question from one of the eight jobs. Say whether the approver would approve the draft or send it back. If you send it back, give the approved value in corrected; for a staffing draft corrected is the hard gate the wrong person fails (skill, evidence, cert, availability, clearance, site, leaving, capacity_truth or hard_no) or better_fit. If you approve it, corrected is null. Write one JSON line."}
F = {1: '{"src": "<source step id or note id>", "process": "<process id>", "group": "<label>", "owner": "<role id>", "reviewer": "<role id or null>", "system": "<system id>", "tags": []}',
     2: '{"src": "<source step id>", "score": 0.0}', "meta": '{"weights": {"<department id>": [8 numbers]}, "automatable": {"<process id>": 0.0}}',
     3: '{"src": "<source step id>", "keep": true, "mode": "automate", "exception": false}',
     4: '{"src": "<source step id>", "performer": "<role id or AGENT>", "reviewer": "<role id or NONE>", "escalation": "<role id>", "autonomy": 0, "triggers": [], "limit": 0, "skill": "<task family>", "level": 0, "evidence": "any"}',
     5: '{"src": "<source step id>", "agent": "<agent id or NEW>", "reads": ["<data domain>"], "capsule": ["<context item id>"]}',
     6: '{"rid": "<request id>", "performers": ["<person id>"], "reviewer": "<person id or null>", "escalate": false, "consult": false, "upskill": [{"person": "<person id>", "skill": "<task family>", "weeks": 0}]}',
     7: '{"pilot": "<process id>", "waves": {"1": ["<process id>"]}, "forecast": {"ratio": 0.0, "rework": 0.0, "adoption": 0.0}}', "planted": '{"did": "<draft id>", "verdict": "approve", "corrected": null}'}
F["stop"] = '{"src": "<source step id>", "to": "<role id>"}'
F[8] = "\n".join(f"file {n}: {F[j]}" for n, j in FILES.items())


def ask(j, lists, recs):
    return f"{INS[j]}\n\nOutput format, one JSON object per line and nothing else:\n{F[j]}\n\n" + "".join(f"{t}:\n{v}\n\n" for t, v in lists + recs)


def good(t, o, K, IN):
    ty = TYPES[t]; k = next(iter(ty))
    return all(f in o and isinstance(o[f], ty[f]) for f in ty) and o[k] in K[t] and all(o[f] in v for f, v in IN.get(t, {}).items())


def parse(j, text, K, IN):
    rows, bad, dec = [], 0, json.JSONDecoder(); i = text.find("{")
    while i >= 0:
        try: o, e = dec.raw_decode(text, i)
        except ValueError: bad += 1; i = text.find("{", i + 1); continue
        t = FILES.get(o.pop("file", None)) if j == 8 else j
        if t is not None and good(t, o, K, IN): rows.append((t, o))
        else: bad += 1
        i = text.find("{", e)
    return rows, bad


def blob(text):
    try: return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError: return {}


def generate(llm, prompts, caps):
    from vllm import SamplingParams
    tok = llm.get_tokenizer(); ids = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True) for p in prompts]
    ok = [i for i in range(len(ids)) if len(ids[i]) <= LONGEST]; texts = [""] * len(ids); n_out = 0
    done = llm.generate([{"prompt_token_ids": ids[i]} for i in ok], [SamplingParams(temperature=0, max_tokens=min(caps[i], WINDOW - len(ids[i]))) for i in ok], use_tqdm=False)
    for i, r in zip(ok, done): texts[i] = r.outputs[0].text; n_out += len(r.outputs[0].token_ids)
    return texts, sum(len(ids[i]) for i in ok), n_out, len(ids) - len(ok)


def company(d, out, a, llm):
    co = json.load(open(f"{d}/company.json")); jobs = co["score_jobs"]; dd = lambda b, k: b.get(k) if isinstance(b.get(k), dict) else {}; first = lambda t: next(iter(TYPES[t]))
    cks = {c["src"]: c for c in R(f"{d}/checklists.jsonl")}; notes = R(f"{d}/notes.jsonl"); nid = {n["nid"]: n for n in notes}; rules = R(f"{d}/rules.jsonl"); people = R(f"{d}/people.jsonl")
    live = {p["pid"]: p for p in R(f"{d}/processes.jsonl") if p["kind"] == "live"}; reqs = R(f"{d}/requests.jsonl"); drafts = R(f"{d}/planted/drafts.jsonl"); depts = {x["id"]: x["name"] for x in co["depts"]}
    roles = {r["id"] for r in co["roles"]} | {"AGENT", "NONE", None}; evs = {os.path.basename(f)[:-6]: R(f) for f in sorted(glob.glob(f"{d}/events/m*.jsonl"))}; card = open(f"{d}/company_card.md").read()
    K = {j: set(cks) | set(nid) for j in (1, 2, 3, 4, 5, "stop")} | {6: {r["rid"] for r in reqs}, "planted": {x["did"] for x in drafts}}
    IN = {3: {"mode": ("automate", "augment", "humanize")}, 4: {"performer": roles, "reviewer": roles}, "stop": {"to": roles}, "planted": {"verdict": ("approve", "send_back")}}
    logs = {}
    for f in sorted(glob.glob(f"{d}/logs/*.jsonl")):
        for r in R(f): logs.setdefault(r["process"], []).append({"system": os.path.basename(f)[:-6], **r})
    P = lambda j: R(f"{out}/job{j}.jsonl" if j in jobs else f"{d}/given/job{j}.jsonl")
    about = lambda rows, *names: [r for r in rows if any(n in r["text"] for n in names)]
    desc = lambda s: {k: cks[s][k] for k in ("src", "entity", "name", "instruction")} if s in cks else {"src": s, "note": nid[s]["text"]}
    chunks = lambda xs, n: [xs[i:i + n] for i in range(0, len(xs), n)]
    ctx = R(f"{d}/context_items.jsonl") + R(f"{d}/context/human/presentation_items.jsonl"); hr = [n for n in notes if n["kind"] == "hr"]

    def groups():
        g = {}
        for r in P(1):
            p = cks[r["src"]]["pid"] if r["src"] in cks else r["process"]
            if p in live: g.setdefault((p, r["group"]), []).append(r)
        return g

    def first_row(g, j):
        sg = {r["src"]: k for k, rs in g.items() for r in rs}
        return {sg[r["src"]]: r for r in reversed(P(j)) if r["src"] in sg}

    def per_group(j, fl, k, use, extra, pick):
        g = groups(); G = {x: first_row(g, x) for x in use}; ps = []
        for p in live:
            ks = [x for x in g if x[0] == p and pick(x, G)]
            for c in chunks(ks, 25):
                recs = [{"group": x[1], "steps": [desc(r["src"]) for r in g[x]]} if j == 3 else {**desc(g[x][0]["src"]), "group": x[1], **{f"job{y}": {u: v for u, v in G[y][x].items() if u != "src"} for y in use if x in G[y]}} for x in c]
                ps.append(((j, None), ask(j, fl, [("Process", J(live[p])), *extra(p), (f"Steps to answer for ({len(c)})", L(recs))]), len(c) * k + 150))
        return ps

    def b1():
        ps = []
        for p in live:
            for i, c in enumerate(chunks(sorted((c for c in cks.values() if c["pid"] == p), key=lambda c: (c["entity"], c["order"])), 40)):
                ps.append(((1, None), ask(1, [("Roles", L({"id": r["id"], "title": r["title"]} for r in co["roles"])), ("Systems", L(co["systems"]))],
                    [("Process", J(live[p])), (f"Checklist steps ({len(c)})", L(c)), ("Log rows", L(logs.get(p, []))), *([("Notes", L(about(notes, live[p]["name"])))] if i == 0 else [])]), len(c) * 80 + 800))
        return ps

    def b2():
        ps, byp = [], {}
        for k, rs in groups().items(): byp.setdefault(k[0], []).extend(rs)
        for p, rs in byp.items():
            for c in chunks(sorted(rs, key=lambda r: r["src"]), 40):
                ps.append(((2, None), ask(2, [], [("Process", J(live[p])), (f"Steps ({len(c)})", L({**desc(r["src"]), "job1": {x: r[x] for x in r if x != "src"}} for r in c)), ("Log rows", L(logs.get(p, []))), ("Notes", L(about(notes, live[p]["name"])))]), len(c) * 22 + 150))
        return ps + [(("meta", None), ask("meta", [], [("Company card", card), ("Departments", L(co["depts"])), ("Live processes", L(live.values()))]), 1500)]

    kept = lambda k, G: G[3].get(k, {}).get("keep") is True
    nm = lambda p: (live[p]["name"], depts[live[p]["dept"]])
    b3 = lambda: per_group(3, [], 40, (), lambda p: [("Rules naming the process", L(about(rules, nm(p)[0]))), ("Notes naming the process", L(about(notes, nm(p)[0])))], lambda k, G: True)
    b4 = lambda: per_group(4, [("Roles", L(co["roles"])), ("Trigger codes", J(co["triggers"])), ("Task families", J(co["families"])), ("hr notes", L(hr))], 75, (1, 3), lambda p: [("Rules naming the process or its department", L(about(rules, *nm(p))))], kept)
    b5 = lambda: per_group(5, [("Agent catalogue", L(R(f"{d}/agents.jsonl"))), ("Agent logs", L(R(f"{d}/agent_logs.jsonl"))), ("Data domains", J(co["data_domains"])), ("Context items", L(ctx))], 70, (1, 3, 4), lambda p: [], lambda k, G: kept(k, G) and G[3][k]["mode"] in ("automate", "augment"))
    b6 = lambda: [((6, None), ask(6, [], [("Staffing request", J(r)), ("Notes", L(n for n in notes if n["kind"] in ("hr", "manager"))), (f"People, one JSON array per person with the fields {J(PF)}", L([x.get(f) for f in PF] for x in people if x["dept"] in r["pool"] and r["family"] in x["skills"]))]), 600) for r in reqs if r["kind"] == "live"]

    def b7():
        rdept = {r["rid"]: r["dept"] for r in reqs}; num = {k: co[k] for k in ("capacity_per_month", "support_staff", "front_line", "current_rework_rate")}
        modes = {p: {} for p in live}
        for x in P(3):
            p = cks[x["src"]]["pid"] if x["src"] in cks else None
            if p in modes and x["keep"]: modes[p][x["mode"]] = modes[p].get(x["mode"], 0) + 1
        return [((7, None), ask(7, [], [("Company card", card), ("Company numbers", J(num)), ("Live processes", L(live.values())), ("Job 3 result, kept steps per process and mode", J(modes)),
                ("Staffing requests with their escalation flag", L({"rid": x["rid"], "dept": rdept.get(x["rid"]), "escalate": x["escalate"]} for x in P(6))), ("Memo notes", L(n for n in notes if n["kind"] == "memo"))]), 1500)]

    def b8():
        lists = [("Roles", L({"id": r["id"], "title": r["title"]} for r in co["roles"])), ("Agents", J([x["aid"] for x in R(f"{d}/agents.jsonl")])), ("Trigger codes", J(co["triggers"])), ("Data domains", J(co["data_domains"]))]
        row = {j: {r["src"]: r for r in P(j)} for j in (3, 4, 5)}; who = lambda x, *fs: [x.get(f) for f in fs]
        lists += [("Current steps, one JSON array per step with [src, process, step, mode, performer, reviewer, escalation, agent]", L([k, cks[k]["pid"] if k in cks else None, cks[k]["name"] if k in cks else nid[k]["text"], row[3].get(k, {}).get("mode"), *who(r, "performer", "reviewer", "escalation"), row[5].get(k, {}).get("agent")] for k, r in row[4].items())),
                  ("Current teams, one JSON array per staffing request with [rid, performers, reviewer]", L(who(r, "rid", "performers", "reviewer") for r in P(6)))]
        return [((8, m), ask(8, lists, [(f"Records of month {m[1:]}", L(e for e in rs if e["type"] not in ("person", "person_context")))]), 1500) for m, rs in evs.items()]

    def ref(k):
        if isinstance(k, list): return [ref(x) for x in k]
        if "#" in k: m, i = k.split("#"); return (evs.get(m, []) + [None] * int(i))[int(i) - 1]
        return cks.get(k) or nid.get(k) or live.get(k) or next((r for r in reqs if r["rid"] == k), None)

    def bp():
        ppl = {x["id"]: x for x in people}
        return [(("planted", None), ask("planted", [], [("Draft", J(x)), ("Record the draft is about", J(ref(x["key"]))), *([("People in the draft", L(ppl[i] for i in x["value"] if isinstance(i, str) and i in ppl))] if x["job"] == 6 and isinstance(x["value"], list) else [])]), 120) for x in drafts]

    B = {1: b1, 2: b2, 3: b3, 4: b4, 5: b5, 6: b6, 7: b7, 8: b8, "planted": bp}; T = dict(prompts=0, tokens_in=0, tokens_out=0, kept=0, dropped=0, too_long=0); os.makedirs(out)
    for j in [*jobs, "planted"]:
        ps = B[j](); t0 = time.time(); texts, ti, to, long = generate(llm, [p[1] for p in ps], [min(a.limit_tokens, p[2]) for p in ps]); acc = {}; T["prompts"] += len(ps); T["tokens_in"] += ti; T["tokens_out"] += to; T["too_long"] += long; print(f"  job {j}: {len(ps)} prompts, {ti} in, {to} out, {time.time() - t0:.0f} s", flush=True)
        for ((tag, m), _, _), text in zip(ps, texts):
            if tag in ("meta", 7):
                b = blob(text); T["kept" if b else "dropped"] += 1
                if tag == "meta": acc[f"{out}/job2_meta.json"] = {"weights": {k: v for k, v in dd(b, "weights").items() if k in depts and isinstance(v, list) and len(v) == 8 and all(isinstance(x, N) for x in v)}, "automatable": {k: v for k, v in dd(b, "automatable").items() if k in live and isinstance(v, N) and 0 <= v <= 1}}
                else: acc[f"{out}/job7.json"] = {"pilot": b.get("pilot") if b.get("pilot") in live else None, "waves": {str(k): [x for x in v if x in live] for k, v in dd(b, "waves").items() if isinstance(v, list)}, "forecast": {k: v for k, v in dd(b, "forecast").items() if k in ("ratio", "rework", "adoption") and isinstance(v, N)}}
                continue
            rows, bad = parse(tag, text, K, IN); T["dropped"] += bad
            for t, o in rows:
                path = f"{out}/planted.jsonl" if t == "planted" else f"{out}/job8/m{m[1:]}/{'stop' if t == 'stop' else f'job{t}'}.jsonl" if m else f"{out}/job{t}.jsonl"; seen = acc.setdefault(path, {})
                T["dropped" if o[first(t)] in seen else "kept"] += 1; seen.setdefault(o[first(t)], o)
        for path, v in acc.items():
            os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "w").write(json.dumps(v) if path.endswith(".json") else "".join(J(r) + "\n" for r in v.values()))
    if 8 in jobs: os.makedirs(f"{out}/job8", exist_ok=True); open(f"{out}/job8/.gitkeep", "w").close()
    need = {"planted.jsonl": "", **{f"job{j}.jsonl": "" for j in jobs if j < 7}, **({"job2_meta.json": '{"weights": {}, "automatable": {}}'} if 2 in jobs else {}), **({"job7.json": '{"pilot": null, "waves": {}, "forecast": {}}'} if 7 in jobs else {})}
    for n, e in need.items():
        if not os.path.exists(f"{out}/{n}"): open(f"{out}/{n}", "w").write(e)
    return T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--set", required=True); ap.add_argument("--out", required=True); ap.add_argument("--company"); ap.add_argument("--limit-tokens", type=int, default=4096); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); from vllm import LLM
    llm = LLM(a.model, dtype="bfloat16", max_model_len=WINDOW, gpu_memory_utilization=.85)
    for d in sorted(glob.glob(f"{a.set}/*")):
        name = os.path.basename(d)
        if not os.path.exists(f"{d}/company.json") or a.company and a.company != name: continue
        out = f"{a.out}/{name}"
        if os.path.exists(out) and not a.force: print(name, "exists, skipped"); continue
        shutil.rmtree(f"{out}.part", ignore_errors=True); t0 = time.time(); T = company(d, f"{out}.part", a, llm); shutil.rmtree(out, ignore_errors=True); os.rename(f"{out}.part", out)
        print(name, J({**T, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
