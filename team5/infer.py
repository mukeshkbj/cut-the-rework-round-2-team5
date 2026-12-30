"""Ask the reader model every open question of a set of companies, once per sentence pattern, and write answers.jsonl and cost.json.
The model scores the allowed answers of a question and the best one wins, so it writes no free text. --chat gives an untrained model
its own chat format with one plain instruction.

python -m team5.infer --model mukeshkbj/ctr2-reader-1.5b-v4 --sets data/open_round --out labels/v4
"""
import argparse, glob, json, os, tempfile, time
from team5.reader import OPTIONS
from team5.solve import view
from team5.texts import company_texts

PLAIN = {"GUARD": "Does this rule say that a person must do the step, or that the step must stay in the process? Answer person or control.",
         "HOW": "Is this work instruction a clear rule, a matter of judgement, or routine work? Answer clear, judge or routine.",
         "FIRST": "Which process has to change first? Answer 1 or 2.", "MERGED": "Which role ends? Answer 1 or 2.",
         "WANTS": "What does this staffing approver care about most: proof of skill, hours, growth of the person, or working style? Answer proof, hours, growth or style.",
         "ACT": f"This verb names a work step. Which action does it mean? Answer one word of: {', '.join(OPTIONS['ACT'])}.",
         "OBJ": f"This noun names what a work step is done to. Which thing does it mean? Answer one word of: {', '.join(OPTIONS['OBJ'])}."}


class Reader:
    def __init__(self, path, chat=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.chat = torch, chat; self.at = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path); self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32 if self.at == "cpu" else torch.bfloat16).to(self.at).eval()

    def prompt(self, task, text):
        if not self.chat: return self.tok.encode(f"{task[0]} {text}\n")
        return self.tok.encode(self.tok.apply_chat_template([{"role": "system", "content": PLAIN[task]}, {"role": "user", "content": text}], tokenize=False, add_generation_prompt=True))

    def scores(self, task, text):
        """({answer: log-probability of its first token}, tokens in). No two answers of a question start with the same token."""
        ids = self.prompt(task, text)
        with self.torch.no_grad(): lp = self.model(self.torch.tensor([ids], device=self.at)).logits[0, -1].float().log_softmax(-1).cpu()
        return {o: lp[self.tok.encode(o)[0]].item() for o in OPTIONS[task]}, len(ids)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--sets", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--chat", action="store_true")
    ap.add_argument("--arms", nargs="+", default=["full", "on", "off"], help="cost.json counts the first arm; the others add the questions their missing approved work leaves open")
    a = ap.parse_args(); reader = Reader(a.model, a.chat); said, cost = {}, {}; os.makedirs(a.out, exist_ok=True)
    for arm in a.arms:
        for co in sorted(c for s in a.sets for c in glob.glob(f"{s}/*")):
            t0 = time.time()
            with tempfile.TemporaryDirectory() as tmp: need = company_texts(view(co, arm, tmp))
            t1 = time.time(); ask = [q for q in need if q not in said]; used = 0
            for q in ask: scores, n = reader.scores(*q); said[q] = max(scores, key=scores.get); used += n
            if arm == a.arms[0]: cost[os.path.basename(co)] = {"questions": len(need), "new_questions": len(ask), "tokens_in": used, "tokens_out": len(ask), "secs": round(time.time() - t1, 3), "prepare_secs": round(t1 - t0, 3)}
    with open(f"{a.out}/answers.jsonl", "w") as f: f.writelines(json.dumps({"task": t, "text": x, "label": l}) + "\n" for (t, x), l in said.items())
    json.dump(cost, open(f"{a.out}/cost.json", "w"), indent=1)
    print(f"{len(said)} questions, {len(cost)} companies, arm {a.arms[0]}: {sum(c['tokens_in'] for c in cost.values())} tokens in, {sum(c['secs'] for c in cost.values()):.2f} s on {reader.at}")


if __name__ == "__main__":
    main()
