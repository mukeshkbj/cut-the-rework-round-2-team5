"""Train the reader: LoRA on the base model, with the loss on the first token of each answer, which is all that team5.infer reads.
Training is repeated for several seeds, and the model is the average of their weights: one seed alone can be 30 answers in 167 better or worse than another.

python -m team5.train_data build out/reader/data
uv run --with torch --with "transformers<5" --with peft python -m team5.train --data out/reader/data --out out/model
"""
import argparse, collections, json, random, time
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from team5.reader import OPTIONS

BASE, TASKS = "Qwen/Qwen2.5-1.5B-Instruct", {t[0]: t for t in OPTIONS}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--base", default=BASE); ap.add_argument("--out", help="where to write the merged model")
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args(); tok = AutoTokenizer.from_pretrained(a.base); tok.padding_side = "left"
    train, valid = ([json.loads(l) for l in open(f"{a.data}/{part}.jsonl")] for part in ("train", "valid"))
    first = {o: tok.encode(o)[0] for os in OPTIONS.values() for o in os}

    def logits(model, rows):
        x = tok([r["prompt"] for r in rows], return_tensors="pt", padding=True).to("cuda")
        with torch.autocast("cuda", torch.bfloat16): return model(**x, logits_to_keep=1).logits[:, -1].float()

    def report(model, **about):
        model.eval(); right, n = collections.Counter(), collections.Counter()
        with torch.no_grad():
            for i in range(0, len(valid), 64):
                for r, s in zip(valid[i:i + 64], logits(model, valid[i:i + 64])):
                    task = TASKS[r["prompt"][0]]; n[task] += 1; right[task] += max(OPTIONS[task], key=lambda o: s[first[o]].item()) == r["completion"]
        print(json.dumps({"data": a.data, **about, "wrong": sum(n.values()) - sum(right.values()), **{t: f"{right[t]}/{n[t]}" for t in OPTIONS if n[t]}}), flush=True)

    total = {}
    for seed in a.seeds:
        random.seed(seed); torch.manual_seed(seed); t0 = time.time()
        model = get_peft_model(AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to("cuda"), LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear"))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01); model.train(); rows = []
        for _ in range(a.steps):
            if len(rows) < a.batch: rows = random.sample(train, len(train))
            batch, rows = rows[:a.batch], rows[a.batch:]
            torch.nn.functional.cross_entropy(logits(model, batch), torch.tensor([first[r["completion"]] for r in batch], device="cuda")).backward(); opt.step(); opt.zero_grad()
        report(model, seed=seed, steps=a.steps, seconds=round(time.time() - t0))
        model = model.cpu().float().merge_and_unload()
        for k, w in model.state_dict().items(): total[k] = total.get(k, 0) + w / len(a.seeds)
        model = opt = None; torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16); model.load_state_dict(total); model.to("cuda"); report(model, seeds=len(a.seeds), steps=a.steps)
    if a.out: model.save_pretrained(a.out); AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)


if __name__ == "__main__":
    main()
