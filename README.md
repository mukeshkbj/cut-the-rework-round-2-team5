# Team 5, Cut the Rework 2

One small trained reader and plain Python, for all eight jobs. By Mukesh, solo. Start with [WRITEUP.md](WRITEUP.md). The predictions are in `submission/`. The reader model is [mukeshkbj/ctr2-reader-1.5b-v4](https://huggingface.co/mukeshkbj/ctr2-reader-1.5b-v4).

The company data is not in this repository. From its root, unpack the data from the kit into `data/`:

```
git clone --depth 1 https://github.com/wolfmagdelinic-creator/cut-the-rework-kit.git ../kit
python -c "import zipfile,glob; [zipfile.ZipFile(z).extractall() for z in glob.glob('../kit/round-2/data_*.zip')]"
```

## Run it on any set of companies

The Python part needs no packages (Python 3.10 or later). The reader needs `pip install -r requirements.txt` and runs on an NVIDIA GPU, a Mac or a CPU.

```
python -m team5.infer --model mukeshkbj/ctr2-reader-1.5b-v4 --sets data/open_round --out labels/v4
python -m team5.submit --set data/open_round --labels labels/v4 --out out/submission
```

A ranked entry also needs the `untrained` arm. It runs on an NVIDIA GPU in its own environment:

```
pip install vllm==0.11.0
python -m team5.bare --model Qwen/Qwen2.5-1.5B-Instruct --set data/open_round --out out/untrained
```

Run it before `team5.submit`, and add `--untrained out/untrained` to that command. `labels/v4` must hold answers for every company of the set, so run `team5.infer` first for a new set.

For one company, use `python -m team5.solve --company data/open_round/O01 --arm full --labels labels/v4 --out out/one`.

My answers are in `labels/v4`, so the second command alone rebuilds every folder of my submission except `untrained/`, with no model.

## Train the reader

I trained it on an Apple M4 Pro with mlx-lm 0.32.2, in 8.5 minutes. The sentences that the local models wrote are in `training/`, so no writer model is necessary.

```
python -m team5.train_data build out/reader/data
mlx_lm.lora --config team5/lora.yaml
mlx_lm.fuse --model plain-base --adapter-path out/reader/adapter --save-path out/model
```

`team5/train.py` is a later PyTorch trainer for an NVIDIA GPU. It averages the weights of several seeds. I tested it and did not use it for the submitted reader.

`plain-base` is a copy of Qwen2.5-1.5B-Instruct with another chat template. The top of `team5/train_data.py` tells how to make it.

## What is where

| Path | What it is |
|---|---|
| `team5/lexicon.py` | Works out what each step word means from the company's own checklists and logs |
| `team5/patterns.py` | Works out what each sentence says from the names in it, and lists the questions that stay open |
| `team5/infer.py` | Asks the reader model the open questions, one token per answer |
| `team5/job1.py`, `job27.py`, `job345.py`, `job6.py`, `job8.py`, `planted.py`, `questions.py` | The jobs |
| `team5/solve.py`, `team5/submit.py` | One company and one arm; all companies and all arms |
| `team5/bare.py` | The `untrained` arm: the bare base model, one instruction per job (NVIDIA GPU, `vllm==0.11.0`) |
| `team5/train_data.py`, `team5/step_words.py`, `team5/lora.yaml` | Training rows and training settings for the reader |
| `team5/train.py` | The later trainer, not used for the submitted reader |
| `training/` | The training sentences from qwen3.5:9b and phi4:14b, and the synonyms of step words |
| `team5/rewrite.py` | Rewrites the practice companies in new words, for the hard test |
| `ctr2/`, `baselines/`, `BRIEF.md`, `FORMATS.md`, `JUDGING.md` | The organisers' kit |

Tests: `python -m team5.test_job27`, and the same for `test_job1`, `test_job345`, `test_job6`, `test_job8` and `test_patterns`. They need `data/`.
