# Team 5: Python reads the names, a small trained model reads the rest

Mukesh, solo, all eight jobs. One model: Qwen2.5-1.5B-Instruct with a LoRA that I trained in 8.5 minutes on a laptop.

## What I built

Practice company D01 has 1,784 notes, 160 rules and 689 work instructions, but most of them are the same few sentences with different names. For example, 17 of the rules say "*rule*: *step* for *process* may not be delegated to software."

So `patterns.py` finds the company's own names in each sentence and masks them. The names and the type of record are usually enough to tell what the sentence says. In D01 that leaves 32 sentence patterns open, and work that the approver already signed settles 12 of those.

The model answers the other 20, with one token each. Is this step reserved for a person, or protected as a control? Is this instruction a clear rule, a judgement or routine work? Which process changes first? Which role ends? What does the new staffing approver want? It can also name the action or the object of an unknown step word, but no hidden company needed that. I trained it on the training companies' own sentences and on 2,031 rewrites of them by two local models.

Plain Python does everything else, in the same order for every company: step words, names, the model's answers, Jobs 1 to 8, then the drafts. It learns the approver's preferences from `context/approver/`.

Three parts of the jobs changed most since Round A:

- **Staffing (Job 6).** I found one scoring rule that repeats all 792 approved teams in the training and practice companies. There are four types of approver, and they differ only in what they value most. Last year's teams show which types are possible for a department. When the rule was finished, I tried it on the 288 approved teams supplied with the hidden companies. It repeats all of them.
- **Logs (Jobs 2, 4 and 7).** The logs round their counts down and mix in small extra records. The code now works out which volumes and error rates could have produced those counts.
- **Duplicate steps (Job 1).** When a checklist lists a step twice, I keep the entry that agrees with the other entities and with the log.

## Results

Practice companies, out of 90:

| full | card_off | on | curve n0 / n3 / n12 | off | untrained |
|---|---|---|---|---|---|
| 87.70 | 87.70 | 79.21 | 79.34 / 79.62 / 79.61 | 74.21 | 6.57 |

`untrained` is the base model alone. It gets one plain instruction per job and the records of one process, request, month or draft at a time. It sees no file from `context/approver/` and no working styles. The other arms all run the same code.

The context is worth 13.5 points: 5.0 from `context/human/`, 8.1 from last year's approved work and 0.4 from the approver's other records. The code never reads the company card.

I also rewrote the same companies in new words. A model that wrote no training data (gpt-oss:20b) wrote the sentences, and I replaced two thirds of the step words. About a fifth of the new step words also appear in the training words.

| Who answers the open questions | Practice | Practice, new words | Training companies, new words |
|---|---|---|---|
| My trained model | 87.70 | 87.70 | 87.82 |
| The same model, not trained | 83.19 | 82.67 | 81.22 |
| No model | 82.45 | 77.91 | 78.39 |
| Every answer correct | 87.70 | 87.70 | 87.82 |

Training adds 5.3 points over Python alone on practice and 9.8 in new words. Without training, the same model adds only 0.7 and 4.8.

On the hidden companies the model uses 41 tokens in and 2 out per company, because the companies share sentence patterns. A company solved alone needs about 350 tokens.

## What I learned

The practice score hid two weaknesses, and I only found them with tests that the kit does not have. In new words, my Round A entry drops to 72.25 on D01, while this entry scores 88.05.

The second one was in the companies with a single job. For Jobs 2 to 8, half of the hidden score comes from companies where the approved earlier jobs are supplied and only one job counts. The practice set has none, so I built some from the known answers. Job 7 fell to 92.0. A rule that starts in a later month was making the solver doubt the rules already in force. After the fix, Job 7 alone scores 97.8. With both halves counted, this entry scores 87.99 on practice and 88.20 on the training companies.

For staffing I first fitted a model with 56 weights, and it was still an approximation. The exact rule is shorter, and it goes wrong only when last year's teams do not show the type of approver.

More training did not help either. Three random seeds gave 36, 36 and 59 wrong answers on the same 810 unseen sentences, so one run proves little. Averaged models made 82 mistakes on unseen patterns where single runs made 105, yet every company score stayed the same. On new step words the averaged model lost three actions and gained three objects, so I kept the first one.

## Limits

- Some of what the approver wants is not in the records. 20 of the 113 departments in the training and practice companies have no process in last year's ranking, so their sponsor's weights are a guess.
- The model is weakest on work instructions. My tag check had rejected the freely written ones, so it trained without them. Copies trained without a third of the patterns got 121 to 155 of 167 unseen instructions right.
- I measured time on an Apple M4 Pro, not on an L4.
- Only the training and practice companies decided what I kept. No hidden text was used for training, labels or rules. While checking the output I saw one answer on a hidden instruction that looks wrong, and I left it as it is.
- The code builds on the organisers' kit and on [my Round A entry](https://github.com/mukeshkbj/cut-the-rework-round-a-team5). That write-up lists where hidden Round A data had influenced the work.
