"""Rows to ask the approver about (questions.jsonl). An asked row earns the approved answer and costs half a row's credit, so only rows that are
likely wrong are worth it. The threshold was set on data/train and kept because dev rose too.

    reset()                    before a company's jobs run
    questions(jobs) -> rows    after them: [{"job": 4, "key": src}]
"""
from team5 import job345

UNSURE_MIN = 3   # job 4: unsettled approver preferences that would each change the row


def reset():
    for j in job345.UNSURE: job345.UNSURE[j] = {}


def questions(jobs):
    return [{"job": 4, "key": src} for src, n in job345.UNSURE[4].items() if n >= UNSURE_MIN] if 4 in jobs else []
