"""Diagnostic: are the 3 failing tasks reachable by sampling?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from glm53_flash.tokenizer import ByteTokenizer
from glm53_flash.tasks import frozen_tasks
from glm53_flash.evaluator import evaluate_source
from glm53_flash.runtime import load_checkpoint, generate_group

TARGETS = {"confirm-list_sum-006", "confirm-list_sum-007", "confirm-reverse-003"}

device = torch.device("cpu")
model = load_checkpoint(Path("runs/pretrain-400/checkpoint-0400"), device)
tok = ByteTokenizer()

for task in frozen_tasks("confirm", per_family=8):
    if task.task_id not in TARGETS:
        continue
    rolls = generate_group(
        model, tok, task,
        group_size=16, max_new_tokens=48,
        temperature=0.8, sample=True, seed=1234,
    )
    passed = sum(
        bool(evaluate_source(task, task.prompt + r["completion"]).passed)
        for r in rolls
    )
    print(f"\n{task.task_id}: {passed}/16 sampled rollouts pass")
    for r in rolls[:4]:
        print("   ", repr(r["completion"]))