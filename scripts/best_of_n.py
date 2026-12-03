"""Best-of-N sampling: sample K times, pick first that passes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from glm53_flash.tokenizer import ByteTokenizer
from glm53_flash.tasks import frozen_tasks
from glm53_flash.evaluator import evaluate_source
from glm53_flash.runtime import load_checkpoint, generate_group

N = 16  # samples per task

device = torch.device("cpu")
model = load_checkpoint(Path("runs/pretrain-400/checkpoint-0400"), device)
tok = ByteTokenizer()

total_passed = 0
total_tasks = 0

for task in frozen_tasks("confirm", per_family=8):
    rolls = generate_group(
        model, tok, task,
        group_size=N, max_new_tokens=48,
        temperature=0.8, sample=True, seed=1234,
    )
    
    # Pick first passing completion
    passed = False
    for r in rolls:
        eval_result = evaluate_source(task, task.prompt + r["completion"])
        if eval_result.passed:
            passed = True
            break
    
    total_passed += int(passed)
    total_tasks += 1
    print(f"{task.task_id}: {'PASS' if passed else 'FAIL'} ({sum(1 for r in rolls if evaluate_source(task, task.prompt + r['completion']).passed)}/{N} sampled)")

print(f"\nBest-of-{N}: {total_passed}/{total_tasks} ({100*total_passed/total_tasks:.1f}%)")