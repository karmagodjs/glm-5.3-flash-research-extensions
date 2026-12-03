from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from .evaluator import completion_is_parseable
from .model import GLM53FlashFromScratch, ModelConfig
from .tasks import CodingTask
from .tokenizer import ByteTokenizer

REPETITION_PENALTY = float(os.environ.get("GLM_REP_PENALTY", "1.0"))
NGRAM_BLOCK = int(os.environ.get("GLM_NGRAM_BLOCK", "0"))
WORD_ONLY_BLOCK = int(os.environ.get("GLM_WORD_ONLY", "0"))


def _is_word_byte(tok, tokenizer):
    if tok < tokenizer.byte_offset:
        return False
    b = tok - tokenizer.byte_offset
    return (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b == 95


def _decode_intervention(next_logits, completions, tokenizer):
    """Repetition penalty + optional word-only no-repeat-n-gram blocking.

    Defaults are a no-op, so existing results remain reproducible.
    """
    if REPETITION_PENALTY != 1.0:
        for row, ids in enumerate(completions):
            for tok in set(ids[-24:]):
                if next_logits[row, tok] > 0:
                    next_logits[row, tok] /= REPETITION_PENALTY
                else:
                    next_logits[row, tok] *= REPETITION_PENALTY
    if NGRAM_BLOCK >= 2:
        n = NGRAM_BLOCK
        for row, ids in enumerate(completions):
            if len(ids) < n:
                continue
            prefix = tuple(ids[-(n - 1) :])
            for i in range(len(ids) - n + 1):
                if tuple(ids[i : i + n - 1]) != prefix:
                    continue
                cand = ids[i + n - 1]
                if WORD_ONLY_BLOCK and not all(
                    _is_word_byte(t, tokenizer) for t in list(prefix) + [cand]
                ):
                    continue
                next_logits[row, cand] = -torch.inf
    return next_logits


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    model: GLM53FlashFromScratch, path: Path, metadata: dict[str, Any]
) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(path)
    path.mkdir(parents=True)
    weights = path / "model.pt"
    torch.save(model.state_dict(), weights)
    (path / "config.json").write_text(
        json.dumps(model.config.to_dict(), indent=2, sort_keys=True) + "\n"
    )
    (path / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return {"path": str(path), "weights_sha256": sha256_file(weights)}


def load_checkpoint(path: Path, device: torch.device) -> GLM53FlashFromScratch:
    config = ModelConfig(**json.loads((path / "config.json").read_text()))
    model = GLM53FlashFromScratch(config).to(device)
    model.load_state_dict(
        torch.load(path / "model.pt", map_location=device, weights_only=True)
    )
    return model


@torch.no_grad()
def generate_group(
    model: GLM53FlashFromScratch,
    tokenizer: ByteTokenizer,
    task: CodingTask,
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    sample: bool,
    seed: int,
) -> list[dict[str, Any]]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    prompt = tokenizer.encode(task.prompt, bos=True)
    if len(prompt) + max_new_tokens > model.config.max_sequence_length:
        raise ValueError("prompt plus generation allowance exceeds context")
    rows = torch.tensor(
        [prompt] * group_size, dtype=torch.long, device=next(model.parameters()).device
    )
    completions: list[list[int]] = [[] for _ in range(group_size)]
    finished = [False] * group_size
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.eval()
    for _ in range(max_new_tokens):
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=rows.is_cuda
        ):
            logits, _ = model(rows)
        next_logits = logits[:, -1, :].float() / temperature
        next_logits[:, [tokenizer.pad_id, tokenizer.bos_id, tokenizer.sep_id]] = (
            -torch.inf
        )
        next_logits = _decode_intervention(next_logits, completions, tokenizer)
        next_tokens = (
            torch.multinomial(
                torch.softmax(next_logits, dim=-1), num_samples=1
            ).squeeze(-1)
            if sample
            else next_logits.argmax(dim=-1)
        )
        appended = []
        for index, token in enumerate(next_tokens.tolist()):
            if finished[index]:
                token = tokenizer.eos_id
            else:
                completions[index].append(token)
                text = tokenizer.decode(completions[index])
                if token == tokenizer.eos_id or completion_is_parseable(task, text):
                    finished[index] = True
            appended.append(token)
        rows = torch.cat(
            [rows, torch.tensor(appended, device=rows.device)[:, None]], dim=1
        )
        if all(finished):
            break
    results = []
    for tokens in completions:
        text = tokenizer.decode(tokens)
        results.append(
            {
                "completion": text,
                "token_ids": tokens,
                "tokens": len(tokens),
                "hit_token_cap": len(tokens) == max_new_tokens
                and (not tokens or tokens[-1] != tokenizer.eos_id),
            }
        )
    return results
