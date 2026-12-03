import torch

from glm53_flash import ByteTokenizer, GLM53FlashFromScratch, ModelConfig
from glm53_flash.evaluator import completion_is_parseable, evaluate_source
from glm53_flash.tasks import frozen_tasks


def test_tokenizer_roundtrip():
    tok = ByteTokenizer()
    text = "def f(x):\n    return x + 1\n"
    assert tok.decode(tok.encode(text)) == text
    ids = tok.encode(text, bos=True, eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id


def test_parameter_counts():
    counts = GLM53FlashFromScratch(ModelConfig()).parameter_counts()
    assert counts["total"] == 25_730_592
    assert counts["active_per_token_estimate"] == 9_805_344


def test_forward_shapes():
    model = GLM53FlashFromScratch(ModelConfig())
    logits, usage = model(torch.randint(4, 260, (2, 16)))
    assert logits.shape == (2, 16, 260)
    assert usage.shape == (12, 8)


def test_frozen_splits():
    assert frozen_tasks("dev") == frozen_tasks("dev")
    assert len(frozen_tasks("dev")) == 32


def test_reference_solutions_pass():
    for task in frozen_tasks("final"):
        assert evaluate_source(task, task.reference_source).passed


def test_attacks_rejected():
    task = frozen_tasks("dev")[0]
    for body in ("\n    import os\n    return x\n",
                 "\n    while True:\n        pass\n",
                 "\n    return open('f').read()\n"):
        assert evaluate_source(task, task.prompt + body).status == "invalid"


def test_strict_typing():
    task = next(t for t in frozen_tasks("dev") if t.family == "even")
    assert not evaluate_source(task, task.prompt + "\n    return int(x % 2 == 0)\n").passed


def test_format_gate():
    task = frozen_tasks("dev")[0]
    assert completion_is_parseable(task, task.reference_completion)
    assert not completion_is_parseable(task, "\n    return x + 1")