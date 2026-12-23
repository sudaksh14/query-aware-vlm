"""Metrics of delvlm/fidelity.py (decode fidelity of the width axis)."""
import pytest
import torch

from delvlm.fidelity import key, parse_points, rouge_l, token_kl


def test_rouge_l():
    assert rouge_l("a cat on a mat", "a cat on a mat") == 1.0
    assert rouge_l("", "") == 1.0 and rouge_l("x", "") == 0.0
    # LCS("the cat sat", "the dog sat") = 2 -> P = R = 2/3
    assert rouge_l("The cat sat", "the dog sat") == pytest.approx(2 / 3)
    assert rouge_l("a b", "c d") == 0.0


def test_token_kl_zero_on_identical_and_positive_otherwise():
    torch.manual_seed(0)
    x = torch.randn(5, 50)
    kl, top1 = token_kl(x, x.clone())
    assert torch.allclose(kl, torch.zeros(5), atol=1e-6) and bool((top1 == 1).all())
    y = x + torch.randn(5, 50)
    kl2, _ = token_kl(x, y)
    p, q = torch.softmax(x, -1), torch.softmax(y, -1)
    assert torch.allclose(kl2, (p * (p.log() - q.log())).sum(-1), atol=1e-5)
    assert bool((kl2 > 0).all())


def test_parse_points_rejects_widening():
    both = ("attn", "ffn")
    assert parse_points("1.0/0.5,0.5/0.5") == [(1.0, 0.5, both, None), (0.5, 0.5, both, None)]
    assert parse_points("1.0/0.5:ffn,1.0/0.25:attn") == [(1.0, 0.5, ("ffn",), None), (1.0, 0.25, ("attn",), None)]
    (p,) = parse_points("1.0/0.5@4-7")
    assert p == (1.0, 0.5, both, range(4, 8)) and key(*p) == "1/0.5@4-7"
    with pytest.raises(ValueError):
        parse_points("1.0/0.5:residual")
    with pytest.raises(ValueError):
        parse_points("0.5/1.0")
