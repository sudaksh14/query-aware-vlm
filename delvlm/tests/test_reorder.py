"""Importance reordering is function-preserving at full width, and actually changes which units a narrow width keeps."""
import pytest
import torch

from delvlm.elastic import TokenWidthController
from delvlm.reorder import apply_permutation, collect_scores
from test_width_equivalence import DEV, tiny_qwen3


@torch.no_grad()
@pytest.mark.parametrize("n_q,n_kv", [(8, 4), (4, 1)])
def test_reorder_preserves_full_width(n_q, n_kv):
    m = tiny_qwen3(n_q, n_kv)
    ids = torch.randint(0, 97, (2, 16), device=DEV)
    before = m(ids).logits
    ctl = TokenWidthController(m)
    with ctl.width(torch.full((2, 16), 0.5, device=DEV)):
        narrow_before = m(ids).logits
    ctl.widths = None  # widths persist after the block (for checkpoint recomputation); back to full width
    scores = collect_scores(m, lambda: m(ids))
    assert all(s["ffn"].sum() > 0 and s["head"].sum() > 0 for s in scores.values())
    torch.manual_seed(1)
    for s in scores.values():  # random scores so the permutation is non-trivial
        s["ffn"] = torch.rand_like(s["ffn"]); s["head"] = torch.rand_like(s["head"])
    apply_permutation(m, scores)
    ctl.widths = None
    torch.testing.assert_close(m(ids).logits, before, atol=1e-4, rtol=1e-4)
    with ctl.width(torch.full((2, 16), 0.5, device=DEV)):
        narrow_after = m(ids).logits
    assert not torch.allclose(narrow_before, narrow_after, atol=1e-4)
