"""Head architecture and the InfoNCE losses in train_stage1.py."""
import math

import pytest
import torch
import torch.nn.functional as F

import train_stage1 as t1

DIM = 32


@pytest.fixture
def heads():
    torch.manual_seed(0)
    return t1.CLMHeads(DIM)


def test_heads_output_unit_vectors(heads):
    z = heads.state_head(torch.randn(5, DIM))
    assert z.shape == (5, 512)
    assert torch.allclose(z.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_logit_scale_starts_at_clip_temperature_and_is_capped(heads):
    assert heads.scale().item() == pytest.approx(1 / 0.07, rel=1e-5)
    with torch.no_grad():
        heads.logit_scale.fill_(math.log(1000.0))
    assert heads.scale().item() == pytest.approx(100.0)


def test_contrastive_matches_symmetric_cross_entropy(heads):
    s, a = torch.randn(6, DIM), torch.randn(6, DIM)
    doc = torch.arange(6)  # all different documents: no masking
    loss, hits = t1.contrastive(heads, s, a, doc)
    logits = heads.scale() * heads.state_head(s) @ heads.action_head(a).T
    target = torch.arange(6)
    expected = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    assert hits == (logits.argmax(1) == target).sum().item()


def test_contrastive_masks_other_answers_from_the_same_document(heads):
    s, a = torch.randn(4, DIM), torch.randn(4, DIM)
    same_doc = torch.tensor([0, 0, 1, 1])
    loss_masked, _ = t1.contrastive(heads, s, a, same_doc)
    loss_plain, _ = t1.contrastive(heads, s, a, torch.arange(4))
    # masking removes negatives, so the loss can only go down
    assert loss_masked.item() < loss_plain.item()
    # with every pair in one document except itself masked, each row has only its positive: zero loss
    loss_one_doc, hits = t1.contrastive(heads, s, a, torch.zeros(4, dtype=torch.long))
    assert loss_one_doc.item() == pytest.approx(0.0, abs=1e-6)
    assert hits == 4


def test_hard_negatives_with_zero_count_equal_plain_loss(heads):
    s, a, doc = torch.randn(5, DIM), torch.randn(5, DIM), torch.arange(5)
    neg = torch.randn(5, 3, DIM)
    plain, _ = t1.contrastive(heads, s, a, doc)
    padded, _ = t1.contrastive_hn(heads, s, a, doc, neg, torch.zeros(5, dtype=torch.long), weight=2.0)
    assert padded.item() == pytest.approx(plain.item(), rel=1e-5)


def test_hard_negatives_raise_the_loss_and_weight_counts_them_more(heads):
    s, a, doc = torch.randn(5, DIM), torch.randn(5, DIM), torch.arange(5)
    neg, cnt = torch.randn(5, 3, DIM), torch.full((5,), 3)
    plain, _ = t1.contrastive(heads, s, a, doc)
    w1, _ = t1.contrastive_hn(heads, s, a, doc, neg, cnt, weight=1.0)
    w4, _ = t1.contrastive_hn(heads, s, a, doc, neg, cnt, weight=4.0)
    assert plain.item() < w1.item() < w4.item()


def test_is_validation_is_deterministic_and_about_one_percent():
    ids = [f"doc-{i}" for i in range(20000)]
    picked = [i for i in ids if t1.is_validation(i)]
    assert picked == [i for i in ids if t1.is_validation(i)]
    assert 0.007 < len(picked) / len(ids) < 0.013
    assert t1.is_validation(123) == t1.is_validation("123")  # keyed on the string form


def test_parse_schedule():
    assert t1.parse_schedule("2:1e-3,1:3e-5") == [1e-3, 1e-3, 3e-5]


def test_doc_codes_share_a_code_per_document():
    assert t1.doc_codes(["b", "a", "b", "c"]).tolist() == [0, 1, 0, 2]
