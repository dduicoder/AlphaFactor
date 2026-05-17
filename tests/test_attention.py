import torch

from src.models.attention import grouped_softmax, scatter_sum


def test_grouped_softmax_sums_to_one():
    scores = torch.tensor([1.0, 2.0, 3.0, 0.5, 0.1])
    groups = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    probs = grouped_softmax(scores, groups)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs[groups == 0].sum(), torch.tensor(1.0))
    assert torch.allclose(probs[groups == 1].sum(), torch.tensor(1.0))


def test_grouped_softmax_multi_head_shape():
    scores = torch.randn(6, 3)
    groups = torch.tensor([0, 0, 1, 1, 1, 2], dtype=torch.long)
    probs = grouped_softmax(scores, groups)
    assert probs.shape == (6, 3)
    for group in [0, 1, 2]:
        assert torch.allclose(probs[groups == group].sum(dim=0), torch.ones(3), atol=1e-6)


def test_scatter_sum():
    src = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    index = torch.tensor([0, 1, 0], dtype=torch.long)
    out = scatter_sum(src, index, dim_size=2)
    assert out.tolist() == [[6.0, 8.0], [3.0, 4.0]]
