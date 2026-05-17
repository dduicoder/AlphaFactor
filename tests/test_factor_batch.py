import pytest
import torch

from src.data.factor_graph_batch import FactorGraphBatch, collate_factor_graphs


def make_graph(num_var=3, num_factor=2):
    return FactorGraphBatch(
        x_var=torch.randn(num_var, 4),
        x_factor=torch.randn(num_factor, 3),
        var_index=torch.tensor([0, 1, 2, 0], dtype=torch.long),
        factor_index=torch.tensor([0, 0, 1, 1], dtype=torch.long),
        factor_time=torch.arange(num_factor).float(),
        factor_type=torch.zeros(num_factor, dtype=torch.long),
        y=torch.ones(num_factor),
    )


def test_collation_offsets_indices():
    g1 = make_graph(3, 2)
    g2 = make_graph(3, 2)
    batch = collate_factor_graphs([g1, g2])
    assert batch.var_index.tolist() == [0, 1, 2, 0, 3, 4, 5, 3]
    assert batch.factor_index.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert batch.metadata["num_graphs"] == 2
    batch.validate()


def test_to_device_preserves_shapes():
    batch = make_graph().to("cpu")
    assert batch.x_var.device.type == "cpu"
    assert batch.y.shape == (2,)


def test_validate_catches_bad_shapes():
    bad = make_graph()
    bad.var_index = torch.tensor([[0, 1]])
    with pytest.raises(ValueError):
        bad.validate()
