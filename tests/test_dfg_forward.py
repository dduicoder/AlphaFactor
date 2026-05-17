import torch

from src.data.factor_graph_batch import collate_factor_graphs
from src.data.synthetic_dynamic_factor import SyntheticDynamicFactorDataset
from src.models.dfg_model import AttentiveDynamicFactorGNN


def test_model_forward_and_backward():
    ds = SyntheticDynamicFactorDataset(
        num_graphs=2,
        num_variables=10,
        num_factors=6,
        var_feat_dim=8,
        factor_feat_dim=8,
        seed=3,
    )
    batch = collate_factor_graphs([ds[0], ds[1]])
    model = AttentiveDynamicFactorGNN(
        var_feat_dim=8,
        factor_feat_dim=8,
        hidden_dim=16,
        num_layers=2,
        num_heads=4,
        num_factor_types=4,
    )
    out = model(batch)
    assert out["logits"].shape == batch.y.shape
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], batch.y)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
