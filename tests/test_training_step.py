import torch

from src.data.factor_graph_batch import collate_factor_graphs
from src.data.synthetic_dynamic_factor import SyntheticDynamicFactorDataset
from src.models.dfg_model import AttentiveDynamicFactorGNN
from src.training.losses import factor_binary_loss


def test_one_optimizer_step_is_finite_and_updates_parameters():
    ds = SyntheticDynamicFactorDataset(
        num_graphs=2,
        num_variables=10,
        num_factors=8,
        var_feat_dim=8,
        factor_feat_dim=8,
        seed=11,
    )
    batch = collate_factor_graphs([ds[0], ds[1]])
    model = AttentiveDynamicFactorGNN(
        var_feat_dim=8,
        factor_feat_dim=8,
        hidden_dim=16,
        num_layers=1,
        num_heads=4,
        num_factor_types=4,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    out = model(batch)
    loss = factor_binary_loss(out["logits"], batch.y)
    assert torch.isfinite(loss)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    after = [p.detach() for p in model.parameters() if p.requires_grad]
    assert any(not torch.allclose(a, b) for a, b in zip(before, after))
