from src.data.factor_graph_batch import FactorGraphBatch
from src.data.synthetic_dynamic_factor import SyntheticDynamicFactorDataset


def test_synthetic_dataset_sample_contract():
    ds = SyntheticDynamicFactorDataset(
        num_graphs=3,
        num_variables=12,
        num_factors=7,
        var_feat_dim=8,
        factor_feat_dim=8,
        seed=7,
    )
    assert len(ds) == 3
    sample = ds[0]
    assert isinstance(sample, FactorGraphBatch)
    assert sample.y.shape == (7,)
    assert int(sample.var_index.max()) < 12
    assert int(sample.factor_index.max()) < 7
    sample.validate()


def test_synthetic_dataset_is_deterministic_per_index():
    ds = SyntheticDynamicFactorDataset(num_graphs=2, num_variables=8, num_factors=4, var_feat_dim=6)
    a = ds[1]
    b = ds[1]
    assert a.x_var.equal(b.x_var)
    assert a.x_factor.equal(b.x_factor)
    assert a.y.equal(b.y)
