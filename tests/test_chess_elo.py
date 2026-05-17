from src.evaluation.chess_elo import compute_elo


def test_compute_elo_orders_stronger_player_higher():
    results = {
        "strong": {"weak": [8, 1, 1]},
        "weak": {"strong": [1, 1, 8]},
    }
    elo = compute_elo(results)
    assert elo["strong"] > elo["weak"]
    assert round((elo["strong"] + elo["weak"]) / 2) == 1000
