import chess
import torch

from src.data.chess_graph import (
    GRAPH_STRUCTURES,
    MOVE_EDGE_FEATURE_DIM,
    MOVE_FACTOR_FEATURE_DIM,
    NUM_MOVE_FACTOR_TYPES,
    SQUARE_FEATURE_DIM,
    board_to_factor_graph,
)
from src.data.factor_graph_batch import collate_factor_graphs
from src.models.chess_fgnn import ChessFGNN, LowRankSumProductChessFGNN, chess_policy_value_loss
from src.models.alphagateau_chess import AlphaGateauChess


def make_small_model():
    return ChessFGNN(
        square_feat_dim=SQUARE_FEATURE_DIM,
        move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
        edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        num_factor_types=NUM_MOVE_FACTOR_TYPES,
    )


def test_starting_board_encodes_legal_moves_as_factors():
    graph = board_to_factor_graph(chess.Board(), target_move="e2e4", value=0.0)
    assert graph.x_var.shape == (64, SQUARE_FEATURE_DIM)
    assert graph.x_factor.shape == (20, MOVE_FACTOR_FEATURE_DIM)
    assert graph.edge_attr.shape == (40, MOVE_EDGE_FEATURE_DIM)
    assert graph.metadata["target_factor_index"] == graph.metadata["legal_uci"].index("e2e4")
    graph.validate()


def test_context_graph_structure_adds_incidence_without_changing_policy_space():
    board = chess.Board()
    basic = board_to_factor_graph(board, target_move="e2e4", graph_structure="basic")
    context = board_to_factor_graph(board, target_move="e2e4", graph_structure="path_context")
    assert basic.num_factors == context.num_factors == len(list(board.legal_moves))
    assert context.num_edges > basic.num_edges
    assert context.metadata["target_factor_index"] == basic.metadata["target_factor_index"]
    context.validate()


def test_tactical_graph_structure_adds_attack_context_without_changing_features():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
    basic = board_to_factor_graph(board, target_move="g8f6", graph_structure="basic")
    tactical = board_to_factor_graph(board, target_move="g8f6", graph_structure="tactical")
    assert tactical.num_factors == basic.num_factors
    assert tactical.x_var.shape[1] == SQUARE_FEATURE_DIM
    assert tactical.x_factor.shape[1] == MOVE_FACTOR_FEATURE_DIM
    assert tactical.edge_attr.shape[1] == MOVE_EDGE_FEATURE_DIM
    assert tactical.num_edges > basic.num_edges
    tactical.validate()


def test_all_declared_chess_graph_structures_validate():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
    for graph_structure in GRAPH_STRUCTURES:
        graph = board_to_factor_graph(board, target_move="g8f6", graph_structure=graph_structure)
        assert graph.num_factors == len(list(board.legal_moves))
        assert graph.x_var.shape[1] == SQUARE_FEATURE_DIM
        assert graph.x_factor.shape[1] == MOVE_FACTOR_FEATURE_DIM
        assert graph.edge_attr.shape[1] == MOVE_EDGE_FEATURE_DIM
        graph.validate()


def test_pin_graph_adds_pin_ray_context():
    board = chess.Board("4r3/8/8/8/8/8/4R3/4K3 w - - 0 1")
    basic = board_to_factor_graph(board, target_move="e2e8", graph_structure="basic")
    pin = board_to_factor_graph(board, target_move="e2e8", graph_structure="pin")
    assert board.is_pinned(chess.WHITE, chess.E2)
    assert pin.num_factors == basic.num_factors
    assert pin.num_edges > basic.num_edges
    pin.validate()


def test_discovered_graph_adds_uncovered_line_context():
    board = chess.Board("4k3/8/8/8/8/8/4N3/4R2K w - - 0 1")
    move = chess.Move.from_uci("e2g3")
    assert move in board.legal_moves
    assert board.gives_check(move)
    basic = board_to_factor_graph(board, target_move=move, graph_structure="basic")
    discovered = board_to_factor_graph(board, target_move=move, graph_structure="discovered")
    assert discovered.num_factors == basic.num_factors
    assert discovered.num_edges > basic.num_edges
    discovered.validate()


def test_motif_graph_combines_multiple_tactical_contexts():
    board = chess.Board("4k3/8/8/8/3r3q/6N1/8/K3R3 w - - 0 1")
    move = chess.Move.from_uci("g3f5")
    assert move in board.legal_moves
    basic = board_to_factor_graph(board, target_move=move, graph_structure="basic")
    motif = board_to_factor_graph(board, target_move=move, graph_structure="motif")
    tactical_motifs = board_to_factor_graph(board, target_move=move, graph_structure="tactical_motifs")
    assert motif.num_edges > basic.num_edges
    assert tactical_motifs.num_edges >= motif.num_edges
    motif.validate()
    tactical_motifs.validate()


def test_chess_fgnn_forward_and_loss():
    board = chess.Board()
    batch = collate_factor_graphs(
        [
            board_to_factor_graph(board, target_move="e2e4", value=0.0),
            board_to_factor_graph(board, target_move="g1f3", value=0.0),
        ]
    )
    model = make_small_model()
    out = model(batch)
    assert out["policy_logits"].shape == (batch.num_factors,)
    assert out["value"].shape == (2,)
    loss, metrics = chess_policy_value_loss(out, batch)
    assert torch.isfinite(loss)
    assert 0.0 <= metrics["policy_accuracy"] <= 1.0
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_lowrank_lbp_chess_fgnn_forward_and_loss():
    board = chess.Board()
    batch = collate_factor_graphs(
        [
            board_to_factor_graph(board, target_move="e2e4", value=0.0, graph_structure="tactical_motifs"),
            board_to_factor_graph(board, target_move="g1f3", value=0.0, graph_structure="tactical_motifs"),
        ]
    )
    model = LowRankSumProductChessFGNN(
        square_feat_dim=SQUARE_FEATURE_DIM,
        move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
        edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        num_factor_types=NUM_MOVE_FACTOR_TYPES,
        rank_dim=16,
    )
    out = model(batch)
    assert out["policy_logits"].shape == (batch.num_factors,)
    assert out["value"].shape == (2,)
    loss, metrics = chess_policy_value_loss(out, batch)
    assert torch.isfinite(loss)
    assert 0.0 <= metrics["policy_accuracy"] <= 1.0
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_alphagateau_forward_and_loss():
    board = chess.Board()
    batch = collate_factor_graphs(
        [
            board_to_factor_graph(board, target_move="e2e4", value=0.0),
            board_to_factor_graph(board, target_move="g1f3", value=0.0),
        ]
    )
    model = AlphaGateauChess(
        square_feat_dim=SQUARE_FEATURE_DIM,
        move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
        hidden_dim=32,
        num_layers=2,
        dropout=0.0,
        num_factor_types=NUM_MOVE_FACTOR_TYPES,
    )
    out = model(batch)
    assert out["policy_logits"].shape == (batch.num_factors,)
    assert out["value"].shape == (2,)
    loss, _ = chess_policy_value_loss(out, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
