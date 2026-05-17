from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import torch

from src.data.chess_graph import (
    MOVE_EDGE_FEATURE_DIM,
    MOVE_FACTOR_FEATURE_DIM,
    NUM_MOVE_FACTOR_TYPES,
    SQUARE_FEATURE_DIM,
    board_to_factor_graph,
)
from src.models.chess_fgnn import ChessFGNN, LowRankSumProductChessFGNN
from src.models.alphagateau_chess import AlphaGateauChess
from src.training.train_synthetic import resolve_device


def _guard_material_value(board: chess.Board) -> float:
    values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.2,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
    }
    score = 0.0
    for piece_type, value in values.items():
        score += len(board.pieces(piece_type, board.turn)) * value
        score -= len(board.pieces(piece_type, not board.turn)) * value
    return max(-1.0, min(1.0, score / 20.0))


def _guard_immediate_score(board: chess.Board, move: chess.Move) -> float:
    score = 0.0
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        if victim is not None:
            score += {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}[
                victim.piece_type
            ]
    if move.promotion:
        score += {chess.QUEEN: 8, chess.ROOK: 4, chess.BISHOP: 2, chess.KNIGHT: 2}.get(move.promotion, 0)
    if board.gives_check(move):
        score += 0.5
    board.push(move)
    if board.is_checkmate():
        score += 100.0
    # After push, board.turn is the opponent, so negate to score for the mover.
    score -= _guard_material_value(board)
    if board.can_claim_draw() or board.is_repetition(2):
        # A small repetition penalty was not enough in long deterministic Elo
        # runs: the policy occasionally repeated while equal/down material,
        # converting otherwise winning random-opponent games into draw/loss by
        # adjudication.  Treat claimable/repeated positions as a tactical
        # blunder unless every alternative is worse.
        score -= 50.0
    board.pop()
    return score


def _guard_score_move(board: chess.Board, move: chess.Move) -> float:
    """Shallow tactical score from the current side's perspective."""

    return _guard_immediate_score(board, move)


def load_model(checkpoint_path: str | Path, device: torch.device) -> ChessFGNN:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint["config"]["model"]
    data_cfg = checkpoint["config"].get("data", {})
    if cfg.get("architecture", "fgnn") == "alphagateau":
        model = AlphaGateauChess(
            square_feat_dim=SQUARE_FEATURE_DIM,
            move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            dropout=0.0,
            num_factor_types=NUM_MOVE_FACTOR_TYPES,
            mix_edge_node=bool(cfg.get("mix_edge_node", True)),
        ).to(device)
    elif cfg.get("architecture", "fgnn") == "lowrank_lbp":
        model = LowRankSumProductChessFGNN(
            square_feat_dim=SQUARE_FEATURE_DIM,
            move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
            edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            num_heads=int(cfg.get("num_heads", 4)),
            dropout=0.0,
            num_factor_types=NUM_MOVE_FACTOR_TYPES,
            rank_dim=int(cfg.get("rank_dim", cfg["hidden_dim"])),
        ).to(device)
    else:
        model = ChessFGNN(
            square_feat_dim=SQUARE_FEATURE_DIM,
            move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
            edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            num_heads=int(cfg["num_heads"]),
            dropout=0.0,
            num_factor_types=NUM_MOVE_FACTOR_TYPES,
        ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.graph_structure = data_cfg.get("graph_structure", "basic")
    model.eval()
    return model


@torch.no_grad()
def choose_move(model: ChessFGNN, board: chess.Board, device: torch.device, temperature: float = 0.0) -> chess.Move:
    graph = board_to_factor_graph(
        board,
        graph_structure=getattr(model, "graph_structure", "basic"),
    ).to(device)
    if graph.num_factors == 0:
        raise ValueError("cannot choose a move from a terminal position")
    out = model(graph)
    logits = out["policy_logits"].detach().cpu()
    legal_uci = graph.metadata["legal_uci"] if graph.metadata is not None else [m.uci() for m in board.legal_moves]
    if temperature and temperature > 0:
        probs = torch.softmax(logits / temperature, dim=0)
        idx = int(torch.multinomial(probs, 1).item())
    else:
        idx = int(torch.argmax(logits).item())
    return chess.Move.from_uci(legal_uci[idx])


@torch.no_grad()
def choose_move_with_tactical_guard(
    model: ChessFGNN,
    board: chess.Board,
    device: torch.device,
    temperature: float = 0.0,
    guard_threshold: float = 4.0,
) -> chess.Move:
    """Choose the model move, but override obvious one-ply tactical blunders.

    This does not replace the learned policy with the heuristic. It only uses a
    high-margin immediate tactic guard for cases such as hanging mate/capture
    opportunities that dominate a one-ply material/check heuristic.
    """

    model_move = choose_move(model, board, device, temperature=temperature)
    scored = [(_guard_score_move(board, move), move) for move in board.legal_moves]
    best_score, best_move = max(scored, key=lambda item: item[0])
    model_score = _guard_score_move(board, model_move)
    if best_score >= model_score + guard_threshold:
        return best_move
    return model_move


def run_uci(model: ChessFGNN, device: torch.device) -> None:
    board = chess.Board()
    print("id name FGNNChessBot")
    print("id author CS471")
    print("uciok")
    sys.stdout.flush()
    for raw in sys.stdin:
        line = raw.strip()
        if line == "quit":
            return
        if line == "isready":
            print("readyok")
        elif line == "ucinewgame":
            board = chess.Board()
        elif line.startswith("position"):
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "startpos":
                board = chess.Board()
                move_start = 3 if len(parts) > 2 and parts[2] == "moves" else len(parts)
            elif len(parts) >= 3 and parts[1] == "fen":
                if "moves" in parts:
                    moves_idx = parts.index("moves")
                    board = chess.Board(" ".join(parts[2:moves_idx]))
                    move_start = moves_idx + 1
                else:
                    board = chess.Board(" ".join(parts[2:]))
                    move_start = len(parts)
            else:
                continue
            for move_uci in parts[move_start:]:
                board.push(chess.Move.from_uci(move_uci))
        elif line.startswith("go"):
            if board.is_game_over():
                print("bestmove 0000")
            else:
                print(f"bestmove {choose_move_with_tactical_guard(model, board, device).uci()}")
        elif line == "uci":
            print("id name FGNNChessBot")
            print("id author CS471")
            print("uciok")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--uci", action="store_true", help="run as a minimal UCI engine")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    device = resolve_device(args.device)
    model = load_model(args.checkpoint, device)
    if args.uci:
        run_uci(model, device)
        return
    board = chess.Board(args.fen)
    move = choose_move(model, board, device, temperature=args.temperature)
    print(move.uci())


if __name__ == "__main__":
    main()
