from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import chess
import chess.pgn
import torch
from torch.utils.data import Dataset

from src.data.factor_graph_batch import FactorGraphBatch

PIECE_TYPES = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
]
PROMOTION_TYPES = [None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]

SQUARE_FEATURE_DIM = 26
MOVE_FACTOR_FEATURE_DIM = 34
MOVE_EDGE_FEATURE_DIM = 8
NUM_MOVE_FACTOR_TYPES = 6
GRAPH_STRUCTURES = {
    "basic",
    "king",
    "path",
    "context",
    "path_context",
    "attack",
    "tactical",
    # Explicit chess-motif factor structures.  These keep the same feature
    # dimensions as the original graph and change only the sparse incidence
    # pattern, making them cheap to sweep with the same FGNN architecture.
    "pin",
    "discovered",
    "fork",
    "pawn",
    "king_safety",
    "motif",
    "tactical_motifs",
}

PIECE_VALUE = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.2,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def result_to_value(result: str, turn: chess.Color) -> Optional[float]:
    """Return game result from the side-to-move perspective."""

    if result == "1-0":
        return 1.0 if turn == chess.WHITE else -1.0
    if result == "0-1":
        return -1.0 if turn == chess.WHITE else 1.0
    if result == "1/2-1/2":
        return 0.0
    return None


def move_factor_type(board: chess.Board, move: chess.Move) -> int:
    if board.is_castling(move):
        return 3
    if board.is_en_passant(move):
        return 4
    if move.promotion is not None:
        return 2
    if board.is_capture(move):
        return 1
    if board.gives_check(move):
        return 5
    return 0


def encode_square_features(board: chess.Board) -> torch.Tensor:
    features: list[list[float]] = []
    for square in chess.SQUARES:
        row = [0.0] * SQUARE_FEATURE_DIM
        piece = board.piece_at(square)
        if piece is not None:
            color_offset = 0 if piece.color == chess.WHITE else 6
            row[color_offset + PIECE_TYPES.index(piece.piece_type)] = 1.0

        row[12] = 1.0 if board.turn == chess.WHITE else 0.0
        row[13] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
        row[14] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
        row[15] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
        row[16] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
        row[17] = 1.0 if board.ep_square == square else 0.0
        row[18] = min(board.halfmove_clock, 100) / 100.0
        row[19] = min(board.fullmove_number, 200) / 200.0
        row[20] = chess.square_file(square) / 7.0
        row[21] = chess.square_rank(square) / 7.0
        row[22] = 1.0 if piece is not None and piece.color == board.turn else 0.0
        row[23] = 1.0 if piece is not None and piece.color != board.turn else 0.0
        row[24] = 1.0 if board.is_attacked_by(chess.WHITE, square) else 0.0
        row[25] = 1.0 if board.is_attacked_by(chess.BLACK, square) else 0.0
        features.append(row)
    return torch.tensor(features, dtype=torch.float)


def encode_move_factor_features(board: chess.Board, move: chess.Move) -> list[float]:
    moving_piece = board.piece_at(move.from_square)
    captured_piece = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        ep_rank_delta = -1 if board.turn == chess.WHITE else 1
        captured_piece = board.piece_at(chess.square(chess.square_file(move.to_square), chess.square_rank(move.to_square) + ep_rank_delta))
    row: list[float] = []
    for piece_type in PIECE_TYPES:
        row.append(1.0 if moving_piece is not None and moving_piece.piece_type == piece_type else 0.0)
    row.append(1.0 if moving_piece is not None and moving_piece.color == chess.WHITE else 0.0)
    row.append(1.0 if board.is_capture(move) else 0.0)
    for promotion_type in PROMOTION_TYPES:
        row.append(1.0 if move.promotion == promotion_type else 0.0)
    row.append(1.0 if board.is_castling(move) else 0.0)
    row.append(1.0 if board.is_en_passant(move) else 0.0)
    row.append(1.0 if board.gives_check(move) else 0.0)

    dx = chess.square_file(move.to_square) - chess.square_file(move.from_square)
    dy = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
    row.append(1.0 if dx == 0 or dy == 0 or abs(dx) == abs(dy) else 0.0)
    row.append(1.0 if sorted((abs(dx), abs(dy))) == [1, 2] else 0.0)
    row.extend(
        [
            dx / 7.0,
            dy / 7.0,
            abs(dx) / 7.0,
            abs(dy) / 7.0,
            max(abs(dx), abs(dy)) / 7.0,
            chess.square_file(move.from_square) / 7.0,
            chess.square_rank(move.from_square) / 7.0,
            chess.square_file(move.to_square) / 7.0,
            chess.square_rank(move.to_square) / 7.0,
        ]
    )
    for piece_type in PIECE_TYPES:
        row.append(1.0 if captured_piece is not None and captured_piece.piece_type == piece_type else 0.0)
    mover_value = PIECE_VALUE[moving_piece.piece_type] if moving_piece is not None else 0.0
    victim_value = PIECE_VALUE[captured_piece.piece_type] if captured_piece is not None else 0.0
    row.append((victim_value - mover_value) / 9.0)
    if len(row) != MOVE_FACTOR_FEATURE_DIM:
        raise AssertionError(f"move feature dim changed to {len(row)}")
    return row


def _king_square(board: chess.Board, color: chess.Color) -> int | None:
    try:
        return board.king(color)
    except ValueError:
        return None


def _path_squares(move: chess.Move) -> list[int]:
    from_file = chess.square_file(move.from_square)
    from_rank = chess.square_rank(move.from_square)
    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    dx = to_file - from_file
    dy = to_rank - from_rank
    if dx == 0 and dy == 0:
        return []
    step_file = 0 if dx == 0 else (1 if dx > 0 else -1)
    step_rank = 0 if dy == 0 else (1 if dy > 0 else -1)
    if not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return []
    path = []
    cur_file, cur_rank = from_file + step_file, from_rank + step_rank
    while (cur_file, cur_rank) != (to_file, to_rank):
        path.append(chess.square(cur_file, cur_rank))
        cur_file += step_file
        cur_rank += step_rank
    return path


def _king_ring(board: chess.Board, color: chess.Color) -> list[int]:
    king = _king_square(board, color)
    if king is None:
        return []
    return list(chess.SquareSet(chess.BB_KING_ATTACKS[king]))


def _ordered_unique_squares(squares: Iterable[int]) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []
    for square in squares:
        if square not in seen:
            seen.add(square)
            ordered.append(square)
    return ordered


def _ray_squares_between(a: int, b: int) -> list[int]:
    """Squares strictly between aligned squares a and b."""

    a_file = chess.square_file(a)
    a_rank = chess.square_rank(a)
    b_file = chess.square_file(b)
    b_rank = chess.square_rank(b)
    dx = b_file - a_file
    dy = b_rank - a_rank
    if dx == 0 and dy == 0:
        return []
    if not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return []
    step_file = 0 if dx == 0 else (1 if dx > 0 else -1)
    step_rank = 0 if dy == 0 else (1 if dy > 0 else -1)
    cur_file, cur_rank = a_file + step_file, a_rank + step_rank
    path = []
    while (cur_file, cur_rank) != (b_file, b_rank):
        path.append(chess.square(cur_file, cur_rank))
        cur_file += step_file
        cur_rank += step_rank
    return path


def _aligned_ray(a: int, b: int) -> tuple[int, int] | None:
    """Return unit step from a to b if aligned on rook/bishop/queen ray."""

    a_file = chess.square_file(a)
    a_rank = chess.square_rank(a)
    b_file = chess.square_file(b)
    b_rank = chess.square_rank(b)
    dx = b_file - a_file
    dy = b_rank - a_rank
    if dx == 0 and dy == 0:
        return None
    if not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return None
    return (0 if dx == 0 else (1 if dx > 0 else -1), 0 if dy == 0 else (1 if dy > 0 else -1))


def _ray_beyond(a: int, b: int, limit: int = 7) -> list[int]:
    """Squares from b outward on the ray a -> b, including b."""

    step = _aligned_ray(a, b)
    if step is None:
        return []
    file = chess.square_file(b)
    rank = chess.square_rank(b)
    out = []
    for _ in range(limit):
        if not (0 <= file <= 7 and 0 <= rank <= 7):
            break
        out.append(chess.square(file, rank))
        file += step[0]
        rank += step[1]
    return out


def _sliding_piece_attacks_square(board: chess.Board, source: int, target: int) -> bool:
    piece = board.piece_at(source)
    if piece is None or piece.piece_type not in {chess.BISHOP, chess.ROOK, chess.QUEEN}:
        return False
    step = _aligned_ray(source, target)
    if step is None:
        return False
    same_file_or_rank = chess.square_file(source) == chess.square_file(target) or chess.square_rank(source) == chess.square_rank(target)
    diagonal = abs(chess.square_file(source) - chess.square_file(target)) == abs(
        chess.square_rank(source) - chess.square_rank(target)
    )
    if piece.piece_type == chess.BISHOP and not diagonal:
        return False
    if piece.piece_type == chess.ROOK and not same_file_or_rank:
        return False
    for square in _ray_squares_between(source, target):
        if board.piece_at(square) is not None:
            return False
    return True


def _attack_context_squares(board: chess.Board, move: chess.Move, limit: int = 12) -> list[int]:
    """Squares that expose attack/defense constraints for a candidate move.

    This keeps the factor graph explicit and sparse: instead of connecting every
    legal move to the whole board, a move factor touches attackers/defenders of
    its source, destination, and both kings plus the immediate king rings.
    """

    anchors = [move.from_square, move.to_square]
    for color in (board.turn, not board.turn):
        king = _king_square(board, color)
        if king is not None:
            anchors.append(king)
            anchors.extend(_king_ring(board, color))

    candidates: list[int] = []
    for square in _ordered_unique_squares(anchors):
        candidates.append(square)
        candidates.extend(board.attackers(chess.WHITE, square))
        candidates.extend(board.attackers(chess.BLACK, square))

    # Captures and checks need the post-move tactical neighborhood too.
    board.push(move)
    moved_piece_square = move.to_square
    candidates.append(moved_piece_square)
    candidates.extend(board.attackers(chess.WHITE, moved_piece_square))
    candidates.extend(board.attackers(chess.BLACK, moved_piece_square))
    for color in (board.turn, not board.turn):
        king = _king_square(board, color)
        if king is not None:
            candidates.append(king)
            candidates.extend(board.attackers(chess.WHITE, king))
            candidates.extend(board.attackers(chess.BLACK, king))
    board.pop()

    base = {move.from_square, move.to_square}
    return [square for square in _ordered_unique_squares(candidates) if square not in base][:limit]


def _pin_context_squares(board: chess.Board, move: chess.Move, limit: int = 10) -> list[int]:
    """Line context for legal moves made by pinned pieces.

    A pinned move is often legal only when it stays on the pin ray or captures
    the pinner.  Connecting the move factor to the king-pinner line exposes
    this high-order constraint without connecting to the whole board.
    """

    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None or not board.is_pinned(moving_piece.color, move.from_square):
        return []
    king = _king_square(board, moving_piece.color)
    if king is None:
        return []
    candidates = [king]
    ray = chess.SquareSet(board.pin(moving_piece.color, move.from_square))
    candidates.extend(square for square in chess.SQUARES if square in ray)
    # Add the first opposing slider beyond the pinned piece if visible.
    for square in _ray_beyond(king, move.from_square):
        piece = board.piece_at(square)
        if piece is None or square == move.from_square:
            continue
        if piece.color != moving_piece.color and piece.piece_type in {chess.BISHOP, chess.ROOK, chess.QUEEN}:
            candidates.append(square)
        break
    base = {move.from_square, move.to_square}
    return [square for square in _ordered_unique_squares(candidates) if square not in base][:limit]


def _discovered_context_squares(board: chess.Board, move: chess.Move, limit: int = 12) -> list[int]:
    """Squares involved when a move uncovers a line attack by another piece."""

    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None:
        return []
    targets = [square for square, piece in board.piece_map().items() if piece.color != moving_piece.color and piece.piece_type in {chess.KING, chess.QUEEN, chess.ROOK}]
    candidates: list[int] = []
    own_sliders = [
        square
        for square, piece in board.piece_map().items()
        if piece.color == moving_piece.color and piece.piece_type in {chess.BISHOP, chess.ROOK, chess.QUEEN}
    ]
    for slider in own_sliders:
        if slider == move.from_square:
            continue
        for target in targets:
            between = _ray_squares_between(slider, target)
            if move.from_square not in between:
                continue
            # Moving along the same line may keep blocking the discovered ray.
            if move.to_square in between:
                continue
            blockers = [sq for sq in between if board.piece_at(sq) is not None]
            if blockers == [move.from_square]:
                candidates.extend([slider, target, *between])

    # Post-move check/discovered-check neighborhood catches castling and
    # en-passant style discovered attacks that are awkward to detect statically.
    board.push(move)
    opponent = board.turn
    enemy_king = _king_square(board, opponent)
    if enemy_king is not None and board.is_check():
        candidates.append(enemy_king)
        candidates.extend(board.attackers(not opponent, enemy_king))
        candidates.extend(_ray_squares_between(move.to_square, enemy_king))
    board.pop()
    base = {move.from_square, move.to_square}
    return [square for square in _ordered_unique_squares(candidates) if square not in base][:limit]


def _fork_context_squares(board: chess.Board, move: chess.Move, limit: int = 8) -> list[int]:
    """Post-move targets attacked by the moved piece, useful for forks."""

    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None:
        return []
    board.push(move)
    candidates: list[int] = []
    moved_square = move.to_square
    for square in board.attacks(moved_square):
        piece = board.piece_at(square)
        if piece is not None and piece.color == board.turn and piece.piece_type in {
            chess.KING,
            chess.QUEEN,
            chess.ROOK,
            chess.BISHOP,
            chess.KNIGHT,
        }:
            candidates.append(square)
    # Include defenders/attackers of the landing square: a fork that loses the
    # forking piece is often not real.
    candidates.extend(board.attackers(chess.WHITE, moved_square))
    candidates.extend(board.attackers(chess.BLACK, moved_square))
    board.pop()
    base = {move.from_square, move.to_square}
    return [square for square in _ordered_unique_squares(candidates) if square not in base][:limit]


def _pawn_context_squares(board: chess.Board, move: chess.Move, limit: int = 12) -> list[int]:
    """Pawn-structure context: supports, adjacent pawns, blockers, promotion path."""

    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None or moving_piece.piece_type != chess.PAWN:
        return []
    direction = 1 if moving_piece.color == chess.WHITE else -1
    candidates: list[int] = []
    from_file = chess.square_file(move.from_square)
    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    files = [file for file in (from_file - 1, from_file, from_file + 1, to_file - 1, to_file, to_file + 1) if 0 <= file <= 7]
    for file in files:
        for rank_delta in (-1, 0, 1):
            rank = chess.square_rank(move.from_square) + rank_delta
            if 0 <= rank <= 7:
                candidates.append(chess.square(file, rank))
        for rank_delta in (-1, 0, 1):
            rank = to_rank + rank_delta
            if 0 <= rank <= 7:
                candidates.append(chess.square(file, rank))

    # Promotion/file race path and enemy blockers on adjacent files.
    rank = to_rank + direction
    while 0 <= rank <= 7:
        candidates.append(chess.square(to_file, rank))
        for file in (to_file - 1, to_file + 1):
            if 0 <= file <= 7:
                candidates.append(chess.square(file, rank))
        rank += direction
    base = {move.from_square, move.to_square}
    return [square for square in _ordered_unique_squares(candidates) if square not in base][:limit]


def _king_safety_context_squares(board: chess.Board, move: chess.Move, limit: int = 16) -> list[int]:
    """King-ring, checking-line and castling transit context for a move."""

    candidates: list[int] = []
    for color in (board.turn, not board.turn):
        king = _king_square(board, color)
        if king is None:
            continue
        candidates.append(king)
        ring = _king_ring(board, color)
        candidates.extend(ring)
        for square in [king, *ring]:
            candidates.extend(board.attackers(chess.WHITE, square))
            candidates.extend(board.attackers(chess.BLACK, square))
    if board.is_castling(move):
        step = 1 if chess.square_file(move.to_square) > chess.square_file(move.from_square) else -1
        rank = chess.square_rank(move.from_square)
        for file in range(chess.square_file(move.from_square), chess.square_file(move.to_square) + step, step):
            candidates.append(chess.square(file, rank))
    if board.gives_check(move):
        enemy_king = _king_square(board, not board.turn)
        if enemy_king is not None:
            candidates.extend(_ray_squares_between(move.to_square, enemy_king))
    base = {move.from_square, move.to_square}
    return [square for square in _ordered_unique_squares(candidates) if square not in base][:limit]


def _edge_features(
    board: chess.Board,
    move: chess.Move,
    square: int,
    role: str,
) -> list[float]:
    role_bits = {
        "from": [1.0, 0.0, 0.0, 0.0],
        "to": [0.0, 1.0, 0.0, 0.0],
        "context": [0.0, 0.0, 1.0, 0.0],
        "path": [0.0, 0.0, 0.0, 1.0],
    }[role]
    dx = (chess.square_file(square) - chess.square_file(move.from_square)) / 7.0
    dy = (chess.square_rank(square) - chess.square_rank(move.from_square)) / 7.0
    piece = board.piece_at(square)
    occupied_by_stm = 1.0 if piece is not None and piece.color == board.turn else 0.0
    attacked_by_opp = 1.0 if board.is_attacked_by(not board.turn, square) else 0.0
    return [*role_bits, dx, dy, occupied_by_stm, attacked_by_opp]


def _move_incidence_squares(board: chess.Board, move: chess.Move, graph_structure: str) -> list[tuple[int, str]]:
    squares: list[tuple[int, str]] = [(move.from_square, "from"), (move.to_square, "to")]
    if graph_structure in {"king", "context", "path_context", "attack", "tactical"}:
        for square in (_king_square(board, board.turn), _king_square(board, not board.turn)):
            if square is not None:
                squares.append((square, "context"))
    if graph_structure in {"path", "path_context", "tactical"}:
        squares.extend((square, "path") for square in _path_squares(move))
    if graph_structure == "context" and board.is_capture(move):
        squares.append((move.to_square, "context"))
    if graph_structure in {"attack", "tactical"}:
        squares.extend((square, "context") for square in _attack_context_squares(board, move))
    if graph_structure in {"pin", "motif", "tactical_motifs"}:
        squares.extend((square, "context") for square in _pin_context_squares(board, move))
    if graph_structure in {"discovered", "motif", "tactical_motifs"}:
        squares.extend((square, "context") for square in _discovered_context_squares(board, move))
    if graph_structure in {"fork", "motif", "tactical_motifs"}:
        squares.extend((square, "context") for square in _fork_context_squares(board, move))
    if graph_structure in {"pawn", "motif", "tactical_motifs"}:
        squares.extend((square, "context") for square in _pawn_context_squares(board, move))
    if graph_structure in {"king_safety", "motif", "tactical_motifs"}:
        squares.extend((square, "context") for square in _king_safety_context_squares(board, move))
    if graph_structure == "tactical_motifs":
        for square in (_king_square(board, board.turn), _king_square(board, not board.turn)):
            if square is not None:
                squares.append((square, "context"))
        squares.extend((square, "path") for square in _path_squares(move))
        squares.extend((square, "context") for square in _attack_context_squares(board, move))
    return _ordered_unique_squares_with_roles(squares)


def _ordered_unique_squares_with_roles(squares: Iterable[tuple[int, str]]) -> list[tuple[int, str]]:
    seen: set[tuple[int, str]] = set()
    ordered: list[tuple[int, str]] = []
    for square, role in squares:
        key = (square, role)
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def board_to_factor_graph(
    board: chess.Board,
    target_move: chess.Move | str | None = None,
    value: float | None = None,
    graph_structure: str = "basic",
    policy_target: dict[str, float] | torch.Tensor | None = None,
) -> FactorGraphBatch:
    """Encode a chess position as an AlphaGATEAU-style factor graph.

    Variable nodes are the 64 board squares. Factor nodes are the currently legal
    moves. Each move-factor is incident to its source and destination squares,
    making the policy naturally variable-sized and masked to legal moves.
    """

    legal_moves = list(board.legal_moves)
    legal_uci = [move.uci() for move in legal_moves]
    x_var = encode_square_features(board)
    x_factor = torch.tensor(
        [encode_move_factor_features(board, move) for move in legal_moves],
        dtype=torch.float,
    ).reshape(len(legal_moves), MOVE_FACTOR_FEATURE_DIM)

    var_index_parts: list[int] = []
    factor_index_parts: list[int] = []
    edge_attr_parts: list[list[float]] = []
    factor_types: list[int] = []
    if graph_structure not in GRAPH_STRUCTURES:
        raise ValueError(f"unknown chess graph_structure: {graph_structure}")

    for factor_id, move in enumerate(legal_moves):
        for square, role in _move_incidence_squares(board, move, graph_structure):
            var_index_parts.append(square)
            factor_index_parts.append(factor_id)
            edge_attr_parts.append(_edge_features(board, move, square, role))
        factor_types.append(move_factor_type(board, move))

    metadata: dict[str, object] = {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "legal_uci": legal_uci,
        "graph_structure": graph_structure,
    }
    if target_move is not None:
        move = chess.Move.from_uci(target_move) if isinstance(target_move, str) else target_move
        if move not in legal_moves:
            raise ValueError(f"target move {move.uci()} is not legal for {board.fen()}")
        metadata["target_factor_index"] = legal_moves.index(move)
        metadata["target_uci"] = move.uci()
    if value is not None:
        metadata["value"] = float(value)
    if policy_target is not None:
        if isinstance(policy_target, torch.Tensor):
            target_tensor = policy_target.detach().clone().float()
            if target_tensor.shape != (len(legal_moves),):
                raise ValueError(
                    "policy_target tensor must have one probability per legal move, "
                    f"got {tuple(target_tensor.shape)} for {len(legal_moves)} moves"
                )
        else:
            target_tensor = torch.tensor([float(policy_target.get(uci, 0.0)) for uci in legal_uci], dtype=torch.float)
        total = float(target_tensor.sum().item())
        if total <= 0.0:
            raise ValueError("policy_target must assign positive mass to at least one legal move")
        metadata["policy_target"] = target_tensor / total

    return FactorGraphBatch(
        x_var=x_var,
        x_factor=x_factor,
        var_index=torch.tensor(var_index_parts, dtype=torch.long),
        factor_index=torch.tensor(factor_index_parts, dtype=torch.long),
        edge_attr=torch.tensor(edge_attr_parts, dtype=torch.float).reshape(-1, MOVE_EDGE_FEATURE_DIM),
        factor_type=torch.tensor(factor_types, dtype=torch.long),
        metadata=metadata,
    ).validate()


@dataclass(frozen=True)
class ChessExample:
    fen: str
    move_uci: str
    value: float | None = None


def iter_pgn_examples(path: str | Path, max_positions: int | None = None) -> Iterator[ChessExample]:
    emitted = 0
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            result = game.headers.get("Result", "*")
            board = game.board()
            for move in game.mainline_moves():
                value = result_to_value(result, board.turn)
                yield ChessExample(fen=board.fen(), move_uci=move.uci(), value=value)
                emitted += 1
                if max_positions is not None and emitted >= max_positions:
                    return
                board.push(move)


def iter_csv_examples(path: str | Path, max_positions: int | None = None) -> Iterator[ChessExample]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            if max_positions is not None and idx >= max_positions:
                return
            value = row.get("value")
            result = row.get("result")
            board = chess.Board(row["fen"])
            parsed_value = float(value) if value not in (None, "") else result_to_value(result or "*", board.turn)
            yield ChessExample(fen=row["fen"], move_uci=row["move"], value=parsed_value)


class ChessPolicyDataset(Dataset):
    """Supervised chess positions from PGN or CSV.

    CSV files must contain `fen` and `move` columns and may contain either
    `value` in side-to-move perspective or a PGN-style `result`.
    """

    def __init__(self, path: str | Path, max_positions: int | None = None, graph_structure: str = "basic"):
        self.path = Path(path)
        self.graph_structure = graph_structure
        if self.path.suffix.lower() == ".pgn":
            examples = iter_pgn_examples(self.path, max_positions)
        else:
            examples = iter_csv_examples(self.path, max_positions)
        self.examples = list(examples)
        if not self.examples:
            raise ValueError(f"no chess examples found in {self.path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> FactorGraphBatch:
        example = self.examples[idx]
        return board_to_factor_graph(
            chess.Board(example.fen),
            target_move=example.move_uci,
            value=example.value,
            graph_structure=self.graph_structure,
        )


class HeuristicChessDataset(Dataset):
    """Small deterministic bootstrap dataset when no PGN/CSV is available.

    It samples legal plies from randomized openings and labels the move preferred
    by a simple tactical heuristic. This is not a strength target; it is a smoke
    dataset for validating the FGNN chess policy/value path end-to-end.
    """

    def __init__(
        self,
        num_positions: int = 512,
        max_random_plies: int = 20,
        seed: int = 42,
        graph_structure: str = "basic",
    ):
        self.graph_structure = graph_structure
        self.examples = list(self._make_examples(num_positions, max_random_plies, seed))

    def _make_examples(
        self, num_positions: int, max_random_plies: int, seed: int
    ) -> Iterable[ChessExample]:
        import random

        rng = random.Random(seed)
        for _ in range(num_positions):
            board = chess.Board()
            for _ply in range(rng.randint(0, max_random_plies)):
                legal = list(board.legal_moves)
                if not legal:
                    break
                board.push(rng.choice(legal))
            legal = list(board.legal_moves)
            if not legal:
                continue
            scored = [(self._score_move(board, move), move) for move in legal]
            _, best_move = max(scored, key=lambda item: item[0])
            yield ChessExample(fen=board.fen(), move_uci=best_move.uci(), value=self._material_value(board))

    @staticmethod
    def _material_value(board: chess.Board) -> float:
        piece_values = {
            chess.PAWN: 1.0,
            chess.KNIGHT: 3.0,
            chess.BISHOP: 3.2,
            chess.ROOK: 5.0,
            chess.QUEEN: 9.0,
        }
        score = 0.0
        for piece_type, value in piece_values.items():
            score += len(board.pieces(piece_type, board.turn)) * value
            score -= len(board.pieces(piece_type, not board.turn)) * value
        return max(-1.0, min(1.0, score / 20.0))

    @classmethod
    def _score_move(cls, board: chess.Board, move: chess.Move) -> float:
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
        score += cls._material_value(board)
        board.pop()
        return score

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> FactorGraphBatch:
        example = self.examples[idx]
        return board_to_factor_graph(
            chess.Board(example.fen),
            example.move_uci,
            example.value,
            graph_structure=self.graph_structure,
        )
