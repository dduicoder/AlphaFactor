import chess

from src.chess_bot import _guard_score_move, choose_move_with_tactical_guard


def test_tactical_guard_strongly_penalizes_claimable_repetition() -> None:
    board = repeated_bishop_shuffle_position()

    repeated_bishop_shuffle = chess.Move.from_uci("e3f4")
    active_queen_check = chess.Move.from_uci("h5h7")

    assert repeated_bishop_shuffle in board.legal_moves
    assert active_queen_check in board.legal_moves
    assert _guard_score_move(board, active_queen_check) > _guard_score_move(board, repeated_bishop_shuffle) + 40.0


def test_tactical_guard_overrides_model_repetition(monkeypatch) -> None:
    board = repeated_bishop_shuffle_position()
    repeated_bishop_shuffle = chess.Move.from_uci("e3f4")

    def repeated_model_move(*_args, **_kwargs) -> chess.Move:
        return repeated_bishop_shuffle

    monkeypatch.setattr("src.chess_bot.choose_move", repeated_model_move)

    guarded_move = choose_move_with_tactical_guard(object(), board, object())

    assert guarded_move == chess.Move.from_uci("h5h7")


def repeated_bishop_shuffle_position() -> chess.Board:
    board = chess.Board()
    for uci in [
        "e2e4",
        "f7f5",
        "e4f5",
        "a7a6",
        "d2d4",
        "e8f7",
        "d1h5",
        "f7f6",
        "c1g5",
        "f6f5",
        "g5e3",
        "f5e6",
        "d4d5",
        "e6d6",
        "e3f4",
        "d6c5",
        "f4e3",
        "c5d6",
    ]:
        board.push(chess.Move.from_uci(uci))
    return board
