#!/usr/bin/env python3
"""Score every legal move in a fixed sample of held-out positions with Stockfish."""

import argparse
import asyncio
import os

import chess.engine
import numpy as np

from fen_codec import RECORD_DTYPE, fields_to_board
from move_vocab import NONE_MOVE, move_id_of_uci, move_vocab
from strength import STRENGTH_PATH
from train import DATA_DIR, positive_int


def select_positions(records, count):
    seen = set()
    indices = []
    boards = []
    for i in np.random.default_rng(0).permutation(len(records)):
        row = records[i]
        board = fields_to_board(row["squares"], row["stm"], row["castling"], row["ep"])
        key = board.fen()
        if key in seen or board.legal_moves.count() < 2:
            continue
        seen.add(key)
        indices.append(i)
        boards.append(board)
        if len(boards) == count:
            return records[indices], boards
    raise SystemExit(f"error: found only {len(boards)} distinct positions with a choice of moves")


async def analyse_positions(engine, boards, depth):
    await engine.configure({"UCI_ShowWDL": True})
    shape = (len(boards), max(board.legal_moves.count() for board in boards))
    ids = np.full(shape, NONE_MOVE, dtype=np.uint16)
    cp = np.zeros(shape, dtype=np.int16)
    expected = np.zeros(shape, dtype=np.float64)
    for i, board in enumerate(boards):
        legal = set(board.legal_moves)
        lines = await engine.analyse(
            board, chess.engine.Limit(depth=depth), multipv=len(legal), game=object()
        )
        if len(lines) != len(legal) or {line["pv"][0] for line in lines} != legal:
            raise ValueError(f"incomplete Stockfish analysis for {board.fen()}")
        # MultiPV lists the engine's first choice first. Keep that order for scoring.
        for j, line in enumerate(lines):
            ids[i, j] = move_id_of_uci(line["pv"][0].uci())
            score = line["score"].pov(board.turn).score(mate_score=100_000)
            cp[i, j] = max(-1000, min(1000, score))
            expected[i, j] = line["wdl"].pov(board.turn).expectation()
        if (i + 1) % 25 == 0 or i + 1 == len(boards):
            print(f"analysed {i + 1}/{len(boards)} positions", flush=True)
    return ids, cp, expected


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", default="stockfish", help="path to the Stockfish executable")
    parser.add_argument("--positions", type=positive_int, default=1000)
    parser.add_argument("--depth", type=positive_int, default=10)
    parser.add_argument("--out", default=STRENGTH_PATH)
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error(f"{args.out} already exists, use --out to keep benchmarks separate")
    records = np.memmap(os.path.join(DATA_DIR, "eval.bin"), dtype=RECORD_DTYPE, mode="r")
    sample, boards = select_positions(records, args.positions)
    try:
        transport, engine = await chess.engine.popen_uci(args.stockfish)
    except FileNotFoundError:
        parser.error("Stockfish not found, specify --stockfish /path/to/stockfish")
    try:
        name = engine.id["name"]
        print(f"{name}, depth {args.depth}, {len(sample)} positions", flush=True)
        ids, cp, expected = await analyse_positions(engine, boards, args.depth)
    finally:
        transport.close()

    with open(args.out, "xb") as file:
        np.savez_compressed(
            file, records=sample, ids=ids, cp=cp, expected=expected,
            engine=name, depth=args.depth, moves_fingerprint=move_vocab()[0]["fingerprint"],
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
