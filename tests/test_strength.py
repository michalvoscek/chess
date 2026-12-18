"""Stockfish benchmark checks that run without an engine or training data."""

import asyncio
from contextlib import chdir
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import chess.engine
import numpy as np
import torch

import plot_loss
import train
from fen_codec import RECORD_DTYPE
from infer import build_record
from move_vocab import MOVE_VOCAB_SIZE, NONE_MOVE, move_id_of_uci, move_vocab
from prepare_strength import analyse_positions, select_positions
from strength import StrengthBenchmark


class StrengthTests(unittest.TestCase):
    def test_training_rejects_strength_cache_override(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            train.parse_args(["--strength", "other.npz"])
        self.assertEqual(error.exception.code, 2)

    def test_checkpoint_loss_respects_batch_size(self):
        records = np.zeros(5, dtype=RECORD_DTYPE)
        legal_ids = np.tile([0, 1], 5)
        offsets = np.arange(0, 11, 2)
        model = Mock(side_effect=lambda batch: torch.zeros(len(batch["elo"]), 2))
        loss = train.evaluate_loss(model, torch.device("cpu"), records, legal_ids, offsets, False, batch_size=2)
        self.assertEqual([len(call.args[0]["elo"]) for call in model.call_args_list], [2, 2, 1])
        self.assertAlmostEqual(loss, math.log(2))

    def test_checkpoint_plots_loss_and_strength_together(self):
        metrics = {"acpl": 10, "score_loss": 0.02, "blunder_rate": 0.05, "best_move_rate": 0.7}
        benchmark = Mock()
        benchmark.evaluate.return_value = {"benchmark": "test", "positions": 1, "levels": {"800": metrics}}
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch("sys.argv", ["plot_loss.py"]):
            model = Mock()
            train.log_checkpoint("test.pt", 100, 1.5, benchmark, model, batch_size=2)
            benchmark.evaluate.assert_called_once_with(model, 2)
            plot_loss.main()
            self.assertTrue(Path("plots/loss_curve.png").is_file())
            self.assertTrue(Path("plots/strength_curve.png").is_file())

    def test_plot_handles_history_before_first_strength_row(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch("sys.argv", ["plot_loss.py"]):
            train.append_history({"kind": "eval", "samples": 100, "loss": 1.5})
            plot_loss.main()
            self.assertTrue(Path("plots/loss_curve.png").is_file())
            self.assertFalse(Path("plots/strength_curve.png").exists())

    def test_fixed_sample_keeps_history_and_skips_duplicate_positions(self):
        board = chess.Board()
        start = build_record(board, 8, [])
        board.push_san("e4")
        after = build_record(board, 16, board.move_stack)
        records = np.concatenate([start, start, after])
        sample, boards = select_positions(records, 2)
        self.assertEqual(len({b.fen() for b in boards}), 2)
        self.assertIn(move_id_of_uci("e2e4"), sample["history"][:, -1])
        np.testing.assert_array_equal(sample, select_positions(records, 2)[0])

    def test_analysis_uses_movers_view_and_requires_every_legal_move(self):
        board = chess.Board()
        board.push_san("e4")
        moves = list(board.legal_moves)
        engine = AsyncMock()
        lines = [
            {"pv": [move], "score": chess.engine.PovScore(chess.engine.Mate(-2), chess.WHITE),
             "wdl": chess.engine.PovWdl(chess.engine.Wdl(0, 0, 1000), chess.WHITE)}
            for move in moves
        ]
        engine.analyse.return_value = lines
        ids, cp, expected = asyncio.run(analyse_positions(engine, [board], 10))
        self.assertEqual(ids[0].tolist(), [move_id_of_uci(m.uci()) for m in moves])
        self.assertEqual(cp[0, 0], 1000)
        self.assertEqual(expected[0, 0], 1)
        lines.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            asyncio.run(analyse_positions(engine, [board], 10))

    def test_weighted_metrics_mask_padding_and_illegal_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strength.npz"
            np.savez(
                path, records=np.zeros(2, dtype=RECORD_DTYPE),
                ids=[[1, 2, NONE_MOVE], [2, 3, 4]],
                cp=[[100, 0, 0], [50, 20, -10]],
                expected=[[0.6, 0.5, 0], [0.5, 0.45, 0.3]],
                engine="test", depth=10, moves_fingerprint=move_vocab()[0]["fingerprint"],
            )
            benchmark = StrengthBenchmark(path, torch.device("cpu"))

        seen = []

        class Policy(torch.nn.Module):
            def forward(self, batch):
                seen.extend(batch["elo"].tolist())
                logits = torch.full((len(batch["elo"]), MOVE_VOCAB_SIZE), 100.0)
                logits[:, 1] = math.log(3)
                logits[:, 2:5] = 0
                return logits

        model = Policy()
        levels = benchmark.evaluate(model, batch_size=1)["levels"]
        self.assertTrue(model.training)
        self.assertEqual(seen, [8, 8, 16, 16, 25, 25])
        self.assertEqual(list(levels), ["800", "1600", "2500"])
        # Two equally weighted positions with policies (3/4, 1/4) and (1/3, 1/3, 1/3).
        for stats in levels.values():
            self.assertAlmostEqual(stats["acpl"], (25 + 30) / 2, places=5)
            self.assertAlmostEqual(stats["blunder_rate"], (1 / 4 + 1 / 3) / 2)
            self.assertAlmostEqual(stats["best_move_rate"], (3 / 4 + 1 / 3) / 2)
            self.assertAlmostEqual(stats["score_loss"], (0.1 / 4 + 0.25 / 3) / 2)
        model.eval()
        self.assertEqual(benchmark.evaluate(model, batch_size=2)["levels"], levels)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
