"""Measure the model's move distribution against cached Stockfish analysis."""

import hashlib
import os

import numpy as np
import torch

from model import make_batch
from move_vocab import NONE_MOVE, move_vocab

STRENGTH_PATH = os.path.join("data", "strength.npz")
RATINGS = (800, 1600, 2500)


class StrengthBenchmark:
    def __init__(self, path, device):
        if not os.path.isfile(path):
            raise SystemExit(f"error: no benchmark at {path}, restore the file from Git")
        self.device = device
        with open(path, "rb") as file:
            fingerprint = hashlib.sha256(file.read()).hexdigest()[:12]
            file.seek(0)
            with np.load(file) as data:
                if data["moves_fingerprint"].item() != move_vocab()[0]["fingerprint"]:
                    raise SystemExit("error: strength benchmark and moves.json use different vocabularies")
                self.records = data["records"]
                self.ids = torch.as_tensor(data["ids"], dtype=torch.long, device=device)
                cp, expected = data["cp"], data["expected"]
                self.name = f"{data['engine']} depth {data['depth']} ({fingerprint})"
        # Column zero is Stockfish's first choice. Round away floating-point
        # noise at the ten-percentage-point blunder threshold.
        self.cp_loss = (cp[:, :1] - cp).clip(min=0)
        self.score_loss = (expected[:, :1] - expected).clip(min=0).round(6)

    @torch.no_grad()
    def evaluate(self, model, batch_size):
        print(f"strength on {len(self.records)} positions against {self.name}")
        was_training = model.training
        model.eval()
        levels = {}
        try:
            for rating in RATINGS:
                parts = []
                for start in range(0, len(self.records), batch_size):
                    rows = slice(start, start + batch_size)
                    batch = make_batch(self.records[rows], self.device)
                    batch["elo"].fill_(rating // 100)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        logits = model(batch)
                    ids = self.ids[rows]
                    legal = logits.gather(1, ids).float().masked_fill(ids == NONE_MOVE, -torch.inf)
                    parts.append(torch.softmax(legal, dim=1))
                probs = torch.cat(parts).cpu().numpy()
                stats = {
                    "acpl": float((probs * self.cp_loss).sum(axis=1).mean()),
                    "blunder_rate": float((probs * (self.score_loss >= 0.1)).sum(axis=1).mean()),
                    "best_move_rate": float(probs[:, 0].mean()),
                    "score_loss": float((probs * self.score_loss).sum(axis=1).mean()),
                }
                levels[str(rating)] = stats
                print(
                    f"  Elo {rating:4}  ACPL {stats['acpl']:.2f}  blunders {stats['blunder_rate']:.2%}"
                    f"  best move {stats['best_move_rate']:.2%}  score loss {stats['score_loss']:.2%}"
                )
        finally:
            model.train(was_training)
        return {"benchmark": self.name, "positions": len(self.records), "levels": levels}
