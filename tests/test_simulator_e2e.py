from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brotato_bot.config import load_config
from brotato_bot.simulator import BrotatoArenaSimulator, run_demo


def test_end_to_end_bot_outperforms_standing_still_and_loots() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    cfg.steering.mode = "balanced"

    # Baseline: standing still for 12 seconds gets hit repeatedly
    idle_sim = BrotatoArenaSimulator(seed=42)
    dt = 1.0 / 30.0
    for _ in range(int(12.0 / dt)):
        idle_sim.step(0.0, 0.0, dt)

    # Full CV + Tracker + Context Steering AI for 12 seconds
    bot_stats = run_demo(cfg, seconds=12.0, headless=True)

    assert idle_sim.hits_taken >= 4
    assert bot_stats["hits_taken"] <= 2
    assert bot_stats["hits_taken"] < idle_sim.hits_taken
    assert bot_stats["pickups_collected"] >= 3
