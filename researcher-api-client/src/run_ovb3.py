"""Play benchmark hands as ovb3, reading the API key from the .env file in D:/benchmark-gtow.

    uv run python run_ovb3.py --num-hands 100

Every hand played here counts on the public leaderboard.
"""

import asyncio
from pathlib import Path

from fire import Fire

from main import main


def _load_key() -> str:
    env = Path(__file__).resolve().parents[2] / ".env"
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("GTOW_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(f"GTOW_API_KEY not found in {env}")


def run(num_hands: int = 100, num_concurrent_hands: int = 5):
    asyncio.run(main(key=_load_key(), agent_type="ovb3", num_hands=num_hands, num_concurrent_hands=num_concurrent_hands))


if __name__ == "__main__":
    Fire(run)
