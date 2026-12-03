# ovb3

A heads-up no-limit hold'em agent (200bb, blinds 50/100) and a browser page for playing against it.

This repository is the source code offered to users of the play page, as required by section 13
of the GNU Affero General Public License.

## Contents

- `researcher-api-client/src/ovb3_agent.py` — the agent (v1: charts and equity; v2: adds real-time
  turn and river solving)
- `researcher-api-client/src/solver_client.py` — client for the solver service
- `researcher-api-client/src/play_ui.py`, `play_ui.html`, `play_db.py` — the play page: login,
  four shared tables, games of 100 hands, lobby, leaderboard, hand review notes
- `researcher-api-client/src/qa_autoplay.py` — scripted test players for the play page
- `researcher-api-client/src/preflop_solve.py` — preflop range solving (work in progress)
- `researcher-api-client/src/sim.py` — offline simulator
- `solver/` — `ovb3-solver`, a Rust JSON service around postflop-solver
- `vendor/postflop-solver/` — https://github.com/b-inary/postflop-solver at commit `9d1509f`,
  with three lines in `src/action_tree.rs` patched so it builds on current Rust

## Run

1. Install Rust and [uv](https://docs.astral.sh/uv/).
2. `cargo build --release` inside `solver/`.
3. `uv run python -m play_ui` inside `researcher-api-client/src`, then open http://127.0.0.1:8765.

The first person to register becomes the admin. The invite code for registration is written to
`data/play_invite.txt` on first start. Player data stays in `data/play.db` on the host.

`run_ovb3.py` plays on the GTO Wizard benchmark and needs your own API key in a `.env` file.
Never commit that file.

## Licence

Everything written for ovb3 is licensed under AGPL-3.0-or-later (see `LICENSE`), as is
postflop-solver in `vendor/`.

The files `main.py`, `models.py`, `poker_agent.py`, `utils.py`, `pyproject.toml`, `uv.lock` and the
configuration files in `researcher-api-client/` come from
https://github.com/gtowizard-ai/researcher-api-client (commit `1cfb640`). That repository states
no licence; those files remain the property of their authors and are included unchanged or with
small changes so the project can be run.

No warranty. This is a hobby project and is not affiliated with GTO Wizard.
