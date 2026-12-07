//! ovb3-solver: reads one JSON request per line on stdin, writes one JSON reply per line.
//!
//! A request describes a postflop spot from the start of a street (the "root"): both ranges,
//! pot, effective stack, and everything that has happened since (actions and dealt cards).
//! Bet sizes that actually occurred are added to the tree before solving, so the opponent's
//! real sizing is solved for rather than translated to a nearby size.

use postflop_solver::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[derive(Deserialize)]
struct Step {
    t: String, // "k" check, "c" call, "f" fold, "b" bet/raise to `amt`, "d" deal `card`
    amt: Option<i32>,
    card: Option<String>,
}

#[derive(Deserialize)]
struct Request {
    id: Option<u64>,
    board: String,
    oop: Vec<(String, f32)>,
    ip: Vec<(String, f32)>,
    pot: i32,
    stack: i32,
    history: Vec<Step>,
    hero: usize,
    hand: String,
    flop_sizes: Option<[String; 2]>, // [bet, raise]
    turn_sizes: [String; 2],
    river_sizes: [String; 2],
    max_iter: u32,
    target: f32, // exploitability target as a fraction of the pot
    max_memory_gb: Option<f64>,
    max_ms: Option<u128>, // stop iterating after this much time, whatever the exploitability
    dry_run: Option<bool>, // only build the tree and report its size
    dump: Option<bool>,    // batch mode: return per-hand root EVs for both players (history must be empty)
    dump_nodes: Option<bool>, // with dump: also return the strategy at every node of the first street
    ranges: Option<bool>, // return both players' ranges at the node the history leads to, instead of a strategy
}

#[derive(Serialize)]
struct Node {
    line: String,  // actions from the root, e.g. "k b250 c"
    player: usize, // 0 = OOP, 1 = IP
    actions: Vec<(String, i32)>,
    strategy: Vec<f32>, // actions x hands, row-major by action
}

#[derive(Serialize, Default)]
struct Reply {
    id: Option<u64>,
    ok: bool,
    error: Option<String>,
    actions: Vec<(String, i32)>,
    probs: Vec<f32>,
    evs: Vec<f32>,
    exploitability: f32,
    memory_gb: f64,
    solve_ms: u128,
    cached: bool,
    translated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    hands: Option<[Vec<String>; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    root_ev: Option<[Vec<f32>; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    root_equity: Option<[Vec<f32>; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nodes: Option<Vec<Node>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weights: Option<[Vec<f32>; 2]>,
}

fn walk(game: &mut PostFlopGame, path: &mut Vec<usize>, label: &str, out: &mut Vec<Node>) {
    game.apply_history(path);
    if game.is_terminal_node() || game.is_chance_node() {
        return;
    }
    let actions = game.available_actions();
    game.cache_normalized_weights();
    let strategy = game.strategy().iter().map(|x| (x * 1000.0).round() / 1000.0).collect();
    out.push(Node {
        line: label.trim().to_string(),
        player: game.current_player(),
        actions: actions.iter().map(|a| describe(*a)).collect(),
        strategy,
    });
    for (i, action) in actions.iter().enumerate() {
        let (t, amt) = describe(*action);
        let next = if amt > 0 { format!("{label} {t}{amt}") } else { format!("{label} {t}") };
        path.push(i);
        walk(game, path, &next, out);
        path.pop();
    }
}

fn parse_range(items: &[(String, f32)]) -> Result<Range, String> {
    let mut hands = Vec::with_capacity(items.len());
    let mut weights = Vec::with_capacity(items.len());
    for (hand, weight) in items {
        if hand.len() != 4 {
            return Err(format!("bad hand {hand}"));
        }
        hands.push((card_from_str(&hand[0..2])?, card_from_str(&hand[2..4])?));
        weights.push(weight.clamp(0.0, 1.0));
    }
    Range::from_hands_weights(&hands, &weights)
}

fn amount_of(action: Action) -> Option<i32> {
    match action {
        Action::Bet(a) | Action::Raise(a) | Action::AllIn(a) => Some(a),
        _ => None,
    }
}

fn describe(action: Action) -> (String, i32) {
    match action {
        Action::Fold => ("f".into(), 0),
        Action::Check => ("k".into(), 0),
        Action::Call => ("c".into(), 0),
        Action::Bet(a) | Action::Raise(a) => ("b".into(), a),
        Action::AllIn(a) => ("a".into(), a),
        _ => ("?".into(), 0),
    }
}

struct Solved {
    key: String,
    game: PostFlopGame,
    exploitability: f32,
    memory_gb: f64,
}

fn handle(req: &Request, cache: &mut VecDeque<Solved>) -> Result<Reply, String> {
    let board: Vec<u8> = (0..req.board.len() / 2)
        .map(|i| card_from_str(&req.board[2 * i..2 * i + 2]))
        .collect::<Result<_, _>>()?;
    if board.len() < 3 || board.len() > 5 {
        return Err("board must have 3 to 5 cards".into());
    }
    let state = match board.len() {
        3 => BoardState::Flop,
        4 => BoardState::Turn,
        _ => BoardState::River,
    };
    let sizes = |pair: &[String; 2]| -> Result<[BetSizeOptions; 2], String> {
        let s = BetSizeOptions::try_from((pair[0].as_str(), pair[1].as_str()))?;
        Ok([s.clone(), s])
    };
    let flop_pair = req.flop_sizes.clone().unwrap_or_else(|| req.turn_sizes.clone());
    let tree_config = TreeConfig {
        initial_state: state,
        starting_pot: req.pot,
        effective_stack: req.stack,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: sizes(&flop_pair)?,
        turn_bet_sizes: sizes(&req.turn_sizes)?,
        river_bet_sizes: sizes(&req.river_sizes)?,
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    };
    let mut tree = ActionTree::new(tree_config)?;

    // Walk the history through the action tree, adding any bet size that is not in it.
    let mut line: Vec<Option<Action>> = Vec::new(); // None = chance
    let mut translated = false;
    for step in &req.history {
        let action = match step.t.as_str() {
            "d" => {
                line.push(None);
                continue;
            }
            "k" => Action::Check,
            "c" => Action::Call,
            "f" => Action::Fold,
            "b" => {
                let amt = step.amt.ok_or("bet without amount")?;
                let find = |tree: &ActionTree| {
                    tree.available_actions().iter().copied().find(|a| amount_of(*a) == Some(amt))
                };
                match find(&tree) {
                    Some(a) => a,
                    None => {
                        let added = [Action::Bet(amt), Action::Raise(amt), Action::AllIn(amt)]
                            .into_iter()
                            .any(|a| tree.add_action(a).is_ok());
                        match (added, find(&tree)) {
                            (true, Some(a)) => a,
                            _ => {
                                // could not be added (e.g. below the minimum): nearest size
                                translated = true;
                                tree.available_actions()
                                    .iter()
                                    .copied()
                                    .filter(|a| amount_of(*a).is_some())
                                    .min_by_key(|a| (amount_of(*a).unwrap() - amt).abs())
                                    .ok_or("no bet action available")?
                            }
                        }
                    }
                }
            }
            other => return Err(format!("unknown step {other}")),
        };
        tree.play(action)?;
        line.push(Some(action));
    }
    tree.back_to_root();

    let mut key_ranges = 0u64;
    for (i, (h, w)) in req.oop.iter().chain(req.ip.iter()).enumerate() {
        let mut x = (w.to_bits() as u64) ^ ((i as u64) << 32);
        for b in h.bytes() {
            x = x.wrapping_mul(1099511628211).wrapping_add(b as u64);
        }
        key_ranges = key_ranges.rotate_left(5) ^ x.wrapping_mul(0x9E3779B97F4A7C15);
    }
    let key = format!(
        "{}|{}|{}|{:?}|{:?}|{:?}|{}|{:?}|{}|{}",
        req.board,
        req.pot,
        req.stack,
        flop_pair,
        req.turn_sizes,
        req.river_sizes,
        key_ranges,
        tree.added_lines(),
        req.max_iter,
        req.target
    );

    let mut reply = Reply { id: req.id, ok: true, translated, ..Default::default() };
    let position = cache.iter().position(|s| s.key == key);
    let mut solved = match position {
        Some(i) => {
            reply.cached = true;
            cache.remove(i).unwrap()
        }
        None => {
            let card_config = CardConfig {
                range: [parse_range(&req.oop)?, parse_range(&req.ip)?],
                flop: [board[0], board[1], board[2]],
                turn: if board.len() >= 4 { board[3] } else { NOT_DEALT },
                river: if board.len() == 5 { board[4] } else { NOT_DEALT },
            };
            let mut game = PostFlopGame::with_config(card_config, tree)?;
            let (raw, compressed) = game.memory_usage();
            let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
            let limit = req.max_memory_gb.unwrap_or(24.0);
            let compress = gb(raw) > limit / 2.0;
            let memory_gb = if compress { gb(compressed) } else { gb(raw) };
            if req.dry_run.unwrap_or(false) {
                reply.memory_gb = gb(raw);
                return Ok(reply);
            }
            if memory_gb > limit {
                return Err(format!("tree needs {memory_gb:.1} GB, over the {limit:.1} GB limit"));
            }
            // free cached games first so two large trees never coexist
            if memory_gb > 2.0 {
                cache.clear();
            }
            game.allocate_memory(compress);
            let start = Instant::now();
            let exploitability = match req.max_ms {
                None => solve(&mut game, req.max_iter, req.pot as f32 * req.target, false),
                Some(budget) => {
                    // same loop as `solve`, with a clock: the exploitability check costs about one
                    // iteration, so it runs every 10 iterations and once at the end
                    let goal = req.pot as f32 * req.target;
                    let mut t = 0;
                    let mut exploitability = f32::INFINITY;
                    while t < req.max_iter && start.elapsed().as_millis() < budget {
                        solve_step(&game, t);
                        t += 1;
                        if t % 10 == 0 {
                            exploitability = compute_exploitability(&game);
                            if exploitability <= goal {
                                break;
                            }
                        }
                    }
                    if t % 10 != 0 || t == 0 {
                        exploitability = compute_exploitability(&game);
                    }
                    finalize(&mut game);
                    exploitability
                }
            };
            reply.solve_ms = start.elapsed().as_millis();
            Solved { key, game, exploitability, memory_gb }
        }
    };
    reply.exploitability = solved.exploitability;
    reply.memory_gb = solved.memory_gb;

    if req.dump.unwrap_or(false) {
        let game = &mut solved.game;
        game.back_to_root();
        game.cache_normalized_weights();
        reply.hands = Some([holes_to_strings(game.private_cards(0))?, holes_to_strings(game.private_cards(1))?]);
        reply.root_ev = Some([game.expected_values(0), game.expected_values(1)]);
        reply.root_equity = Some([game.equity(0), game.equity(1)]);
        if req.dump_nodes.unwrap_or(false) {
            let mut nodes = Vec::new();
            walk(game, &mut Vec::new(), "", &mut nodes);
            reply.nodes = Some(nodes);
        }
        return Ok(reply); // the game is dropped: batch solves are never reused
    }

    let result = (|| -> Result<(), String> {
        let game = &mut solved.game;
        game.back_to_root();
        for (step, played) in req.history.iter().zip(line.iter()) {
            match played {
                None => {
                    if !game.is_chance_node() {
                        return Err("deal at a non-chance node".into());
                    }
                    let card = card_from_str(step.card.as_deref().ok_or("deal without card")?)?;
                    if game.possible_cards() & (1u64 << card) == 0 {
                        return Err("dealt card is not possible".into());
                    }
                    game.play(card as usize);
                }
                Some(action) => {
                    if game.is_chance_node() || game.is_terminal_node() {
                        return Err("action at a chance or terminal node".into());
                    }
                    let index = game
                        .available_actions()
                        .iter()
                        .position(|a| a == action)
                        .ok_or_else(|| format!("action {action:?} missing from solved tree"))?;
                    game.play(index);
                }
            }
        }
        if game.is_chance_node() || game.is_terminal_node() {
            return Err("history ends at a chance or terminal node".into());
        }
        if req.ranges.unwrap_or(false) {
            // how often each hand reaches this node under the solved strategies
            reply.hands = Some([holes_to_strings(game.private_cards(0))?, holes_to_strings(game.private_cards(1))?]);
            reply.weights = Some([game.weights(0).to_vec(), game.weights(1).to_vec()]);
            return Ok(());
        }
        if game.current_player() != req.hero {
            return Err(format!("solver expects player {} to act", game.current_player()));
        }
        let c1 = card_from_str(&req.hand[0..2])?;
        let c2 = card_from_str(&req.hand[2..4])?;
        let wanted = (c1.min(c2), c1.max(c2));
        let cards = game.private_cards(req.hero);
        let n = cards.len();
        let index = cards
            .iter()
            .position(|&(a, b)| (a.min(b), a.max(b)) == wanted)
            .ok_or("hero hand is not in hero's range")?;
        let actions = game.available_actions();
        game.cache_normalized_weights();
        let strategy = game.strategy();
        let evs = game.expected_values_detail(req.hero);
        for (i, action) in actions.iter().enumerate() {
            reply.actions.push(describe(*action));
            reply.probs.push(strategy[i * n + index]);
            reply.evs.push(evs[i * n + index]);
        }
        Ok(())
    })();

    cache.push_back(solved);
    while cache.len() > 6 {
        cache.pop_front();
    }
    result.map(|_| reply)
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::stdout();
    let mut cache: VecDeque<Solved> = VecDeque::new();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Request>(&line) {
            Ok(req) => {
                let id = req.id;
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle(&req, &mut cache)));
                match outcome {
                    Ok(Ok(reply)) => reply,
                    Ok(Err(error)) => Reply { id, error: Some(error), ..Default::default() },
                    Err(_) => {
                        cache.clear();
                        Reply { id, error: Some("solver panicked".into()), ..Default::default() }
                    }
                }
            }
            Err(e) => Reply { error: Some(format!("bad request: {e}")), ..Default::default() },
        };
        let _ = writeln!(out, "{}", serde_json::to_string(&reply).unwrap());
        let _ = out.flush();
    }
}
