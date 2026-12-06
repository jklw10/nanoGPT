Project Philosophy & Goals (README)
Core Thesis
Intelligence in biological agents does not emerge from dense, hand-engineered scorecards or external rule oracles. It emerges from active inference inside a recurrent, asynchronous, self-organizing network driven only by sparse terminal outcomes. Chess is used here strictly as a fast, unforgiving testbed; every cognitive mechanism is constrained to remain natively robotics-capable.
1. Pure Sparse Outcomes ("Success or Nada")
Goal: Ground learning strictly in binary/ternary terminal outcomes (success, failure, or neutral) without dense reward shaping, material heuristics, move-quality scores, or survival-time bonuses.
Reasoning: The real world rarely tells an embodied agent how well it is succeeding mid-task—only whether it succeeded, failed, or nothing happened yet. Introducing domain shortcuts (like piece counts or duration heuristics) teaches the system to exploit proxy scores rather than build genuine predictive models. Even though evolution eventually layered richer proxy mechanisms (such as mirror-like social/internal evaluators) on top of raw survival, those belong at a higher level after the foundational sparse-reward dynamics work.
2. Unclipped Somatic Stress & Homeostatic Equilibrium
Goal: Encode terminal success and failure as smooth, unclipped shifts in internal somatic stress that modulate internal noise and learning sensitivity, using bounded asymptotic dynamics with gentle homeostatic decay.
Reasoning: If stress hits a hard ceiling or floor, subsequent successes or failures get silently discarded—the agent goes deaf to new outcomes simply because it happened to be saturated. Keeping stress asymptotic and leaky ensures every single outcome still perturbs internal state while naturally settling into an equilibrium under prolonged streaks.
3. Recursive Internal Error Sharing & Learning Progress
Goal: Drive internal adaptation from learning progress and self-estimated vs. actual internal error, sharing that surprise forward across the network rather than minimizing raw prediction error or action entropy.
Reasoning:
Minimizing raw prediction error alone encourages sensory collapse or seeking trivial, static states where nothing surprises the agent.
Minimizing action entropy blindly hardens arbitrary early habits into rigid repetitive loops.
Comparing actual internal loss against what the system estimated its own loss would be creates an internal currency of surprise ("better or worse than expected"). Injecting exploratory noise where progress stalls—and feeding those fluctuations forward—lets nodes signal upstream decisions about whether recent actions improved or worsened internal predictability.
4. Asynchronous, Variable-Depth Deliberation
Goal: Allow computation depth to vary dynamically per situation, terminating deliberation strictly through internal node consensus and velocity settling rather than fixed step counts or external environment hints.
Reasoning: Easy reactions should commit quickly while ambiguous or threatening situations should recruit deeper recurrent settling—without ever peeking at external legality or oracle masks inside the thinking loop. Keeping deliberation purely internal ensures the cognitive core transfers directly to continuous physical control.
5. Clean Separation Between Cognition and Embodiment
Goal: Keep the entire internal network blind to domain rules and legal-move filters, confining physical/rule constraints strictly to the sensor and actuator boundary.
Reasoning: A robotic controller does not receive a discrete oracle list of "valid trajectories" inside its cortex; its muscles and joints simply impose physical limits at execution time. Keeping motor learning blind to legality masks prevents the network from relying on board-game scaffolding that vanishes in physical environments.
6. Anti-Lottery Ensemble Evaluation
Goal: Evaluate hyperparameter regimes across multiple independent agent initializations using robust middle-representative metrics (medoids and trimmed means) paired with scale-invariant internal diagnostics.
Reasoning: In sparse-reward domains, averaging across small samples or picking single top scorers rewards statistical flukes ("golden tickets") and deterministic memorization of narrow opponent lines. Requiring consensus across independent runs and penalizing variance isolates configurations that learn reliably rather than getting lucky once.


## 1. Core Architectural Rules (Do Not Break)

### A. Never slice or pad weights in the main training loop
- Keep `w_agent` and `b_agent` merged into a single `agent_mask = w_agent | b_agent` call to `deliberate_and_train_ply_full` with `agent_idx=None`.
- Why: Slicing `w1.weight[active_idx]` + `_pad_krep` + scatter writes moves `~5–8 GB/ply` of pure copies and breaks CUDA graph static weight pointers.
- Inactive slots (`~agent_mask`) are masked in-place at output/weight writeback (`torch.where(active_mask, ...)`), keeping `B=4096` static.

### B. Keep `fp32` master weights + `fp16` inference buffers in sync
- Master weights (`w1.weight`, `router.w_rx`, `router.w_tx`) remain `fp32` so small `dust_lr` (`2e-4 .. 5e-3`) updates do not underflow.
- Inference matmuls (`forward_p`, `read_p`, `emit_p`) read `weight_fp16`, `w_rx_flat_fp16`, and `w_tx_fp16` (`persistent=False`, excluded from checkpoints).
- **Rule:** Whenever weights are modified outside `_dust_upd_w1` / `_dust_upd_router` (e.g. `load_state_dict`, weight cloning, re-init), call `raw_m.sync_fp16_weights(idx)`.

### C. Keep `read_p` flattened as `(B, D, N*D)`
- `bus` is broadcast across all `N` nodes, so `w_rx_flat_fp16` is stored as `(B, D, N*D)`.
- This turns `131,072` tiny `1x32 @ 32x32` `bmm`s into `4,096` wide `1x32 @ 32x1024` `bmm`s.
- Only revert this if `bus` stops being shared across nodes.

### D. Keep the 3 compilation boundaries clean
1. `_compiled_think_loop` (`mode="reduce-overhead"`, `dynamic=False`):
   - Runs all `thinking_steps` inside **one** CUDA graph.
   - `cudagraph_mark_step_begin()` is called once right before `_compiled_think_loop`, and all returned tensors are `.clone()`d before leaving `forward`.
2. `_compiled_dust_loss` (`mode="reduce-overhead"`, `dynamic=False`):
   - Dedicated 1-step DUST forward (`_dust_loss_p`). Skips `emit_p`, `new_bus`, `settled`, `n_err`, `n_lp` because `dust` only consumes `loss_w1`.
   - Note: In a 1-step call, `tx_jitter` has no mathematical path into `loss_w1`; `_dust_loss_p` preserves exact `l_both` semantics without running `w_tx`.
3. `_compiled_dust_upd_w1` & `_compiled_dust_upd_router` (`mode="default"`, `dynamic=False`):
   - Uses `mode="default"` (Triton fusion, **no** CUDA graph) because they mutate parameter buffers in-place.
   - Fuses `einsum` outer products, clamping, column normalization, masking, and `.half()` mirror writes without allocating `1 GB` temporaries.

---

## 2. Red-Flag Checklist (What Will Cause Regressions)

| Symptom | Likely Cause |
| :--- | :--- |
| `think` jumps back to `800–1400ms` | Dynamic `agent_idx` passed in main loop, `PB` changing per ply, or a `.any()` / `.item()` / Python branch added inside `_think_step` / `_step_p` causing CUDA graph breaks. |
| `dust` jumps back to `200–400ms` | Eager `einsum` or slice assignment added outside `_compiled_dust_upd_*`, or `_dust_loss_p` replaced with full `_step_p`. |
| Agents stop learning after a checkpoint/reset | Weights were modified without calling `sync_fp16_weights()`. |
| Self-play White/Black update asymmetry | Changed `(PLY_STEP_COUNTER - 1) // 2 % 2` back to `% 2` (in self-play, White moves on even plies and Black on odd plies before games desync). |
| Very slow first batch (`~30s/ply`) | Expected cold Triton/Inductor compile whenever `_think_step`, `_step_p`, or `thinking_steps` changes; cached on subsequent runs. |

---

## 3. Safe Future Knobs

- **Faster cold compiles during heavy iteration:** Unroll `_think_loop` as an 8-step compiled chunk called `thinking_steps // 8` times instead of 32 unrolled steps in one graph (loses minimal runtime, cuts compile time substantially, and enables `if committed.all(): break` between chunks).
- **Higher games/sec without kernel rewrites:** Reduce `thinking_steps` (linearly scales `think` at `~6.7 ms/step` for `B=4096`), or compile the `motor + act` tail (`_apply_motor_update` + logit perturbation) with `mode="default"` (`~8–10 ms` savings).
- **Not worth it right now:** Hand-written Triton GEMV+`buntanh` kernels. Even a best-case 2x speedup on `think` only improves total ply time by ~1.3x (`458ms -> ~350ms`) due to `mask + bots` (`157ms`).