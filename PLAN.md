# Reproducing HWM's Push-T results: plan

Paper: "Hierarchical Planning with Latent World Models", [arXiv:2604.03208](https://arxiv.org/abs/2604.03208) (read from v3).
Agreed 2026-12-03.

## Target

Push-T success rates, paper Table 2, DINO-WM model:

| start-to-goal distance (env steps) | 25 | 50 | 75 |
|---|---|---|---|
| flat planning | 84% | 55% | 17% |
| hierarchical planning (HWM) | 89% | 78% | **61%** |

Our main target is the 75-step column.

## Data and evaluation (reused from ami_jepa's H-JEPA reproduction)

- Code: `~/amilabs/research/ami_jepa`, conda env `ami_jepa`, `HJEPA_HOME=~/hjepa_data`.
- Training data: `$HJEPA_HOME/pusht_expert_train.h5` (18,685 episodes, 2.34M frames, 224 px,
  2-d relative actions, 4-d proprio = agent position + velocity) and `pusht_expert_val.h5`.
  The paper used DINO-WM's own Push-T data (18,500 trajectories) instead.
- Eval tasks: `$HJEPA_HOME/tasks/pusht_goal_offset_75_val.pkl`. 50 start/goal pairs 75 steps
  apart on validation trajectories. Success = block within 20 px and pi/9 rad of the goal at
  any executed step. Tasks that succeed leave the batch.
- Eval loop: ami_jepa's `planning/mpc.py` `MPCPlanner`. Our hierarchical planner plugs in as
  its sub-planner: `plan(obs_0, obs_g, actions, step) -> (normalized actions (b, t, 10), _)`.
  The loop converts actions back to raw units before the env runs them.
- For reference, LeWM with flat planning scores about 47% on these 50 tasks in ami_jepa.

## Decisions

| topic | decision |
|---|---|
| lower-level model | retrain DINO-WM on `pusht_expert` with ami_jepa's `train.py`: frozen DINOv2 ViT-S/14 patch features, ViT predictor, 10-dim action chunks (5 raw steps), training window of 3 frames |
| upper-level model | larger predictor over the same frozen features, 5 random waypoints per sample, transformer macro-action encoder, macro-action statistics queue (4096) saved with the checkpoint |
| training loss | teacher-forced, L1 (the paper's), with no rollout loss |
| planning cost | a setting, default L1 |
| upper level at horizon 1 | skipped; the lower level aims at the real goal. The alternative is not run. |
| rollout history during planning (`max_context`) | a setting per level. Default is the full training window, 3 lower and 4 upper (DINO-WM's planner behaviour); 1 (what H-JEPA uses) is an ablation. The window slides: each step looks back on at most that many latents, starting from 1 real frame. |
| episode budget | run both 90 and 125 env steps (schedules below) |
| horizon schedules | hard-coded lists for now; a rule-based schedule may come later |
| original HWM code/configs | not available; paper gaps are filled from ami_jepa / DINO-WM defaults |

### Budget 90 (ami_jepa's H-JEPA eval; `config.yaml` / `config_hwm_paper.yaml`)

Lower-level steps are 5 env steps. Replan every 3 lower-level steps (15 env steps).

| call | env steps before | upper horizon | lower horizon | lower level aims at | env steps executed |
|---|---|---|---|---|---|
| 1 | 0 | 5 | 3 | first predicted waypoint | 15 |
| 2 | 15 | 4 | 3 | first predicted waypoint | 15 |
| 3 | 30 | 3 | 3 | first predicted waypoint | 15 |
| 4 | 45 | 2 | 3 | first predicted waypoint | 15 |
| 5 | 60 | 1 (skipped) | 3 | real goal | 15 |
| 6 | 75 | 1 (skipped) | 3 | real goal | 15 |

### Budget 125 (the paper's Table 10 setting for distance 75)

`receding_horizon: 5`, `level1.horizon: 5`, `level2.horizon: [5, 4, 3, 2, 1]`.

| call | env steps before | upper horizon | lower horizon | lower level aims at | env steps executed |
|---|---|---|---|---|---|
| 1 | 0 | 5 | 5 | first predicted waypoint | 25 |
| 2 | 25 | 4 | 5 | first predicted waypoint | 25 |
| 3 | 50 | 3 | 5 | first predicted waypoint | 25 |
| 4 | 75 | 2 | 5 | first predicted waypoint | 25 |
| 5 | 100 | 1 (skipped) | 5 | real goal | 25 |

The 125 comes from Table 10's B = 25 lower-level steps x 5 env steps. The paper doesn't
state 125 directly. This schedule spends exactly that budget.

### Paper planner settings, distance 75

- Flat (Table 9): 1000 samples, 20 elites, 20 iterations, variance smoothing 0, horizon 15,
  replan every 5 lower-level steps, B = 25.
- Hierarchical (Table 10), upper level: 1200 samples, 10 elites, 20 iterations, variance
  smoothing 0.9, horizon 5.
- Hierarchical (Table 10), lower level: 1200 samples, 10 elites, 20 iterations, variance
  smoothing 0.8, horizon 5.
- The upper level's search starts from the mean and spread of the saved macro-action queue,
  and samples are clipped to its 2%/98% quantiles. The lower level starts from zero mean and
  unit spread.

## Problems to fix in the existing code

1. `level2_dataloader.py` pads action chunks with zeros but doesn't return a padding mask,
   which `SequenceEncoder` needs. A zero can also be a real action.
2. Level-2 actions aren't normalized. They must use the same normalization as level 1, so
   the macro actions and the lower level's planned actions mean the same thing.
3. Planning cost is squared error. Make it a setting, default L1 (see Decisions).
4. Rollouts look back only one latent. Make it the `max_context` setting (see Decisions).
5. Minor:
   - episodes shorter than 80 frames are dropped (about 11%);
   - the span range is 25-75 rather than the paper's 25-70;
   - queue statistics are collected with dropout on.

Kept as is: the hard-coded upper-level horizon list (one list per budget), and skipping the
upper level at horizon 1.

## Phases and checks

0. **Wiring.** Keep the code here and import ami_jepa (env, normalization, tasks, MPC loop).
   Our planner becomes a sub-planner. Fix problems 1-2.
   *Check:* plan an existing LeWM Push-T checkpoint through our wiring and land near
   ami_jepa's own flat result (about 47%).
1. **Lower-level DINO-WM.** Train on `pusht_expert` with ami_jepa. Before that run, DINO-WM
   training on one GPU was limited by data loading (about 5.5 h per epoch), so use several
   GPUs, or store the DINOv2 features once (about 350 GB at half precision; also used in
   phase 2).
   *Check:* about 85-90% at distance 25 (tasks built from the validation file the same way),
   and about 17% flat at distance 75 with the Table 9 settings. A flat result far from 17%
   tells us how this eval differs from the paper's.
2. **Upper-level model.** Train it over the frozen features.
   *Check:* on validation data, the predicted next waypoint beats copying the current frame
   at every gap length, and the saved macro-action statistics look sensible.
3. **Hierarchical planning.** Run the real model with the 90 and 125 schedules on the
   distance-75 tasks, 3 planner seeds each.
   *Check:* against 61%. If short, vary `max_context` (1 vs full window), L1 vs squared error,
   whether the cost includes position and velocity, and the macro-action size.

## Progress log

### Phase 0 (2026-12-04): wiring, on ami_jepa's released LeWM / HWM-l2 checkpoints (seed 42)

Code: `ami_bridge.py` (model adapter + MPC sub-planner), `eval_pusht.py` (runner),
`config_flat_paper.yaml`, `config_hwm_paper_125.yaml`; settings `cost.metric`,
`level{1,2}.max_context`, `level1.solver.action_clip`, `row_chunk`.

| check | result |
|---|---|
| ami_jepa's GD flat planner run through `eval_pusht.py` | 36%, identical to ami_jepa's own recorded 36%: tasks, budget and success rule wired the same |
| our rollout vs ami_jepa's | GD's plan scores best in our adapter under the history it was optimized with (1): same rollout |
| our CEM, first call, 10 tasks, model cost (L1) | do nothing 1.09, GD 0.66, CEM at paper settings 0.85, CEM at 5x iterations / 4x samples 0.69: CEM correct but weak in the 150-d flat search |
| flat CEM, paper Table 9 settings, LeWM, 50 tasks | 2% (also 2% replanning every 2 steps, L1 or L2, history 1; 0-2% with a +-3 / +-4 clip) |
| flat CEM with 20x the compute (100 iterations, 4000 samples, 40 elites; replan every 2, history 1), with and without a +-3 clip | 0% and 0%. Per call, the model believes the plan reaches cost about 0.5, but the observed cost at the next call stays about 1.1: the plan exploits the model |
| ami_jepa's own MPC-CEM (LeWM paper settings: horizon 5, replan 5, 300 samples, 30 elites, 30 iterations), same checkpoint and tasks | 4%; our CEM at those settings 0%. CEM fails on this checkpoint whoever implements it; not a bug in ours |
| hierarchical CEM on ami_jepa's HWM-l2, its schedule (level 1 horizon 2, replan 2, level 2 [8,7,6,5,4,3,2,1,1], history 1) | 34%; ami_jepa's GD on the same checkpoint 44-52%. In both, tasks succeed only in the last calls, after level 2 drops out |

Findings:
- CEM at the paper's sizes is much weaker than ami_jepa's GD on LeWM; the paper tuned it
  for DINO-WM, so this does not by itself predict DINO-WM results.
- Level-1 CEM proposes actions far outside the data (up to 17-23 normalized std; data within
  about +-7, 99.9% within +-4). The paper doesn't mention clipping; `action_clip` is a
  setting, off by default.
- Level-2 data: random reads from `pusht_expert_train.h5` take about 170 ms per 5-frame
  sample on a cold cache.

### Level-1 training benchmark (2026-12-04, one L40S, Slurm jobs 299809-299811)

ami_jepa `train.py env=pusht_expert encoder=dinov2_dinowm has_decoder=false
objective._target_=hwm_objectives.LatentL1 training.batch_size=256`, 24 loader workers:
- fp32 at batch 256 runs out of memory (8 and 24 workers); bf16 fits, 36 GB peak.
- bf16: 1.16 s per step steady, GPU 100% busy: compute-bound, not data-bound, so caching
  DINOv2 features would save little.
- One epoch (every window start) = 7,742 steps at batch 256, about 2.5 h on one GPU.
  The paper's 100 epochs: about 10 days on one GPU, about 1.3 days on 8 if scaling holds.
- Scripts and logs: `~/hwm_runs/bench/`.

### Phase 1 launch (2026-12-05)

`scripts/train_level1.sh RUN_DIR NGPU EPOCHS` (ami_jepa `train.py`, `env=pusht_h5`, which is
the same file as `pusht_expert` under ami_jepa's new data layout `$DATASET_DIR/hjepa/pusht_noise_*.h5`;
bf16, global batch 256, L1 loss, DINO-WM learning rates, a checkpoint every epoch).
- This cluster: 1 L40S, 10 epochs, Slurm job 305014, run dir `~/hwm_runs/level1_1gpu`
  (`scripts/train_level1_1gpu.sbatch`), ami_jepa at a34c7507349.
- H200 cluster: 8 GPUs (torchrun, global batch still 256), toward the paper's 100 epochs.

### What the paper's appendix settles (read 2026-12-06)

- Budgets (Tables 9-10) are in level-1 steps: B = 10 / 20 / 25 for d = 25 / 50 / 75, i.e.
  50 / 100 / 125 env steps. 125 for d = 75 is confirmed.
- Flat CEM (Table 9): d=25: k 5, h 5, 300 samples, 30 elites, 30 iters, EMA 0;
  d=50: h 10, 1200 / 10 / 30, EMA 0.9; d=75: h 15, 1000 / 20 / 20, EMA 0. The flat horizon
  shrinks: h_t = min(h, B - t) (`level1.shrink_to_budget`, on in the flat configs).
- Hierarchical (Table 10): d=25: H 2, 900 / 10 / 20, EMA 0; low 300 / 10 / 30.
  d=50: H 4, 1500 / 10 / 40, EMA 0.9; low 900 / 10 / 20, EMA 0.8. d=75: as above.
  Upper horizon H_t = max(1, H - floor(t / h)): for d=75 exactly [5, 4, 3, 2, 1].
- Upper level (A.3, Table 7): DINO-WM's predictor scaled to 10 layers, width 768, MLP 3072,
  12 heads (~75M); context 5 waypoints; frozen DINOv2 shared; transformer action encoder
  (CLS -> MLP head); 5 waypoints from 25-70-step segments; teacher-forced L1; 500 epochs at
  batch 128; "all other hyperparameters follow DINO-WM". Low level: 100 epochs at batch 256.
  Queue: last 4096 macro actions produced in training. Macro size on Push-T not stated (4).
- The paper links code at github.com/kevinghst/HWM_PLDM (not read; may hold the Push-T gaps).

### Phase 1 progress (2026-12-06)

- Level 1 (1 L40S): val loss 0.236 (epoch 1) -> 0.213 (8) -> 0.2115 (9).
- d=25 tasks: `$DATASET_DIR/hjepa/tasks/pusht_goal_offset_25_val.pkl`, made with H-JEPA's own
  dump (`h_jepa/eval.py --config-name pusht_flat policy=random eval.goal_offset_steps=25
  eval.dataset_name=pusht_expert_val seed=42`) and ami_jepa's converter. The same command with
  offset 75 reproduces the existing d=75 file exactly. Success needs agent + block position
  within 20 (4-d norm) and angle within pi/9: no task starts solved; doing nothing scores 0%.
- Flat d=25 (Table 9 settings, budget 50) on the epoch-8 checkpoint: 8/10 on the first 10
  tasks (paper 84%). **50 tasks: 80%** (40 solved in the first call, none in the second;
  18 min on one L40S in bf16). Epoch 10: **82%** (38 in the first call, 3 more in the second).
  Flat d=75 at budget 125: pending.
- Planning cost: patch latents make CEM expensive (one fp32 call over 10 d=25 tasks: 13 min).
  `bf16: true` (rollouts under bf16 autocast) is 3.7x faster with the same plans and costs.
  `row_chunk: 500` fits an L40S. The planner now scores candidates chunk by chunk.
- ami_jepa at a34c7507349 renamed BaseHJEPA -> HJEPA and changed the MPC horizon interface;
  `ami_bridge.py` follows it (the sub-planner sets `decides_horizon`).

### Phase 2 code (2026-12-06)

- `level2_dataloader.py`: one random segment per episode per epoch (no episode dropped), span
  25-70 env steps (5-14 level-1 steps), interior waypoints distinct and uniform, chunks padded
  to 11 with a mask, level-1 action normalization. 0.03 s per batch of 128 with 24 workers.
- `hwm_level2.py`: the 72.3M upper level (input projection 394+10 -> 768, 10 blocks, 12 heads,
  MLP 3072, frame-causal, window 4), macro encoder (SequenceEncoder -> 4-d -> 10-d embed),
  4096 queue of every macro action produced in training, teacher-forced L1, rollout.
- `train_level2.py` (+ `scripts/train_level2.sh`, `scripts/train_level2_1gpu.sbatch`): frozen
  level 1 from an ami_jepa run, DDP, bf16, AdamW / Adam at 5e-4 (DINO-WM), global batch 128
  (micro-batch 64 on an L40S), validation L1 per gap vs copying the current latent.
  1.46 s/step on an L40S: 500 epochs (73k steps) about 30 h.
- `ami_bridge.py` loads it with `level2.checkpoint`. The upper level must be paired with the
  level-1 checkpoint it was trained on (level 1's proprio embedding is part of the latent).
- Run: `~/hwm_runs/level2_1gpu_l1e10` (Slurm 307708), on level-1 epoch 10 (val loss 0.2114),
  195 s per epoch (about 28 h for 500). Check passed at epoch 5: validation L1 0.322 vs 0.444
  for copying the current latent, and lower than copying at every gap (gap 1: 0.288 vs 0.346;
  gap 4: 0.366 vs 0.561; gap 8: 0.447 vs 0.695).

### Phase 3: first hierarchical results and diagnosis (2026-12-07)

Distance 75, budget 125, 50 tasks, level-1 epoch 10:

| planner | success |
|---|---|
| flat (Table 9), level-1 epoch 8 / 10 | 14% / 12% (paper 17%) |
| hierarchical (Table 10), level-2 epoch 25 | 16% (paper 61%) |

Per call, both levels reach low costs in the model (level 2 to the goal 0.44-0.49, level 1 to
its subgoal 0.22), but the real distance to the goal shrinks more slowly than with flat
planning (level 1's starting cost before the last call: 1.32 hierarchical vs 1.06 flat).

`diag_subgoals.py` (10 tasks, level-2 epoch 25, first call): waypoints are well paced on
average (nearest expert frame at env steps 22 / 26 / 45 / 56 / 74 for waypoints 1-5; ideal
15k), but individual plans jump around (task 0: 50, 65, 0, 5, 74), and every waypoint sits
about 0.62 from the nearest expert frame (frames 5 env steps apart are 0.77 apart): blurry or
off-path intermediate states. The 25-70 span read as env steps fits H = 5 at d = 75 (a macro
step averages ~15 env steps).

`diag_level2_rollout.py` (210 val segments, true macro actions, 4-step rollout from the first
waypoint; copying the start: 0.445 / 0.582 / 0.646 / 0.672):

| level-2 epoch | teacher-forced | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 25 | 0.301 | 0.306 | 0.372 | 0.404 | 0.430 |
| 50 | 0.304 | 0.308 | 0.365 | 0.398 | 0.429 |
| 100 | 0.314 | 0.317 | 0.385 | 0.419 | 0.447 |
| 200 | 0.320 | 0.322 | 0.393 | 0.428 | 0.458 |
| 300 | 0.322 | 0.326 | 0.395 | 0.428 | 0.456 |

Training error keeps falling (0.116 at epoch 379) while these rise slowly: mild overfitting;
epochs 25-50 predict best.

Runs submitted (all distance 75, budget 125, level-1 epoch 10, 50 tasks):
- oracle subgoals: level 1 aims at the expert frame 15 env steps further on per call
  (`oracle.trajs`, `oracle.stride=15`): separates subgoal following from subgoal quality
- level-2 epoch 50: as is; `level1.cost_last_n=1`; `level2.subgoal_index=2`
- level-2 epochs 100, 250, 500 as is (500 when training ends)

Results (2026-12-08):

| run | success |
|---|---|
| **oracle subgoals** (expert frame 15 env steps further on per call) | **84%** |
| level-2 epoch 25, as is | 16% |
| level-2 epoch 100, as is | 26% |
| level-2 epoch 50, `level1.cost_last_n=1` | 28% |
| level-2 epoch 50, `level2.subgoal_index=2` | 28% |
| level-2 epoch 50, as is | 20% |
| level-2 epoch 250, as is | 24% |
| level-2 epoch 500, as is | 26% |
| level-2 epoch 50, as is, planner seeds 42 / 43 / 44 | 20 / 24 / 26% (mean 23%) |
| level-2 epoch 50, `cost_last_n=1`, seeds 42 / 43 / 44 | 28 / 18 / 20% (mean 22%) |
| level-2 epoch 50, 40 upper-level CEM iterations | 20% |
| level-2 epoch 50, `level2.max_context=1` | 20% |

Everything lands at 16-28%; seed-to-seed spread alone is about +-4 points. Hierarchical
(~23%) beats flat (12-14%) by about 10 points, against the paper's 61 vs 17. Neither the
checkpoint, the lower-level cost window, a farther subgoal, a longer upper-level search nor
a shorter upper-level history closes the gap; with expert subgoals the same lower level
reaches 84%.

H-JEPA's lower-level action-matching cost (`level1.action_cost_weight: 0.2`, as in H-JEPA's
and ami_jepa's Push-T configs; not in the HWM paper): the upper level's action encoder turns
each lower plan (one 5-step chunk) into a macro action, scored by squared error against the
upper plan's first macro action. Level-2 epoch 50, seeds 42 / 43 / 44: 14 / 24 / 20%
(mean 19%; without it 23%). No gain.

With good subgoals the lower level solves 84% (paper's hierarchical: 61%): subgoal following
works, and the upper level's subgoals are the bottleneck. 50 tasks give a standard error of
about 6 points, so 16 / 26 / 28 may differ by noise alone. Level-2 training ended at epoch 500
(train 0.143, val 0.301).

## Gaps in the paper (Push-T)

The paper doesn't state:
- how start/goal pairs are drawn, the episode count, the success rule, or the seeds;
- which latent the cost compares (patches only, or patches plus proprio);
- the macro-action size on Push-T (4 is Franka's; we use 4);
- learning rates, and what an "epoch" means;
- whether the 25-70 span is in raw or lower-level steps;
- whether the upper level shares the frozen encoder (we assume it does).
