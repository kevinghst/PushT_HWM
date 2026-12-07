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

### Phase 1 on the H200 cluster (2026-12-05)

Slurm job 1324272, one 8-GPU H200 node, `scaling` partition, `critical` QOS
(`scripts/train_level1_8gpu.sbatch`, branch `hwm-pusht-repro-multi-gpu`), run dir
`~/hwm_runs/level1_8gpu`, started 18:17 UTC. Same run as the L40S one except 8 GPUs and 100
epochs: global batch 256 = 32 per rank (accelerate shards the loader: still 7,742 steps per
epoch), bf16, DINO-WM learning rates (constant, not scaled with GPU count), L1 loss, seed 0,
a numbered checkpoint every epoch (242 MB each).
- ami_jepa at 8ed9308240a (branch `preview_hjepa_readme`), not the L40S run's a34c7507349;
  the two differ only in docs, comments and planner configs, not in training code.
- Data: `~/datasets/hjepa/pusht_noise_{train,val}.h5` -> gaoyue's `lewm-pusht/pusht_expert_*`
  (18,685 / 21 episodes).
- 12 loader workers per rank (`NUM_WORKERS=96`); 128 CPUs.
- One H200 alone, batch 256: 1.82 steps/s (0.55 s/step), 2.1x the L40S.
- 8 H200s: 9.1-9.25 steps/s averaged over an epoch (0.108 s/step; 2,370 samples/s; 5x one
  H200, 10.7x the L40S): 14:00 per epoch of training, plus seconds of validation and
  checkpointing. The rate swings between 7 and 11 steps/s within an epoch, but per-second
  GPU utilization stays 84-96% (mean 92%), the whole H5 is in the page cache and a third of
  the CPUs are idle: not data-bound, so more loader workers would not help.
- 100 epochs: about 23.5 h. Epoch 2 ended 18:46 UTC; expected end about 2026-12-06 17:45 UTC.
- Losses (L1): epoch 1 train 0.3147 / val 0.2348; epoch 2 train 0.1946 / val 0.2273.
- Done 2026-12-06 15:15 UTC: 100 epochs in 20 h 58 min, no preemption or restart. All 100
  numbered checkpoints kept (23 GB). Train / val L1 at epoch 10: 0.1638 / 0.2113, 50: 0.1503 /
  0.2063, 100: 0.1478 / 0.2045; lowest val 0.2036 at epoch 77. Val (21 episodes) is flat
  within about 0.002 after epoch 40.

### Phase 1 check: flat planning with the 8-GPU level 1 (2026-12-06, epoch 100)

Paper Table 9 settings (`config_flat_paper_d{25,75}.yaml`; budget B = 10 / 25 level-1 steps,
horizon capped by the budget left, h_t = min(h, B - t), now `level1.cap_to_budget`), 50 tasks
each, `row_chunk=3000` (all rows at once runs out of memory on an H200). Tasks: the
existing d = 75 file, and d = 25 converted the same way (ami_jepa's
`scripts/hjepa/tasks/pusht.py`) from H-JEPA's `goal_offset_25_val.pt` (copy in
`~/stable-wm-lejepa/lejepa_code/assets/eval_trajs/pusht/`; same 21 val episodes) to
`$DATASET_DIR/hjepa/tasks/pusht_goal_offset_25_val.pkl`. Results in `~/hwm_runs/level1_8gpu/eval/`.

| distance | seed | success | paper (DINO-WM, flat) |
|---|---|---|---|
| 25 | 42, 43, 44 | 88%, 88%, 90% (mean 88.7%; 41 min each on one H200) | 84% |
| 75 | 42, 43, 44 | **deferred**: first try ran out of memory; the rerun (job 1328181) was cancelled 2026-12-06 before starting, to free the critical slot. Resubmit with `~/hwm_runs/level1_8gpu/eval/flat_d75.evals` (3 GPUs, ~9 h estimated) | 17% |

The five evals run as one 5-GPU job (`scripts/eval_pusht_pack.sbatch`; critical allows 2
running jobs per user). `ami_bridge.py` needed two fixes for ami_jepa at 8ed9308240a: `BaseHJEPA` became `HJEPA`
(bd7271a5283), and the MPC loop now asks a sub-planner that picks its own horizons to say so
(`decides_horizon`, `horizon_policy`).

The first d = 75 runs ran out of memory: `row_chunk` chunked the forward passes but
concatenated every full 16-step rollout (50 x 1000 rows, ~320 GB) before scoring. The bridge
now keeps only the context and the steps the cost reads (`keep_last`), expanding contexts
per chunk (costs match full rollouts to 1e-5), and d = 75 uses `row_chunk=1500`.

### Phase 2: upper-level model (2026-12-06)

`train_level2.py` / `level2_model.py` / `config_level2.yaml`, run dir `~/hwm_runs/level2_8gpu`,
Slurm job 1328105 (8 H200, scaling / critical). Over the frozen level 1 (epoch 100), sharing
its encoder: ami_jepa's ViTPredictor inside Linear in / out (10 layers, width 768, MLP 3072,
12 heads: 73.2M), window 4; macro actions from the masked `SequenceEncoder` (4-d), embedded
like level 1's actions; teacher-forced L1; AdamW 5e-4 constant; bf16; global batch 128.
Data: segments of 25-70 raw steps, 5 waypoints (first, last, 3 distinct uniform interior),
**one segment per episode per epoch** (17,372 episodes with >= 71 frames: 135 steps per
epoch; decided 2026-12-06 over one per window start, which would be ~8.2k steps per epoch
and ~2 weeks for 500 epochs); 500 epochs (paper). The 4096 macro-action queue is rebuilt at
every save from 1024 seeded training segments with dropout off. Checkpoints every 10 epochs
(`latest.pt`), numbered every 50.
- 0.15 s/step (~850 samples/s): ~20 s per epoch, 500 epochs in about 3 h.
- Phase-2 check (validation, 420 segments; first predicted waypoint from one real latent vs
  copying the current latent): passes at every gap from epoch 10. Epoch 20: L1 0.258 vs 0.330
  at gap 1, 0.317 vs 0.528 at gap 3, 0.405 vs 0.659 at gap 6.
- **Done**: 500 epochs (67,500 steps) in 3 h 05 m, finished 20:29 UTC. Final train L1 0.175,
  validation L1 (teacher-forced, all predictions) 0.270. Phase-2 check at epoch 500 passes at
  every gap: 0.224 vs 0.330 (gap 1), 0.295 vs 0.528 (gap 3), 0.434 vs 0.659 (gap 6).
  Checkpoints `epoch_{50..500}.pt`, queue (4096, 4).
- Hierarchical planning cost (job 1328194, d = 75, Table 10 settings, epoch-50 level 2, 10
  tasks on 1 H200, fp32): planning call 0 (level 2 at horizon 5 plus level 1) took 79 min. The
  job hit its 2 h limit during call 1. The other calls are cheaper (level-2 horizons 4, 3, 2,
  then none), so a full 5-call episode batch is roughly 4-6.5 h per 10 tasks.
- Same test with TF32 matmuls (`matmul_precision=high`, job 1329192): call 0 took 44.7 min
  (level 2: 2082 s, level 1: 599 s), 1.8x faster than fp32. CEM costs match fp32 closely
  (level 2 0.948 -> 0.363 vs 0.362; level 1 0.520 -> 0.170 vs 0.173). Estimated full episode:
  ~2.2-2.5 h per 10 tasks, ~11-12 h per seed of 50 tasks on one H200. The GPU sits at 100% /
  ~690 W; what TF32 doesn't speed up is likely fp32 attention and elementwise ops, which bf16
  autocast would.
  Measured over the run (2 h limit hit during call 4): calls 0-3 took 44.7 / 34.0 / 23.3 /
  16.1 min (level 2: 2082 / 1440 / 801 / 369 s; level 1: 599 s each). With call 4 (level 1
  only) about 10 min, a full episode is ~2.15 h per 10 tasks, ~10.7 h per seed of 50 tasks.

## Gaps in the paper (Push-T)

The paper doesn't state:
- how start/goal pairs are drawn, the episode count, the success rule, or the seeds;
- which latent the cost compares (patches only, or patches plus proprio);
- the macro-action size on Push-T (4 is Franka's; we use 4);
- learning rates, and what an "epoch" means;
- whether the 25-70 span is in raw or lower-level steps;
- whether the upper level shares the frozen encoder (we assume it does).
