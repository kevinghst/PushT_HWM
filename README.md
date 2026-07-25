# HWM on Push-T

A barebone, runnable illustration of the HWM hierarchical planner, plus the two
level-2 training components it depends on.

The model uses **DINO-WM** as the pretrained visual world model backbone rather
than training the encoder from scratch as in PLDM, and builds on top of the
DINO-WM repository. The first-level world model is essentially DINO-WM; the
second-level hierarchical predictor is the one described in the HWM paper.

Both levels share that single encoder — HWM has one latent space and two
predictors (short-horizon and long-horizon), not two encoders. This is what
keeps the planner simple: a level-2 subgoal is directly comparable to a level-1
rollout, so both levels use the same plain MSE cost.

| file | |
| --- | --- |
| `planner.py` | simplified HWM hierarchical planner |
| `cem.py` | CEM, shared by both levels |
| `hwm_model.py` | mock model standing in for the real checkpoint |
| `main.py` | runs the planner on a mock model, obs and goal |
| `level2_dataloader.py` | level-2 training data: random waypoint sampling |
| `level2_action_encoder.py` | transformer that pools primitive actions into a macro action |

```
python main.py config_hwm_paper.yaml
```

## Planning

One planning call, given the current observation and the goal image:

1. `z = encode(obs)`, `z_goal = encode(goal)`.
2. **Level 2** — CEM over `H2` macro latent actions with the high-level
   predictor, cost `||rollout_high(z, u)[-1] - z_goal||²`. The first predicted
   waypoint latent becomes the **subgoal**; the rest of the plan is discarded.
3. **Level 1** — CEM over `H1` primitive action chunks with the low-level
   predictor, cost `||rollout_low(z, a)[-1] - subgoal||²`.
4. Execute `receding_horizon * action_block` raw actions open-loop, then replan.

The level-2 horizon decays over the episode so the plan always ends at the
deadline. When it reaches 1, level 2 is skipped entirely and level 1 plans
straight to the true goal — a one-step level-2 plan can only add error to a
subgoal that already *is* the goal.

This version is stripped down to the algorithm: goal cost only, two levels,
one subgoal, stride 1, no history, no env plumbing.

## Level-2 training

The high-level world model is trained on **randomly sampled waypoints** rather
than fixed-stride ones (`level2_dataloader.py`): each sample is N waypoint
observations plus the zero-padded chunks of primitive actions between them. The
action encoder that pools each chunk into one macro latent action is a
transformer (`level2_action_encoder.py`).

Level-2 CEM searches over that *learned* macro action space, so it needs to know
where in the space to look. During training the model keeps a FIFO queue of the
last N macro latent actions produced by the action encoder
(`MockHWM._update_latent_action_queue`), saved as a persistent buffer so it
travels with the checkpoint. At planning time the queue gives the CEM
initialization mean and std, and the 2%/98% quantiles used to clip candidates
(`MockHWM.macro_action_prior`). `fill_action_queue` in `main.py` fakes the
training pass that fills it. Level 1 needs none of this — it searches over raw
env actions from a zero-mean unit-variance prior.

## Configs

`config_hwm_paper.yaml` holds the planning parameters from the HWM paper and is
probably the safer default. `config.yaml` is the version I use in my current
project and works well for LeWM. Worth trying both.
