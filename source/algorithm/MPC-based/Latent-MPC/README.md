# Latent-space MPC

A model-based agent for single-agent `highway-v0`. It learns a world model from the
occupancy grid and, at every step, searches for the best action sequence **inside the
model's latent space** (in the style of TD-MPC2). The environment and reward are imported
from `PPO-traditional`, so results are directly comparable.

## How it works

1. **Encode**: the last two grids become a small map: 25 x 12 cells of 4 x 2 m, 16 numbers
   each. A moving car is then a local shift, which convolutions predict well.
2. **Imagine**: given an action, predict the next map, then judge the reward and the chance
   the episode ends (crash or off-road) from the maps before and after.
3. **Plan**: every action sequence up to the horizon is scored (5^2 = 25 when driving):
   discounted reward x survival probability, plus a learned value for what comes after.
   Survival uses the most pessimistic of five crash predictors.
4. **Act**: only the first action is executed, then the agent plans again.

Training runs while the simulator does: gradient steps fill the time the env workers need.

The **decoder** turns latents back into grids so you can see what the model imagines. The
planner never calls it, but its loss also shapes the latent, because without that the latent
mostly ignored other cars. It never learns from imagined latents, so it cannot hide the
model's mistakes.

## Usage

From the repository root (`R=source/algorithm/MPC-based/Latent-MPC/LatentMPC/scripts`):

```bash
uv run python $R/train.py --env-steps 100000
uv run python $R/evaluate.py --episodes 50              # add --horizon 1..5 to compare
uv run python $R/evaluate.py --second-checkpoint models/latent_mpc_highway_seed777.pt
uv run python $R/visualize.py --seed 10000 --step 10    # real vs imagined grids
```

### See it in a browser

```bash
uv run python $R/gui.py        # then open http://localhost:4000
```

- **Play**, step or drag the slider through an episode, or drive with the arrow keys.
  Driving from an earlier step replaces what came after it.
- Below, the real and the imagined future sit side by side. White outlines on the imagined
  road show where the cars really were.
- Change any future action to ask "what if": the simulator and the model both run it.
- "Why this action" lists the agent's score and predicted crash risk for each action.

The server only listens on this machine. Use `--port` if 4000 is taken.
`--second-checkpoint` works here too.

Relative paths (`models/`, `outputs/`) are inside this package. Settings are in
`configs/highway_latent_mpc.yaml`.

## Results

Greedy policy, full 40 s episodes. "v1" is the first version (flat latent, 50k env steps);
"v2" is the map latent (100k env steps), here
still without the heading layers that are now on by default (see below). Seeds 40000-40299 were not used for
any design choice.

| 300 unseen traffic seeds | Return | Crashes | Success |
|---|---|---|---|
| v2, 2-step planning | 132.2 | 14.7% | 85% |
| v2, 3-step planning | 132.2 | 14.3% | 85% |
| v1, 1-step planning | 123.1 | 21.0% | 76% |

Paired difference v2 - v1 (95% interval): return +9.1 +- 5.5, crashes -6.3 +- 5.8 points.

A second v2 run (training seed 777, 45k steps, fewer than v1) confirms that the design is what
helps: return 133.6, crashes 9.7%, success 87%; against v1 +10.5 +- 5.4 and -11.3 +- 5.3
points. The two v2 runs differ by 5 points in crashes, so expect that much luck per run.
v1 itself is a single run.

Prediction on held-out driving (F1 of the cells covered by other cars):

| Seconds ahead | now | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| v2 | 0.98 | 0.84 | 0.72 | 0.59 | 0.45 | 0.32 |
| v1 | 0.81 | 0.20 | 0.19 | 0.14 | 0.10 | 0.09 |

### What mattered

- **The model was the bottleneck, not the planner.** With the real simulator as the model and
  v1's value function, there were 0 crashes in 20 episodes (return 139 at depth 1, 142 at 2).
- **No residual in log space.** v1 predicted a change to log-probabilities, so moving a
  confident "car here" needed a huge output. Predicting the next map directly fixed this.
- **KL instead of squared error** for the imagined latent, summed over the map.
- **Reconstruction weight 300 instead of 10**: the loss averages over mostly empty cells.
- **Reward and crash heads see the imagined next map.** Offline this changed prediction
  scores little, but driving went from 109 to 130 return (60 seeds, one run each).

Tried and not used: decoding imagined latents as an extra loss (`imagined_grid_coef`) was
unstable or slower than KL. `td_lambda` is implemented but untested.

### Heading layers: no measurable benefit

`model.observe_heading` adds two grid layers that show which way each car is turned. It is on
by default; PPO's grid is unchanged. Same 300 traffic seeds, 2-step planning, matched runs:

| Training run | Crashes with heading | without | Return with | without |
|---|---|---|---|---|
| seed 21, 100k steps | 9.7% | 14.7% | 136.0 | 132.2 |
| seed 21, 50k steps | 18.3% | 15.7% | 126.5 | 129.9 |
| seed 777, 45k steps | 21.0% | 9.7% | 124.8 | 133.6 |

The runs disagree, so the differences look like training luck. Telling a small effect apart
would take several runs per setting.

### Second opinions while planning: a clear gain, no training

The crash predictor is well calibrated: over 1,020 action outcomes simulated with a car less
than 20 m ahead, it predicted 38% crashes and 37% happened. But the planner looks for the
best-scoring action, so it finds the rare cases where the model is wrongly confident. Of 7
crashes caused by the chosen action, 4 had a predicted risk below 10%.

So the planner now also imagines the mirrored road (`planner.eval_mirror_check`) and believes
the higher crash risk; rewards and values are averaged. `--second-checkpoint` adds another
trained model in the same way. 150 new traffic seeds (60000-60149), 2-step planning:

| Views | Crashes, main model | Return | Crashes, seed 777 model | Return |
|---|---|---|---|---|
| normal only | 14.0% | 129.8 | 18.7% | 127.9 |
| + mirrored (default) | 8.0% | 136.6 | 10.7% | 133.5 |
| + mirrored + the other model | 3.3% | 140.5 | - | - |

Paired differences (95% intervals): mirrored, both models pooled, crashes -7.0 +- 4.1 points
and return +6.2 +- 4.0; all four views against one, crashes -10.7 +- 5.6 points and return
+10.7 +- 6.2. Planning time grows with the number of views. The two-model result comes from a
single pair of models. The tables above were measured without second opinions.

### What is left

In 44 crashes of the v2 run without heading or second opinions, the other car was visibly
turning in only 4. The usual pattern: our car closes in on a slower one 8-10 m ahead, changes
lane too late and clips it. Next to try: several dynamics networks inside one model, to get
the benefit of a second model without training and storing two.

## Files

- `network/world_model.py`: encoder, dynamics, reward, termination and Q heads
- `network/decoder.py`: decoder for looking inside the latent
- `planning/tree_planner.py`: exhaustive tree search
- `training/replay_buffer.py`: episode-safe sequence sampling, crash oversampling, mirroring
- `training/collector.py`, `training/trainer.py`: data collection and learning
- `gui/`: browser view; `session.py` keeps the simulator states, `server.py` serves them
- `evaluation.py`: policy evaluation and open-loop prediction accuracy
