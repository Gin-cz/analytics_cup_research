# Event interventions in DefendFlow

Start with the same 10.8 seconds of history in match 1925299. Shirt 17 has the ball. How does the defence change if he shoots, switches to a different teammate or waits another second?

| `--intervention` | First condition | Final condition |
| --- | --- | --- |
| `carry-pass` | Keep possession | Pass to 19 at +1.0 s |
| `carry-shot` | Keep possession | Shoot at +1.0 s |
| `pass-shot` | Pass to 19 at +1.0 s | Shoot at +1.0 s |
| `switch-receiver` | Pass to 19 at +1.0 s | Pass to 14 at +1.0 s |
| `pass-timing` | Pass to 19 at +0.5 s | Pass to 19 at +1.5 s |
| `shot-timing` | Shoot at +0.5 s | Shoot at +1.5 s |

The reference is frame 44257. The observed play is a pass request to 19 in the training label convention. Shirt 14 is an alternative teammate visible at that frame. Only the first 108 tracking samples, detection masks and the requested action enter the generator. No outcome is forced.

## Run the comparisons

Install `requirements.txt` and place the 20 [SkillCorner matches](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches) under `data/matches/<match_id>/`. On Slurm submit training, preprocessing and GPU analysis with `sbatch` and run the commands inside the allocation with `srun`. The following lines are the commands inside such jobs. Preparation only needs CPUs.

```bash
srun python main.py prepare --intervention all --workers 4
srun python main.py train --intervention all --device cuda
srun python main.py evaluate --intervention all --device cuda
srun python main.py analyze --intervention all --device cuda --workers 4
```

The `run` stage combines those steps and reuses existing files. The original command without intervention flags still defaults to the two-action `flow_matching` model. The new `event_flow` model uses its own cache at `data/events_v1/` and a separate `event_transformer` prior. The checkpoints live under `outputs/<generator>/checkpoint.pt`. Use the same `--cache` and `--output` paths throughout. For a new training run use a fresh output directory to avoid reusing a prior.

Open `outputs/event_flow/comparisons-19-14-auto-paired.html` in a current browser. The file contains all six comparisons and works offline. Select **Trajectories** for the nine conditions or **Intervention** to inspect the defence against the final condition. Click a pitch to play, use the arrows to step and switch to the full 6.4 s forecast to see later movement. Individual HTML files work without browser gzip support.

To change the passing options, supply attacking shirt numbers. The carrier and goalkeeper are excluded. For example, compare 19 with 7 using the fifth draw.

```bash
srun python main.py analyze --intervention switch-receiver --receiver 19 --alternative 7 --draw 5 --device cuda
```

Use `--fixed-only` to move 21 without recomputing the other trajectories. The deterministic `--generator event_transformer` supports this setting only. The original Transformer, GVRNN, bridge and binary flow checkpoints retain their original interface.

## What changes at each level

The model receives three action weights, a vector of pass mass by player and the requested kick delay. Only a pass supplies a teammate target. A shot uses the centre of the goal as a directional cue. The model learns the residual motion of the ball and all 22 players. Both learned stages give a shot window four times the loss weight of a pass or carry window to account for sparse shots.

For each of 32 noise draws, the generator runs at nine settings from 0 to 1 with the same noise. At each setting the Transformer produces a new proposal and the conditional flow integrates 12 steps. The slider changes the input condition. Each generated joint trajectory spans 64 future steps at 10 Hz. Intermediate receiver cues may point between teammates. The scores at these levels weight the two actual marking assignments on the same generated scene. Intermediate settings have no observed counterfactual labels.

With `all`, automatic selection uses the first common draw that supports the two-second comparisons, preferring valid initial scenarios. If necessary it maximizes the number of feasible plans and reports unsupported cases. Selection ignores improvements and observed future errors. Specify the same `--draw` when replaying a single path. The same final shot with the same history and noise gives the same forecast and plan in both carry-to-shot and pass-to-shot.

## Reading the scores

The planner ranks 3,120 runs for 21 alongside his forecast run. The weighted plan uses equal weights for fixed surroundings and the simulated joint response. The weights represent a sensitivity assumption. Compare the final forecast and plan for the same attack. These scores do not estimate scoring or interception probabilities.

The pass score keeps the existing marking and route rules. Changing the pass time affects the generated scene. Shot coverage uses seven rays across the goal mouth and 13 samples per ray. Each ray counts its best timely block, including the goalkeeper. Before release the flight estimate uses 22 m/s. After release it uses the latest ball speed clipped to 12–35 m/s. Pressure on the shooter is frozen at the kick. This exploratory score uses the same 25/30/25/20 weights and has no ball height model.

Scoring stops on a pitch exit or inferred control by another player. A blank mean indicates insufficient support for a full two seconds. A new control can be a successful reception. The nine trajectories continue playing. A plan also requires 0.45 m clearance for 21 throughout both simulated responses.

## Validation and outputs

The split uses 16 training matches, three validation matches and one held-out match. Each eligible pass or shot can supply windows at three delays. Counts of independent possessions are smaller than window counts. The training data include 165 distinct shot possessions. The 1,285 held-out windows include 211 carries, 1,052 passes and 22 shot windows from only 10 distinct shots. Treat shot results as exploratory.

- `evaluation.csv` reports factual displacement errors on directly detected positions, grouped by action and delay. The eight-sample mean is a point estimate.
- `forecasts.npz` stores the shared noise, player IDs, nine levels and all generated paths including the origin.
- `levels.csv` records the unedited gap at each valid frame and level for the displayed draw.
- `summary.json`, `plans.npz`, `trials.csv` and `weights.csv` describe the decision, simulated response and sensitivity to the response weight. Unsupported draws have no plan.

Run the CPU regression tests with `python -m unittest discover -s tests -v`.
