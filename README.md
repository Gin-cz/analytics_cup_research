# DefendFlow: Optimizing Defensive Runs through Generative Flow Matching

## Abstract

**How valuable is a defensive run against an attack that never happened?** DefendFlow evaluates defensive positioning under alternative attacking decisions. Using generative flow matching, we simulate counterfactual interventions, such as replacing a carry with a pass, and identify feasible defensive runs that minimize **Team Gap**, a measure of collective defensive exposure.

## Introduction

Much of defensive analysis starts with what happened on the pitch. [VAEP](https://arxiv.org/abs/1802.07127) credits actions that reduce the estimated risk of conceding. [Forcher et al.](https://doi.org/10.1080/24733938.2022.2158213) use tracking data to measure pressure on the ball carrier and nearby attackers.

A full-back tracking a winger may discourage a pass, leaving the ball carrier to dribble on. [DEFCON](https://arxiv.org/abs/2512.10355) credits defenders for deterring dangerous options.

If the pass came anyway, could the full-back pressure the winger at first touch without leaving the middle open?

## Method

DefendFlow separates two interventions. We change the **attacking decision** to simulate alternative futures, then hold the attack fixed and optimize **one defender’s run** for team coverage.

### 1. Distribution paths for interventions

Fix the tracking history $H$. Given attack condition $c_\lambda$ and noise $Z$, the model generates joint trajectories $Y_\lambda = G_\theta(H,c_\lambda,Z)$ for 22 players and the ball. Their distribution $P_\lambda$ traces a path as $\lambda$ varies from 0 to 1.

$$
P_0 \longrightarrow P_\lambda \longrightarrow P_1
$$

For a carry ($P_0$) versus a pass attempt ($P_1$), we interpolate action embeddings as $e_\lambda = (1-\lambda)e_0 + \lambda e_1$ and scale receiver cues by $\lambda$.

**What does $P_{0.5}$ mean?** There is no “half-pass” in football. Each draw from $P_{0.5}$ is a complete play. Equal embedding weights do not imply a 50% chance of passing.

![Joint trajectories of players and the ball from carry to pass.](assets/trajectories.png)

**Figure 1.** All nine panels share noise draw 25. Follow the ball (black) and defender (blue) through the midpoint $P_{0.5}$.

The [other five interventions](EVENTS.md) change the receiver, replace carries or passes with shots, or vary pass or shot timing.

### 2. Conditional flow matching

A frozen Transformer proposes trajectories. Our [flow model](src/generators/flow_matching.py) learns joint velocity corrections. Let $D$ be the normalized, clipped difference between observed and proposed velocities over 0.4-second intervals. For each labelled attack $c$, we sample Gaussian noise $Z$ and uniform flow time $\tau \in [0,1]$.

$$
X_\tau=(1-\tau)Z+\tau D,\qquad \mathcal{L}=\mathbb{E}\big\|v_\theta(X_\tau,\tau,H,c)-(D-Z)\big\|_W^2
$$

The field predicts $D-Z$, weighted by detection, ball proximity and object type ($W$). The event model gives shots extra weight. At inference, $\lambda$ fixes the attack while 12 Euler steps in $\tau$ transform noise into velocity corrections.

### 3. Team Gap

The [scorer](src/defense.py) estimates whether defenders can arrive in time to block the attacking route (25%), mark the main threat (30%), cover other options (25%) and protect space behind the back line (20%).

$$
g_t = 100 \sum_{k=1}^{4} w_k (1-C_{k,t})
$$

Each task has weight $w_k$ and coverage $C_{k,t} \in [0,1]$. **Team Gap ranges from 0 to 100. Lower is better.**

### 4. Defensive run optimization

The [planner](src/planner.py) varies one defender’s start time, direction, speed and effort. For each run $u$, the other players and ball either follow their original trajectories ($F_u$) or respond to the run ($R_u$). We exclude runs that violate pitch boundaries, player clearance or possession constraints.

$$
J_p(u) = (1-p)\bar{g}(F_u) + p\bar{g}(R_u)
$$

We minimize $J_p$ over feasible runs, including the original run. Here $\bar{g}$ is the two-second mean Team Gap and $p \in [0,1]$ weights the simulated response.

## Results

Of 20 SkillCorner A-League matches, 16 were used for training, three for validation and one for testing. Across 548 test sequences with known actions, averaging eight forecasts gave two-second average displacement errors of **0.72 m for players and 1.73 m for the ball** versus 1.03 m and 3.24 m under constant velocity.

In the match, Perth’s #17 attempted a pass to #19. From one second before the pass, we simulated both that decision and a continued carry. We then tested whether Brisbane’s #21 could close down #19 without leaving a gap elsewhere.

![Carry and pass forecasts above the simulated response and the weighted plan.](assets/intervention.png)

**Figure 2.** At 1.5 s, #19 has space to receive the pass. Green marks #21’s run. Scores are instantaneous.

In draw 6, closing down #19 reduced two-second mean Team Gap from **59.94 to 53.98** at $p=0.5$. All 11 response weights favoured that run. In draw 25, teammate #26 was closer to #19. The same instruction **increased** the gap from **54.15 to 54.46**.

In all 32 paired draws, switching receivers (#19 to #14) shifted #21’s predicted position more than delaying the pass by one second. The event model’s median shifts at two seconds were **2.05 m and 0.63 m**, respectively. Only ten shots were held out, so shot results remain exploratory.

## Reproduce the results

Place the 20 [Cup matches](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches) under `data/matches/<id>/`. From the repository root on Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py run --device cuda --draw 25
python main.py analyze --device cuda --draw 6
python main.py run --device cuda --intervention all --draw 5
python -m src.report
```

`run` trains and evaluates each model. `analyze` reuses the checkpoint. Open the HTML replays under `outputs/flow_matching/draw-*-paired/`. The figures use wider crops. We used Python 3.8 and PyTorch 2.4.1. For CPU, omit `--device cuda`. Draws may vary across devices.

## Conclusion and limitations

**DefendFlow is generator-agnostic.** The scorer and planner work with any [generator](src/generators/base.py) that predicts joint player and ball trajectories for a specified attack. Our [implementations](src/generators/) include flow matching, a Transformer, a GVRNN and a Gaussian bridge. To simulate reactions, the generator must also accept a proposed defensive run.

**The distribution path has no ground truth between its endpoints.** Match data provide examples of carries and passes, but many paths can fit both endpoints equally well while predicting different movements in between. We can rank defensive runs within a simulation, but endpoint accuracy alone cannot tell us which distribution path is optimal. How to compare and validate these paths remains an open question.
