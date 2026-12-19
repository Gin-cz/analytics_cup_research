# DefendFlow: Optimizing Defensive Runs through Generative Flow Matching

## Abstract

**How valuable is a defensive run against an attack that never happened?** DefendFlow evaluates defensive positioning under alternative attacking decisions. Using generative flow matching, we simulate counterfactual interventions, such as replacing a carry with a pass, and identify feasible defensive runs that minimize **Team Gap**, a measure of collective defensive exposure.

## Introduction

Much of defensive analysis starts with what happened on the pitch. [VAEP](https://arxiv.org/abs/1802.07127) credits actions that reduce the estimated risk of conceding. [Forcher et al.](https://doi.org/10.1080/24733938.2022.2158213) use tracking data to measure pressure on the ball carrier and nearby attackers.

A full-back tracking a winger may discourage a pass, leaving the ball carrier to dribble on. [DEFCON](https://arxiv.org/abs/2512.10355) credits defenders for deterring dangerous options.

If the pass came anyway, could the full-back pressure the winger at first touch without leaving the middle open?

## Method

We vary the **attack**, then optimize **one defender’s run**.

### 1. A distribution path from carry to pass

Each decision can unfold in many ways. From the same match history $H$, we model two **distributions of possible plays**. $P_0$ describes #17 carrying the ball and $P_1$ a pass attempt to #19.

$$
P_0\longrightarrow\cdots\longrightarrow P_{0.5}\longrightarrow\cdots\longrightarrow P_1
$$

**Vary $\lambda$ from 0 to 1** to trace a continuous path between them. The attack condition $c_\lambda$ blends carry and pass embeddings $e_\lambda=(1-\lambda)e_0+\lambda e_1$ and scales receiver cues by $\lambda$.

**Fix $\lambda$ and vary the noise $Z$** to sample complete plays $Y_\lambda=G_\theta(H,c_\lambda,Z)$ from $P_\lambda$. The centre panel shows one play from the intermediate distribution $P_{0.5}$.

![Nine joint forecasts from carry to pass.](assets/trajectories.png)

**Figure 1.** Follow the ball (black) and defender (blue) left to right, row by row. All panels share $Z$ (draw 25). At 2.1 seconds, the ball gets progressively closer to #19 while #21 stays near #17.

[Five other interventions](EVENTS.md) vary the receiver, action or timing.

### 2. Conditional flow matching

We generate many plays around one baseline forecast. A [Transformer](src/generators/transformer.py) predicts all 22 players and the ball given $H$ and $c_\lambda$. We freeze its weights and train the [flow](src/generators/flow_matching.py) to model joint velocity corrections.

**Training** uses labelled carries and passes ($\lambda\in\{0,1\}$), Gaussian noise $Z$ and uniform flow time $\tau\in[0,1]$. Let $D$ denote the normalized, clipped difference between observed and predicted velocities over 0.4-second intervals.

$$
X_\tau=(1-\tau)Z+\tau D,\qquad \mathcal{L}=\mathbb{E}\big\|v_\theta(X_\tau,\tau,H,c_\lambda)-(D-Z)\big\|_W^2
$$

$W$ reflects detection, ball proximity and object type, with extra shot weighting in the event model.

**Generation.** Holding $\lambda$ fixed, we advance $\tau$ from 0 to 1 in 12 Euler steps, turning noise into joint velocity corrections.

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

### Forecast accuracy

We split 20 SkillCorner A-League matches into training (16), validation (3) and test (1). Across 548 test sequences with known actions, averaging eight forecasts gave two-second average displacement errors of **0.72 m for players and 1.73 m for the ball**, versus 1.03 m and 3.24 m under constant velocity.

### Should Brisbane’s #21 close down #19?

Perth’s #17 attempted a pass to #19. Starting one second earlier, we simulated both the pass and a continued carry.

![Carry, pass, defensive response and weighted plan.](assets/intervention.png)

**Figure 2.** At 1.5 seconds, #19 has space to receive (top right). Green shows #21’s proposed run. Scores are instantaneous.

In this simulation (draw 6), closing down #19 reduced two-second mean Team Gap from **59.94 to 53.98** at $p=0.5$. All 11 tested response weights favoured this run.

### Receiver or timing?

In a separate [experiment](EVENTS.md), we replayed this situation with 32 different noise draws. Within each replay, the event model used the same $Z$ for four forecasts.

- **Receiver.** Pass at 1.0 s to #19 or another teammate, #14.
- **Timing.** Pass to #19 at 0.5 or 1.5 s.

Switching receivers shifted #21’s predicted position more than delaying the pass in all 32 replays. Median shifts at two seconds were **2.05 m** and **0.63 m**, respectively.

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

Shot results remain exploratory given only ten held-out shots.

**DefendFlow is generator-agnostic.** The scorer and planner work with any [generator](src/generators/base.py) that predicts joint player and ball trajectories for a specified attack. Our [implementations](src/generators/) include flow matching, a Transformer, a GVRNN and a Gaussian bridge. To simulate reactions, the generator must also accept a proposed defensive run.

**The distribution path has no ground truth between its endpoints.** Match data provide examples of carries and passes, but many paths can fit both endpoints equally well while predicting different movements in between. We can rank defensive runs within a simulation, but endpoint accuracy alone cannot tell us which distribution path is optimal. How to compare and validate these paths remains an open question.
