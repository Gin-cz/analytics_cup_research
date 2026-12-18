# Defending the next pass

**Should Brisbane’s #21 stay with #17 or close down #19?** At 68:20.7 in match 1925299, Perth’s #17 can carry or attempt a pass. We simulate both choices, then test how changing #21’s run affects the whole defence.

Moving towards #19 reduces the two-second mean **Team Gap from 59.94 to 53.98** in one simulation. The benefit depends on whether a teammate already covers #19. The figures illustrate two of 32 draws from the same history.

## Method

### 1. Attacking intervention from carry to pass

Given 108 tracking frames and detection flags $H$ ending at frame 44257, the [generator](src/generators/base.py) forecasts 64 frames of joint motion for 22 players and the ball at 10 Hz. Fix the carrier $a$ and intended receiver $r$. For each action setting $\lambda\in[0,1]$, $P_\lambda$ is the distribution of possible plays and $Y_\lambda(z)$ is one forecast with noise draw $z$.

```math
Y_\lambda(z)=G_\theta(H,a,r,\lambda,z), \qquad
P_\lambda=\operatorname{Law}\big(Y_\lambda(Z)\mid H,a,r\big).
```

```math
\underbrace{P_0}_{\text{carry}}\;\longrightarrow\; P_\lambda
\;\longrightarrow\;\underbrace{P_1}_{\text{pass attempt at }+1\text{ s}}.
```

At $\lambda=0$, #17 carries and the receiver input has no effect. At $\lambda=1$, #17 attempts a pass to #19. Only these endpoints have training labels. Intermediate settings probe sensitivity to the request. They do not estimate pass probability.

The default [flow matching model](src/generators/flow_matching.py) scales receiver cues by $\lambda$ and blends action embeddings as $e_\lambda=(1-\lambda)e_0+\lambda e_1$. For each setting, it generates a fresh Transformer forecast and refines joint motion over 12 flow steps. We reuse the same Gaussian draw $z$ across settings without interpolating endpoint trajectories.

![Nine simulated plays from carry to pass, with #21 in blue and the ball in black.](assets/trajectories.png)

**Figure 1 · Draw 25 at +2.1 s.** Follow the black ball from red #17 towards #19 as $\lambda$ increases in steps of 1/8. The carry and pass forecasts place blue #21 **1.43 m** apart.

### 2. Score defensive coverage with Team Gap

**Team Gap measures the share of defensive tasks left uncovered, from 0 to 100. Lower is better.** The [scorer](src/defense.py) considers all 22 players. At frame $t$, each task has coverage $C\in[0,1]$. Fully covered tasks contribute zero points.

```math
g_t=25(1-C_{\mathrm{route}})+30(1-C_{\mathrm{primary}})
+25(1-C_{\mathrm{other}})+20(1-C_{\mathrm{depth}}).
```

**Reach** compares estimated arrival time with the time available, accounting for momentum, a 0.2 s reaction delay, braking, acceleration and speed limits. Within 1 m, reach equals one.

- **Route · 25 points.** Take the highest reach across all defenders and 13 points along the carry path or passing lane. One timely block can close the route.
- **Primary marking · 30 points.** For #17 on a carry or #19 on a pass, combine reach at projected first control (55%) and a turn towards goal (45%).
- **Other options · 25 points.** Average coverage of the other outlets, weighting those near the ball and goal more heavily. Assign distinct defenders to all marking tasks jointly to maximise weighted coverage.
- **Depth · 20 points.** Separately assign four outfield defenders to four points along the projected back line and average their reach.

### 3. Defensive intervention on #21’s run

![Carry, pass forecast, pass response and weighted plan with Team Gap scores and #21’s proposed run in green.](assets/intervention.png)

**Figure 2 · Draw 6 at +1.5 s.** The top row pairs carry (23.65) with pass (59.32). Blue shows reach adjusted for opponents. The contour marks #21’s 0.5 reach level over 1.35 s. Warm areas show exposed space.

**Pass forecast.** In the upper right, the open passing lane and space around #19 dominate the gap.

```math
g_{15}=\underbrace{23.767}_{\text{route}}+\underbrace{22.227}_{\text{primary}}+\underbrace{11.416}_{\text{other}}+\underbrace{1.912}_{\text{depth}}\approx59.32.
```

**Pass response.** Follow #21’s green run in the lower left. At +1.2 s the scorer assigns #21 to mark #19 in place of #26. By +1.5 s, better marking accounts for **5.19 of the 6.23 points** gained, bringing the gap to **53.09**.

For the pass forecast $Y_1(z)$, the [planner](src/planner.py) varies #21’s start time, heading, speed and effort. It imposes the same run $u$ in two scenarios, preserving motion through its onset. Other trajectories stay fixed in $F_u$. In $R_u$, the generator recomputes how the other players and ball respond.

With the pass condition fixed at $\lambda=1$, we weight the response by $p\in[0,1]$. Let $\bar g$ average the pass gap over 21 samples spanning two seconds, with half weight at each endpoint.

```math
J_p(u)=(1-p)\bar g(F_u)+p\,\bar g(R_u),\qquad
u_p^*=\arg\min_{u\in\mathcal U}J_p(u).
```

Of 3,120 runs, 2,996 stay in bounds, maintain at least 0.45 m clearance for #21 and avoid a change of control in both scenarios. The feasible set $\mathcal U$ also includes the unchanged pass.

**Weighted plan.** The lower right gives both scenarios equal weight ($p=0.5$). It averages scores and heat fields, keeping the original surroundings visible. The instantaneous gap is $(50.6187+53.0908)/2\approx 51.85$. The two-second means of 52.99 (fixed) and 54.97 (response) give **53.98**.

All 11 tested weights select the same 6.10 m run starting at +0.2 s. This assumes advance knowledge of the pass. The gap measures simulated coverage. It gives no estimate of interception probability.

## Reproduce the examples

Place the 20 [SkillCorner A-League matches](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches) from the PySport Analytics Cup under `data/matches/<id>/`. The [split](src/data.py) uses 16 matches for training, three for validation and one for evaluation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py run --device cuda --draw 25
python main.py analyze --device cuda --draw 6
```

`run` trains both stages and evaluates 548 held-out windows. `analyze` reuses the checkpoint. On Slurm, submit both commands via `sbatch` and launch each with `srun`. The reference used PyTorch 2.4.1 on an RTX 3090. Draws may differ across devices.

Open `trajectories.html` and `intervention.html` under `outputs/flow_matching/draw-*-paired/`. The PNGs use a wider crop. Switch `--generator` to `gvrnn`, `bridge` or `transformer` to reuse the scorer. The deterministic Transformer supports fixed surroundings only.
