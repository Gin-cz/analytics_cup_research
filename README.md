# DefendFlow: Optimizing Defensive Runs through Generative Flow Matching

## Abstract

DefendFlow examines the value of a defensive run in the observed play and under counterfactual interventions. We use generative flow matching to simulate alternatives, such as replacing a carry with a pass. We then compare runs to see how a defender could pressure the receiver while minimizing **Team Gap**, a score that quantifies gaps in team coverage.

## Introduction

Much of defensive analysis starts with the actions and positions recorded in a match. [VAEP](https://arxiv.org/abs/1802.07127) values the defensive contribution of an action by how much it reduces the estimated risk of conceding. Using tracking data, [Forcher et al.](https://doi.org/10.1080/24733938.2022.2158213) measure the pressure defenders put on the ball carrier and nearby attackers.

Good defending can also prevent a threat from developing. A full-back who tracks a winger may discourage a pass, leaving the ball carrier to dribble on. [DEFCON](https://arxiv.org/abs/2512.10355) gives defenders credit for deterring dangerous options.

**What if the ball carrier had played that pass anyway?** DefendFlow simulates the pass from the same starting positions. We can then test whether the full-back could pressure the winger at the first touch and what an earlier run would leave open through the middle.

## Method

### 1. Distribution paths for interventions

An intervention changes an attacking decision while keeping the observed history $H$ fixed. At each condition $c_\lambda$, the generator uses noise $Z$ to produce joint player and ball trajectories $Y_\lambda = G_\theta(H,c_\lambda,Z)$. As $\lambda$ varies from 0 to 1, their distribution $P_\lambda$ traces a path between two attacking alternatives.

$$
P_0 \longrightarrow P_\lambda \longrightarrow P_1
$$

In a **carry-to-pass intervention**, $P_0$ describes plays in which the carrier keeps the ball and $P_1$ describes attempts to pass to a chosen teammate. Our [flow matching model](src/generators/flow_matching.py) interpolates the action embeddings as $e_\lambda = (1-\lambda)e_0 + \lambda e_1$ and scales the receiver cues by $\lambda$.

**What does $P_{0.5}$ mean?** There is no “half-pass” in football. At $\lambda=0.5$, the model gives the carry and pass embeddings equal weight. Varying the noise at this setting samples complete plays from $P_{0.5}$. Equal weights do not imply a 50% chance of passing.

![Joint trajectories of players and the ball from carry to pass.](assets/trajectories.png)

**Figure 1.** The centre panel shows one sample from $P_{0.5}$. All nine panels share the same noise draw. Follow the ball (black) and the defender (blue) as the attacking condition changes.

We also tested five other interventions by replacing a carry or a pass with a shot, switching the intended receiver, and varying the timing of a pass or a shot.

### 2. Team Gap

The [scorer](src/defense.py) estimates whether defenders can arrive in time to block the attacking route, mark the main threat, cover other passing options and protect space behind the back line.

$$
g_t = 100 \sum_{k=1}^{4} w_k (1-C_{k,t})
$$

Here $C_{k,t}$ measures how well the defence covers task $k$ at time $t$, from 0 to 1. The task weights $w_k$ sum to one. **Team Gap ranges from 0 to 100. Lower is better.**

### 3. Defensive run optimization

For a given attack, the [planner](src/planner.py) compares feasible runs, including the original run. For each candidate $u$, the other players and the ball either follow their original trajectories ($F_u$) or respond to the proposed run ($R_u$).

$$
J_p(u) = (1-p)\bar{g}(F_u) + p\bar{g}(R_u)
$$

We select the run that minimizes $J_p$. The score combines the time-averaged Team Gap $\bar{g}$ in each scenario, with response weight $p \in [0,1]$.

## Illustrative result

![Carry and pass forecasts above the simulated response and the weighted plan.](assets/intervention.png)

**Figure 2.** The top row compares a carry and a pass. Warm areas show exposed space and blue shows defensive reach. In the pass forecast, #19 has room to receive. The green run brings #21 closer to #19. The lower panels show the simulated response and the weighted plan.

With equal weight on both scenarios, the two-second mean Team Gap falls from **59.94 to 53.98** in this example. The figure shows instantaneous scores.

## Conclusion and limitations

**DefendFlow is generator-agnostic.** The scorer and planner work with any [generator](src/generators/base.py) that predicts joint player and ball trajectories for a specified attack. Our [implementations](src/generators/) include flow matching, a Transformer, a GVRNN and a Gaussian bridge. To simulate reactions, the generator must also accept a proposed defensive run.

**The distribution path has no ground truth between its endpoints.** Match data provide examples of carries and passes, but many paths can fit both endpoints equally well while predicting different movements in between. We can rank defensive runs within a simulation, but endpoint accuracy alone cannot tell us which distribution path is optimal. How to compare and validate these paths remains an open question.
