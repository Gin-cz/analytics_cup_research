# DefendFlow: Optimizing Defensive Runs through Generative Flow Matching

## Abstract

DefendFlow uses generative flow matching to simulate alternative attacks. It optimizes one defender’s run by minimizing **Team Gap**, a measure of the defensive tasks the team leaves uncovered.

## Introduction

**When should a defender leave the ball carrier to close down a potential receiver?** Moving early can deny the receiver space but open a route to goal. If a teammate already covers the receiver, a second defender may be more useful elsewhere.

Tracking data capture only the play that unfolded. We explore alternatives by varying the attack from the same starting positions, then changing one defender’s run while holding the attacking decision fixed.

## Method

### 1. A distribution path from carry to pass

Fix the tracking history $H$, ball carrier $a$ and potential receiver $r$. Let $P_\lambda$ be the distribution of joint player and ball trajectories $Y_\lambda = G_\theta(H,a,r,\lambda,Z)$ generated from noise $Z$. Varying the action condition $\lambda$ from 0 to 1 traces a path from a carry to a pass attempt.

$$
P_0 \longrightarrow P_\lambda \longrightarrow P_1
$$

We interpolate the action embeddings as $e_\lambda = (1-\lambda)e_0 + \lambda e_1$ and scale the receiver cues by $\lambda$. At each setting, the [flow matching model](src/generators/flow_matching.py) transforms the same noise draw into velocity corrections for a new joint forecast.

![Joint trajectories of players and the ball from carry to pass.](assets/trajectories.png)

**Figure 1.** As the attack shifts from a carry to a pass, the ball (black) moves towards the receiver and the defender (blue) changes course.

### 2. Team Gap

The [scorer](src/defense.py) estimates whether defenders can arrive in time to block the attacking route, mark the main threat, cover other passing options and protect space behind the back line.

$$
g_t = 100 \sum_{k=1}^{4} w_k (1-C_{k,t})
$$

Here $C_{k,t}$ measures how well the defence covers task $k$ at time $t$, from 0 to 1. The task weights $w_k$ sum to one. **Team Gap ranges from 0 to 100. Lower is better.**

### 3. Defensive run optimization

For a given pass attempt, the [planner](src/planner.py) compares feasible runs, including the original run. For each candidate $u$, the other players and the ball either follow their original trajectories ($F_u$) or respond to the proposed run ($R_u$).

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
