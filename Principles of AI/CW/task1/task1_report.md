# Task 1: Evaluation of AI, Agent Technologies and Searching Algorithms

## Part A: History and Evolution of AI

### A.1 Evolution from GOFAI to LLM-Driven Agents
Artificial intelligence progressed through five stages (Russell & Norvig, 2020):
1. **Symbolic AI (GOFAI, 1950s to 1970s):** Beginning with Turing's test (Turing, 1950) and the 1956 Dartmouth workshop, systems such as Logic Theorist, SHRDLU, and STRIPS used hand-written logic and search trees over fixed toy worlds.
2. **Expert Systems (1980s):** Commercial rule engines (MYCIN, XCON) stored human expert advice as rigid `IF-THEN` rules.
3. **Neural Networks and Statistical ML (1980s to 2010s):** Backpropagation (Rumelhart, Hinton & Williams, 1986), Bayesian networks, and GPU deep learning (Krizhevsky, Sutskever & Hinton, 2012) allowed models to learn patterns from data instead of hand-coded rules.
4. **Rational Agents (1990s to Present):** Software was framed as an agent mapping percept histories to actions ($f: P^* \rightarrow A$) to maximize expected performance in uncertain worlds.
5. **LLM-Driven Agents:** Modern systems combine Transformers, RLHF alignment, and ReAct tool loops to reason and act autonomously.

### A.2 Two AI Winters: Causes and Resurgence
- **First AI Winter (1974 to 1980):** Caused by over-optimistic toy-world claims, search blowups as problems scaled, critical reports (ALPAC, 1966, Lighthill, 1973), and Minsky and Papert's (1969) XOR proof against single-layer perceptrons. Profitable Expert Systems revived funding.
- **Second AI Winter (1987 to 1993):** Triggered by the rule-maintenance bottleneck (thousands of brittle rules with no probability handling) and collapsing Lisp hardware. Statistical ML and rational agents restored lasting progress.

### A.3 GOFAI Planner vs. Modern Rescue Agent
In a collapsed multi-floor building, a **1970s to 1980s GOFAI planner** assumes an exact, unchanging floor map where every action succeeds as planned. Falling rubble, false warm spots, or blocked stairs break its rigid steps and stall search completely. A **modern autonomous agent** updates beliefs from noisy sensors, weighs rescue gains against battery limits, and shares maps with nearby partners, showing why modern agents perform far better in real disasters.

---

## Part B: Agent Design

### B.1 PEAS Specification (Single Drone)
- **Performance ($P$):** Victims found quickly, short rescue time, safe dock return ($B \ge 0$), leftover battery safety margin, hazard avoidance, and shared map completeness.
- **Environment ($E$):** Partly collapsed multi-floor building with uncertain victim odds ($p > 0$), corridors, stairs, unstable hazards, blocked paths, charging dock, and two partner drones.
- **Actuators ($A$):** Rotor motors, 3D flight thrusters, mesh radio sender, victim beacon, and dock latch.
- **Sensors ($S$):** Thermal camera, acoustic and vibration pickups, 3D LiDAR, IMU motion tracker, battery meter, and radio receiver.

### B.2 Task Environment Classification
Unlike a fully visible, single-agent textbook maze, this rescue building mixes six properties:
1. **Partially Observable:** Walls, smoke, and debris hide far rooms, requiring internal memory.
2. **Stochastic:** Weak floors may cave in unexpectedly and sensors produce noisy signals.
3. **Sequential:** Each move uses battery and limits remaining rooms and safe return routes.
4. **Dynamic:** Hazards worsen over time and trapped victims lose survival chances if delayed.
5. **Continuous (Discretized):** 3D position, battery charge, and heat vary smoothly but are modelled as discrete grid steps in Part C.
6. **Multi-Agent:** Three helper drones swap map updates in radio range, needing coordination.

### B.3 Agent Architectures and Why Goal-Based Is Insufficient
A **simple reflex agent** reacts only to its latest sensor reading, looping endlessly in hallways without memory. A **model-based reflex agent** tracks visited cells ($P^*$) to avoid loops, yet cannot look ahead to guarantee a battery-safe return. A **goal-based agent** searches routes to visit rooms and dock, but treats goals as plain yes/no targets. Therefore, a **purely goal-based agent is insufficient**: when battery runs low, it cannot balance a safe long detour against a risky shortcut, or decide whether skipping an unlikely room saves people elsewhere. A **utility-based agent** ($E[U] = w_1\cdot\text{Victims} - w_2\cdot\text{HazardRisk} - w_3\cdot\text{BatteryUsed}$) handles these trade-offs numerically and leads naturally to Task 5's uncertainty checks.

---

## Part C: Implementation of Resource-Constrained Search

### C.1 Formal Augmented State-Space Definition
To enforce battery feasibility and visited tracking without discarding valid paths, each **state** is a fixed 4-part tuple (distinct from a search *node*, which also stores parent pointer, action, depth, and cumulative cost $g(n)$):

$$s = (\text{pos},\ b,\ E_{\text{rooms}},\ V_{\text{found}})$$

Here $\text{pos} = (f, r, c)$ is 3D grid location, $b \in \{0,\dots,B\}$ is remaining battery, $E_{\text{rooms}} \subseteq R$ (`frozenset`) marks explored priority rooms, and $V_{\text{found}} \subseteq K$ marks found victims. Leaving $b$ or visited sets out of `s` would let graph duplicate-checking block lower-cost return paths. From $s_0 = (\text{dock}, B, \emptyset, \emptyset)$, the goal check requires $\text{pos} = \text{dock}$, $R \subseteq E_{\text{rooms}}$, $K \subseteq V_{\text{found}}$, and $b \ge 0$. Move costs are `1` battery on flat tiles, `2` on stairs, and `2` battery plus `5` risk (`7` total) on hazard `H` cells, dropping moves with $b < 0$.

### C.2 BFS vs. UCS Results Across 3 Layouts and Sub-Optimality Proof
Breadth-First Search (`BFS`, queue) minimizes step count, while Uniform Cost Search (`UCS`, min-heap on $g(n)$) minimizes total battery plus hazard cost (`task1/task1_search.ipynb`):

| Layout | Size and Hazards | Start $B$ | BFS Cost (Steps, Expanded) | UCS Cost (Steps, Expanded) | BFS Excess Cost |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1: Small Wing | 2 floors, 4x5, 2 `H` | 36 | 40 (20 steps, 140 exp) | **38** (24 steps, 2,620 exp) | **+2** (+1 hazard) |
| 2: Medium Office | 2 floors, 5x6, 6 `H` | 38 | 32 (24 steps, 450 exp) | **30** (28 steps, 4,400 exp) | **+2** (+1 hazard) |
| 3: Collapsed Block | 3 floors, 6x6, 11 `H` | 58 | 58 (42 steps, 2,233 exp) | **50** (46 steps, 30,525 exp) | **+8** (+2 hazards) |

In all three buildings, BFS finishes in slightly fewer steps (`20` vs `24`, `24` vs `28`, `42` vs `46`) only because it cuts straight across dangerous `H` hazard cells (`+2`, `+2`, `+8` extra risk penalty), giving clear proof that BFS stops finding optimal paths whenever move costs differ across terrain.

### C.3 Formal Time and Space Complexity
Total reachable states satisfy $|S| \le |V|(B+1)2^{R+K}$, where tracking every subset of checked rooms and rescued victims adds an exponential $2^{R+K}$ factor. With up to $b_{\text{branch}} \le 6$ allowed moves, BFS uses $O(\text{min}(b_{\text{branch}}^{d+1}, |S|))$ time and memory. UCS uses $O(b_{\text{branch}}^{1 + \lfloor C^*/\epsilon \rfloor})$ ($\epsilon = 1$, $O(|S|\log|S|)$ with priority heap updates), explaining why UCS examines `30,525` states vs `2,233` in Layout 3 to confirm the lowest-cost safe path.

---

## Part D: Critical Reflection

### D.1 Search Breakdown and Future Module Extensions
1. **Uncertain Victim Odds -> Reasoning Under Uncertainty:** When rooms carry rough probability estimates $p \in (0, 1)$ rather than known victim locations $K$, static binary goal checks break down. World states must turn into *belief states* updated step by step using Bayes' rule, POMDP planning, or confidence-aware neural perception models (Task 5).
2. **Team Map Sharing -> Multi-Agent Systems:** Planning jointly for three drones blows up the combined search space ($O(|S|^3)$), requiring distributed task bidding, delayed radio map merging, and collision-free path deconfliction across changing communication links.
3. **Sudden Floor Collapses -> Reinforcement Learning:** Secondary structural collapses frequently block pre-planned corridors mid-flight without warning. Online learning methods such as tabular Q-learning or safety-constrained actor-critic policies let the drone adapt routes locally from delayed environmental rewards without restarting an expensive full-building search.

### D.2 Bias and Fairness Risk, Technical Mitigation and Evaluation
Chasing low movement cost alone creates **Goodhart's Law bias** (Goodhart, 1975): because upper stairs (`2` cost) and damaged corridors (`7` total cost) carry steep penalties compared to ground rooms, an unconstrained cost-minimizer repeatedly skips or delays top floors and heavily damaged wings where elderly, injured, or mobility-impaired people are least able to escape by themselves.

To prevent unfair abandonment without writing rigid manual rules, **in-flight constrained utility optimization** maximizes expected rescues ($\Sigma\,\text{ExpectedVictims}(z) - \lambda\,\text{Cost}(z)$) inside explicit fairness constraints $C$: first, an **inverse-accessibility stratum weight** lifts priority slightly for hard-to-reach upper floors and wrecked zones, and second, a **minimum zone coverage quota** ensures every building tier receives inspection whenever remaining battery stays safely above the dock-return threshold. Fairness is tested across randomized Monte Carlo simulated rescue layouts using **Subgroup Equal Opportunity (Recall Parity)** and **Max-Min Zone Coverage Disparity**, verifying under `5%` missed-victim performance gap across building strata without increasing battery depletion failures.
