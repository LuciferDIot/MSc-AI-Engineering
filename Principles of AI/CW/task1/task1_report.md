# Task 1: Evaluation of AI, Agent Technologies and Searching Algorithms

## Part A: History and Evolution of AI

### A.1 Evolution from GOFAI to LLM-Driven Agents
Artificial intelligence evolved across five major paradigms (Russell & Norvig, 2020):
1. **Symbolic AI (GOFAI, 1950s to 1970s):** Originating with Turing's test (Turing, 1950) and the 1956 Dartmouth workshop, systems including Logic Theorist, SHRDLU, and STRIPS manipulated symbolic logic and search trees across structured toy worlds.
2. **Expert Systems (1980s):** Commercial rule engines (MYCIN, XCON) captured specialist diagnostic expertise as deterministic `IF-THEN` production rules.
3. **Connectionism and Statistical ML (1980s to 2010s):** Error backpropagation across neural connectionism (Rumelhart, Hinton & Williams, 1986), Bayesian graphical inference, and GPU deep learning (Krizhevsky, Sutskever & Hinton, 2012) enabled automated representation learning from data rather than static rule authoring.
4. **Rational Agents (1990s to Present):** Intelligence was unified around agents mapping percept sequences to actions ($f: P^* \rightarrow A$) to maximise expected performance under uncertainty.
5. **LLM-Driven Agents:** Modern systems integrate Transformers, RLHF alignment, and ReAct tool loops for autonomous planning.

### A.2 Two AI Winters: Causes and Resurgence
- **First AI Winter (1974 to 1980):** Triggered by overstated toy-world promises, exponential search scaling limits, critical reports from (ALPAC, 1966) and (Lighthill, 1973), and Minsky and Papert's (1969) XOR proof exposing single-layer perceptron limits. Profitable Expert Systems revived industrial funding.
- **Second AI Winter (1987 to 1993):** Driven by knowledge-maintenance bottlenecks across thousands of brittle deterministic rules without uncertainty handling and the collapse of dedicated Lisp hardware. Statistical ML and probabilistic rational agents restored durable progress.

### A.3 GOFAI Planner vs. Modern Rescue Agent
Inside a collapsed multi-storey building, a **1970s GOFAI planner** assumes an exact, static floor map where every operator succeeds deterministically. Secondary debris falls, false heat pockets, or blocked staircases break its rigid action sequence and stall planning completely. A **modern autonomous agent** integrates noisy sensors into continuously updated beliefs, weighs expected casualty rescues against remaining battery margin, and swaps partial maps across teammate drones, explaining its decisive superiority in real-world disaster response.

---

## Part B: Agent Design

### B.1 PEAS Specification (Single Drone)
- **Performance ($P$):** Victims located quickly, minimal search latency, safe return to dock ($B \ge 0$), leftover battery safety reserve, hazard avoidance, and shared map completeness.
- **Environment ($E$):** Partially collapsed multi-floor building containing uncertain victim odds ($p > 0$), corridors, staircases, structural hazards, blocked rubble routes, charging dock, and two teammate drones.
- **Actuators ($A$):** Rotor propulsion, 3D flight thrusters, mesh radio transmitter, victim locator beacon, and dock charging latch.
- **Sensors ($S$):** Thermal camera, acoustic and vibration pickups, 3D LiDAR scanner, IMU motion tracker, battery gauge, and mesh radio receiver.

### B.2 Task Environment Classification
Unlike simple textbook mazes, the disaster building combines six demanding environmental traits:
1. **Partially Observable:** Smoke, partition walls, and rubble conceal unvisited rooms, demanding internal state memory.
2. **Stochastic:** Weakened ceilings may shift unpredictably and onboard sensor readings carry measurement noise.
3. **Sequential:** Every flight transition drains battery capacity and alters feasible dock-return paths.
4. **Dynamic:** Structural hazards spread over time while injured victims lose survival probability during delays.
5. **Continuous (Discretized):** 3D coordinates, energy charge, and thermal fields vary continuously but are discretised into grid cells in Part C.
6. **Multi-Agent:** Three helper drones share map updates within radio range, requiring distributed coordination.

### B.3 Agent Architectures and Why Goal-Based Is Insufficient
A **simple reflex agent** reacts strictly to immediate sensor inputs and loops endlessly inside hallways without memory. A **model-based reflex agent** maintains an internal map ($P^*$) of explored coordinates yet cannot look ahead to confirm a safe return trip. A **goal-based agent** finds routes to visit targets and reach the dock, but treats competing outcomes as plain binary success criteria. Consequently, a **goal-based architecture alone is insufficient**: when battery runs tight, it cannot trade off a longer hazard-free detour against a risky shortcut or skip an unlikely corner to save trapped victims elsewhere. A **utility-based agent** ($E[U] = w_1\cdot\text{Victims} - w_2\cdot\text{HazardRisk} - w_3\cdot\text{BatteryUsed}$) quantifies these trade-offs directly and motivates Task 5's uncertainty gating.

---

## Part C: Implementation of Resource-Constrained Search

### C.1 Formal Augmented State-Space Definition
To enforce battery feasibility and mission progress without blocking valid return legs through corridors, each **state** is represented as a 4-tuple (distinct from a search *node*, which wraps state with parent pointer, operator, depth, and cumulative path cost $g(n)$):

$$s = (\text{pos},\ b,\ E_{\text{rooms}},\ V_{\text{found}})$$

Here $\text{pos} = (f, r, c)$ denotes the 3D coordinate `(floor, row, col)`, $b \in \{0,\dots,B\}$ tracks remaining battery budget, $E_{\text{rooms}} \subseteq R$ (`frozenset`) records visited priority rooms, and $V_{\text{found}} \subseteq K$ records located victims. Excluding $b$ or visited sets from state identity would allow standard graph duplicate pruning to discard lower-cost return routes. Starting from $s_0 = (\text{dock}, B, \emptyset, \emptyset)$, the goal check requires $\text{pos} = \text{dock}$, $R \subseteq E_{\text{rooms}}$, $K \subseteq V_{\text{found}}$, and $b \ge 0$. Transition penalties equal `1` battery on corridors, `2` on stairs, and `2` battery plus `5` hazard risk (`7` total) on `H` tiles, pruning transitions where $b < 0$.

### C.2 BFS vs. UCS Results Across 3 Layouts and Sub-Optimality Proof
Breadth-First Search (`BFS`, FIFO queue) minimises hop count, whereas Uniform-Cost Search (`UCS`, min-heap ordered by cumulative $g(n)$) minimises combined battery plus hazard cost (`task1/task1_search.ipynb`):

| Layout | Size and Hazards | Start $B$ | BFS Cost (Steps, Expanded) | UCS Cost (Steps, Expanded) | BFS Excess Cost |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1: Small Wing | 2 floors, 4x5, 2 `H` | 36 | 40 (20 steps, 140 exp) | **38** (24 steps, 2,620 exp) | **+2** (+1 hazard) |
| 2: Medium Office | 2 floors, 5x6, 6 `H` | 38 | 32 (24 steps, 450 exp) | **30** (28 steps, 4,400 exp) | **+2** (+1 hazard) |
| 3: Collapsed Block | 3 floors, 6x6, 11 `H` | 58 | 58 (42 steps, 2,233 exp) | **50** (46 steps, 30,525 exp) | **+8** (+2 hazards) |

Across all three buildings, BFS terminates in slightly fewer steps (`20` vs `24`, `24` vs `28`, `42` vs `46`) strictly because it cuts directly through dangerous `H` hazard cells (`+2`, `+2`, `+8` excess penalty), proving BFS loses optimality whenever step costs vary.

### C.3 Formal Time and Space Complexity
Total reachable states satisfy $|S| \le |V|(B+1)2^{|R|+|K|}$, where subset tracking adds an exponential $2^{|R|+|K|}$ factor over map vertices $|V|$ and charge states $B+1$. With branching factor $b_{\text{branch}} \le 6$, BFS requires $O(\text{min}(b_{\text{branch}}^{d+1}, |S|))$ time and memory. UCS scales as $O(b_{\text{branch}}^{1 + \lfloor C*/\varepsilon \rfloor})$ for minimum positive step cost $\varepsilon = 1$ ($O(|S|\log|S|)$ with heap updates), explaining why UCS examines `30,525` states vs `2,233` in Layout 3 to confirm the optimal low-risk route.

---

## Part D: Critical Reflection

### D.1 Search Breakdown and Future Module Extensions
1. **Uncertain Victim Odds -> Reasoning Under Uncertainty:** When rooms hold estimated presence likelihoods $p \in (0, 1)$ rather than known victim locations $K$, deterministic binary goal checks break down. State transitions must maintain *belief distributions* updated via Bayes' rule, POMDP policies, or uncertainty-calibrated neural classifiers (Task 5) that weigh inspection cost against expected victim gain.
2. **Team Map Sharing -> Multi-Agent Systems:** Planning jointly for three cooperative drones expands the joint state space exponentially ($O(|S|^3)$), requiring decentralised task bidding, delayed mesh map synchronisation, and corridor deconfliction across intermittent radio links.
3. **Sudden Floor Collapses -> Reinforcement Learning:** Secondary structural collapses frequently block planned corridors mid-flight without warning. Online reinforcement learning algorithms such as tabular Q-learning or safety-constrained actor-critic policies let the drone re-route dynamically from environmental feedback without restarting an expensive full-building search.

### D.2 Bias and Fairness Risk, Technical Mitigation and Evaluation
Minimising movement and hazard cost alone induces **Goodhart's Law bias** (Goodhart, 1975): because upper stairs (`2` cost) and unstable corridors (`7` total cost) look expensive compared to clean ground rooms, an unconstrained cost-minimiser systematically skips or delays upper storeys and heavily damaged sectors where trapped elderly, injured, or mobility-impaired casualties face the highest dependency on drone rescue.

To mitigate inequitable triage without rigid manual rules that distort survival priorities, **in-flight constrained utility optimisation** maximises total expected rescues ($\Sigma\,\text{ExpectedVictims}(z) - \lambda\,\text{Cost}(z)$) subject to explicit fairness bounds: first, an **inverse-accessibility stratum weight** raises inspection priority modestly for hard-to-reach upper levels and collapsed zones, and second, a **minimum zone coverage quota** guarantees baseline inspection across every structural tier whenever remaining battery safely covers return transit. Algorithmic fairness is evaluated across randomised Monte Carlo simulated disaster layouts using **Subgroup Equal Opportunity (Recall Parity)** and **Max-Min Zone Coverage Disparity**, verifying under `5%` missed-victim disparity across building tiers without increasing battery-depletion failures.
