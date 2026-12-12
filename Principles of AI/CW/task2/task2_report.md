# Task 2: Variable-Terrain Pathfinding and Adversarial Pruning

## Part A: Variable-Terrain Maze Search, Replanning and Statistical Testing

### A.1 Weighted 8x8 Graph and Algorithm Comparison
Each $8 \times 8$ maze (`task2/task2_search_and_games.ipynb`) has `6` walls (`#`), ~70% clear cells (`1`), and ~30% rough (`2`) or hazard (`3`) tiles costing $c(u, v) = \text{terrain}(v) \in \{1, 2, 3\}$. On Maze 1 (`seed=101`, `(6,5)` to `(1,0)`, cost `7`), all methods recover `[(6,5)->(5,4)->(4,3)->(3,2)->(2,1)->(1,0)]`: IDDFS visits `291` nodes (`291 min`), Best-First `6`, and A\* `8`.

### A.2 Chebyshev Admissibility Proof
Any 8-direction path from $n$ to goal $G$ needs at least $k \ge h_{\text{Chebyshev}}(n) = \max(|r_n - r_G|, |c_n - c_G|)$ steps. Because every move costs $c(u, v) \ge 1$, true remaining cost satisfies $h^*(n) \ge k \cdot 1 = h_{\text{Chebyshev}}(n)$ (consistent, $|h(u)-h(v)| \le 1 \le c(u,v)$). Chebyshev never overestimates, keeping A\* optimal unless costs drop below `1`.

### A.3 5-Maze Benchmark (`seeds 101 to 505`) and Paired t-Test
| Algorithm | Complete? | Optimal? | Complexity | Mean Time (min) | Time Var ($s^2$) | Mean Cost | Cost Var ($s^2$) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **IDDFS** (unit cost) | Yes | Hop-only | $O(b^d)$ | 274.80 | 5,414.70 | 8.00 | 1.00 |
| **Best-First** ($f=h$) | Yes (graph) | No | $O(b^m)$ | 6.80 | 0.70 | 8.40 | 0.80 |
| **A\*** ($f=g+h$) | Yes | **Yes** | $O(b^d)$ | 7.60 | 1.30 | **6.20** | 0.70 |

Paired $t$-test (A\* vs Best-First times) gives **$t = 2.1381, p = 0.0993$ ($\text{df}=4$)** (tied speed at $\alpha = 0.05$), while A\* lowers average cost by **26.2%** (`6.20` vs `8.40`).

### A.4 Dynamic Replanning at 40% Progress
Blocking a tile at `40%` progress shows local suffix replanning saves time over full restart (`166.0` vs `316.0` min IDDFS, `5.4` vs `7.4` Best-First, `5.8` vs `13.0` A\*). Only A\* remains cost-optimal (`+0` to `+2` cost, `13.4` total min vs IDDFS `440.8`).

---

## Part B: Adversarial Search and Alpha-Beta Pruning

### B.1 Zero-Sum Game Formulation
Evader (`MAX`) faces Pursuer (`MIN`) on Maze 1 (depth `4`) with `(evader_pos, pursuer_pos, turn)`, terminal values $\pm(1000-\text{depth})$, and $\text{Eval}(s) = -10\,d_{\text{BFS}}(\text{evader},\text{goal}) + 6\,d_{\text{BFS}}(\text{pursuer},\text{evader})$.

### B.2 Minimax vs. Alpha-Beta Node Savings and Move Ordering
| Configuration | Move | Val | Minimax Nodes | AB Unordered (Raw Saved / %) | AB Ordered (Raw Saved / %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1: Mid-Maze Chase** | `(5,5)` | `-44` | 2,692 | 1,029 (-1,663 / **61.8%**) | 250 (-2,442 / **90.7%**) |
| **2: Near-Goal Pursuit** | `(1,0)` | `999` | 1,663 | 642 (-1,021 / **61.4%**) | 54 (-1,609 / **96.8%**) |
| **3: Barrier Bottleneck** | `(5,1)` | `-34` | 987 | 440 (-547 / **55.4%**) | 183 (-804 / **81.5%**) |

Trying best moves first increases pruning from **55.4%-61.8%** to **81.5%-96.8%** by tightening $\alpha/\beta$ bounds early.

### B.3 Manual Labelled Alpha-Beta Trace ($\alpha \ge \beta$ Cutoff)
```text
Root MAX (5,4) [α=-∞, β=+∞]
 ├─ MIN (4,3) [α=-∞, β=+∞]: P->(4,3)=-998 (v=-998, β=-998), P->(3,4)=-24, P->(4,4)=-24 -> α=-998
 ├─ MIN (6,5) [α=-998, β=+∞]: P->(4,4)=-38 (β=-38), P->(4,3)=-38, P->(3,4)=-32 -> α=-38
 └─ MIN (6,4) [α=-38, β=+∞]: P->(4,4)=-38 (v=-38, β=-38) -> α ≥ β (-38 ≥ -38) PRUNES [(4,3), (3,4)] -> Root=-38
```

### B.4 Optimality Guarantee
Alpha-Beta returns the **same move and score** as Minimax (`mm_val == ab_val == abo_val`) because branches cut at $\alpha \ge \beta$ cannot alter root choices.
