# Task 2: Variable-Terrain Pathfinding and Adversarial Pruning

## Part A: Variable-Terrain Maze Search, Replanning and Statistical Testing
Each $8 \times 8$ maze (`task2/task2_search_and_games.ipynb`) has `6` walls (`#`), ~70% clear tiles (`1`), and ~30% rough (`2`) or hazard (`3`) tiles costing $c(u, v) \in \{1, 2, 3\}$. On Maze 1 (`seed=101`, `(6,5)` to `(1,0)`, cost `7`), all methods find `[(6,5)->(5,4)->(4,3)->(3,2)->(2,1)->(1,0)]`: IDDFS visits `291` nodes, Best-First `6`, and A\* `8`. Because 8-way moves require $k \ge h_{\text{Chebyshev}}(n) = \max(|r_n - r_G|, |c_n - c_G|)$ hops and every move obeys $c(u,v) \ge 1$, true cost satisfies $h^*(n) \ge h_{\text{Chebyshev}}(n)$ and consistency $|h(u)-h(v)| \le 1 \le c(u,v)$ holds, proving A\* optimality. Under bounded heuristic error $\Delta = h^*(n) - h(n)$, A\* time scales near $f \le C^*$ bands ($O(b^d)$ worst case) instead of blind depth.

| Algorithm | Complete? | Optimal? | Complexity | Mean Time (min) | Time Var ($s^2$) | Mean Cost | Cost Var ($s^2$) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **IDDFS** | Yes | Hop-only | $O(b^d)$ | 274.80 | 5,414.70 | 8.00 | 1.00 |
| **Best-First** ($f=h$) | Yes (graph) | No | $O(b^m)$ | 6.80 | 0.70 | 8.40 | 0.80 |
| **A\*** ($f=g+h$) | Yes | **Yes** | $O(b^d)$ | 7.60 | 1.30 | **6.20** | 0.70 |

Paired $t$-test (`A*` vs `Best-First`) gives $t = 2.1381, p = 0.0993$ ($\text{df}=4$) (tied speed at $\alpha=0.05$) while cutting terrain cost **26.2%** (`6.20` vs `8.40`). Blocking a tile at `40%` progress confirms suffix replanning saves nodes over full restarts (`5.8` vs `13.0` A\* min, `5.4` vs `7.4` Best-First, `166.0` vs `316.0` IDDFS), while only A\* restores optimal detours (`+0` to `+2` cost).

---

## Part B: Adversarial Search and Alpha-Beta Pruning
Evader (`MAX`) opposes Pursuer (`MIN`) on Maze 1 (depth `4`) with $\text{Eval}(s) = -10\,d_{\text{BFS}}(\text{evader},\text{goal}) + 6\,d_{\text{BFS}}(\text{pursuer},\text{evader})$ (`Eval` assumes rational adversarial moves):

| Configuration | Move | Val | Minimax Nodes | AB Unordered (Saved / %) | AB Ordered (Saved / %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1: Mid-Maze Chase** | `(5,5)` | `-44` | 2,692 | 1,029 (-1,663 / **61.8%**) | 250 (-2,442 / **90.7%**) |
| **2: Near-Goal Pursuit** | `(1,0)` | `999` | 1,663 | 642 (-1,021 / **61.4%**) | 54 (-1,609 / **96.8%**) |
| **3: Barrier Bottleneck** | `(5,1)` | `-34` | 987 | 440 (-547 / **55.4%**) | 183 (-804 / **81.5%**) |

Move ordering increases pruning from **55.4% to 61.8%** up to **81.5% to 96.8%**. The depth-2 trace shows intermediate $v$/$\beta$ updates firing $\alpha \ge \beta$ (`-38 >= -38`), skipping `(4,3)` and `(3,4)`:

```text
Root MAX (5,4) [α=-∞, β=+∞]
  ├─ MIN (4,3): P->(4,3)=-998 (v=-998, β=-998), P->(3,4)=-24, P->(4,4)=-24 -> Root α=-998
  ├─ MIN (6,5): P->(4,4)=-38 (v=-38, β=-38), P->(4,3)=-38, P->(3,4)=-32 -> Root α=-38
  └─ MIN (6,4): P->(4,4)=-38 (v=-38, β=-38) -> α ≥ β (-38 ≥ -38) PRUNES [(4,3), (3,4)] -> Val=-38
```

Alpha-Beta preserves **exact Minimax optimality** (`mm_val == ab_val == abo_val`) under rational play because any pruned `MIN` subtree obeys $v \le \alpha$ and can never surpass existing `MAX` option $\alpha$.
