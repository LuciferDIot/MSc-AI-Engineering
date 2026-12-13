# Task 3: Knowledge Representation and Reasoning (FOL and Prolog)

## Part A: First-Order Logic (FOL)
- **Constants:** `dr_silva`, `kamal`, `artificial_intelligence` | **Variables:** $x, y, l, c, s$
- **Predicates:** $\text{Lecturer}(x)$, $\text{Student}(x)$, $\text{Course}(x)$, $\text{Teaches}(x, y)$, $\text{Studies}(x, y)$, $\text{ComputerScienceStudent}(x)$, $\text{TeachesStudent}(l, s)$
- **Rules:** **I.** $\forall x(\text{Lecturer}(x)\rightarrow\exists y(\text{Course}(y)\land\text{Teaches}(x,y)))$, **II.** $\forall x(\text{Student}(x)\rightarrow\exists y(\text{Course}(y)\land\text{Studies}(x,y)))$, **III.** $\forall x((\text{Student}(x)\land\text{Studies}(x,\text{artificial\_intelligence}))\rightarrow\text{ComputerScienceStudent}(x))$, **IV.** $\forall l,c,s((\text{Lecturer}(l)\land\text{Course}(c)\land\text{Student}(s)\land\text{Teaches}(l,c)\land\text{Studies}(s,c))\rightarrow\text{TeachesStudent}(l,s))$.
- **Facts:** **I.** $\text{Lecturer}(\text{dr\_silva})$, **II.** $\text{Teaches}(\text{dr\_silva}, \text{artificial\_intelligence})$, **III.** $\text{Studies}(\text{kamal}, \text{artificial\_intelligence})$, **IV.** $\text{Course}(\text{artificial\_intelligence})$.

## Part B: FOL Inference
Adding domain axiom $\forall x,c((\text{Studies}(x,c)\land\text{Course}(c))\rightarrow\text{Student}(x))$, Universal Instantiation ($x=\text{kamal}, c=\text{artificial\_intelligence}$) and Modus Ponens derive $\text{Student}(\text{kamal})$ from Facts III and IV, proving $\text{ComputerScienceStudent}(\text{kamal})$ and $\text{TeachesStudent}(\text{dr\_silva}, \text{kamal})$.

## Part C: Prolog Knowledge Base (`task3/university_kb.pl`)
```prolog
% Facts I-IV
lecturer(dr_silva).  teaches(dr_silva, artificial_intelligence).
studies(kamal, artificial_intelligence).  course(artificial_intelligence).
% Domain axiom & required rules (invoking student/1 explicitly)
student(X) :- studies(X, C), course(C).
computer_science_student(X) :- student(X), studies(X, artificial_intelligence).
teaches_student(L, S) :- lecturer(L), course(C), student(S), teaches(L, C), studies(S, C).
% Query: ?- computer_science_student(kamal). -> true.
```
`task3/logic_chaining_verifier.ipynb` confirms `?- computer_science_student(kamal).` outputs **`true.`**

## Part D: Forward Chaining
From Facts I to IV, Domain Axiom first derives `student(kamal)`, Rule 1 derives `computer_science_student(kamal)`, and Rule 2 derives `teaches_student(dr_silva, kamal)` (`True`).

## Part E: Backward Chaining
Goal `computer_science_student(kamal)` matches Rule 1 (`{X/kamal}`), pushing subgoals `[student(kamal), studies(kamal, artificial_intelligence)]`. Resolving `student(kamal)` via `studies(kamal, C)` and `course(C)` matches Facts III and IV (`C = artificial_intelligence`), proving `true`.
