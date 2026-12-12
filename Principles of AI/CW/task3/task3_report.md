# Task 3: Knowledge Representation and Reasoning (FOL and Prolog)

## Part A: First-Order Logic (FOL)
- **Constants:** `dr_silva`, `kamal`, `artificial_intelligence` | **Variables:** $x, y, l, c, s$
- **Predicates:** $\text{Lecturer}(x)$, $\text{Student}(x)$, $\text{Course}(x)$, $\text{Teaches}(x, y)$, $\text{Studies}(x, y)$, $\text{ComputerScienceStudent}(x)$, $\text{TeachesStudent}(l, s)$
- **Rules:** **I.** $\forall x(\text{Lecturer}(x)\rightarrow\exists y(\text{Course}(y)\land\text{Teaches}(x,y)))$, **II.** $\forall x(\text{Student}(x)\rightarrow\exists y(\text{Course}(y)\land\text{Studies}(x,y)))$, **III.** $\forall x((\text{Student}(x)\land\text{Studies}(x,\text{artificial\_intelligence}))\rightarrow\text{ComputerScienceStudent}(x))$, **IV.** $\forall l,c,s((\text{Lecturer}(l)\land\text{Course}(c)\land\text{Student}(s)\land\text{Teaches}(l,c)\land\text{Studies}(s,c))\rightarrow\text{TeachesStudent}(l,s))$.
- **Facts:** **I.** $\text{Lecturer}(\text{dr\_silva})$, **II.** $\text{Teaches}(\text{dr\_silva}, \text{artificial\_intelligence})$, **III.** $\text{Studies}(\text{kamal}, \text{artificial\_intelligence})$, **IV.** $\text{Course}(\text{artificial\_intelligence})$.

## Part B: FOL Inference
By rule $\forall x,c((\text{Studies}(x,c)\land\text{Course}(c))\rightarrow\text{Student}(x))$, Facts III and IV show $\text{Student}(\text{kamal})$.
1. **Kamal is a CS student (`True`):** Setting $x=\text{kamal}$ in Rule III proves $\text{ComputerScienceStudent}(\text{kamal})$.
2. **Dr. Silva teaches Kamal (`True`):** Setting `dr_silva, artificial_intelligence, kamal` in Rule IV proves $\text{TeachesStudent}(\text{dr\_silva}, \text{kamal})$.

## Part C: Prolog Knowledge Base (`task3/university_kb.pl`)
```prolog
% Facts I-IV
lecturer(dr_silva).  teaches(dr_silva, artificial_intelligence).
studies(kamal, artificial_intelligence).  course(artificial_intelligence).
% Domain axiom & required rules
student(X) :- studies(X, C), course(C).
computer_science_student(X) :- studies(X, artificial_intelligence).
teaches_student(L, S) :- lecturer(L), teaches(L, C), course(C), studies(S, C).
% Query: ?- computer_science_student(kamal). -> true.
```
`task3/logic_chaining_verifier.ipynb` verifies `?- computer_science_student(kamal).` outputs **`true.`**

## Part D: Forward Chaining
1. **Facts:** `lecturer(dr_silva)`, `teaches(dr_silva, artificial_intelligence)`, `studies(kamal, artificial_intelligence)`, `course(artificial_intelligence)`.
2. **Fired rules:** `computer_science_student(X)` (`{X/kamal}`) and `teaches_student/2`.
3. **Derived:** `computer_science_student(kamal)` and `teaches_student(dr_silva, kamal)`.
4. **Conclusion:** `computer_science_student(kamal)` = **`True`**.

## Part E: Backward Chaining
- **I. Rule check:** Query `computer_science_student(kamal)` matches `computer_science_student(X)` (`{X/kamal}`) to test `studies(kamal, artificial_intelligence)`.
- **II. Sub-goal trace:** `computer_science_student(kamal)` -> `studies(kamal, artificial_intelligence)` -> **Fact matched** -> **`true`**.
