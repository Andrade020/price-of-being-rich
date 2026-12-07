# The Price of Being Rich: replication and Lean files

Code for the paper "The Price of Being Rich: Saving for a Place in the Wealth Distribution" by Lucas Rafael de Andrade (PPGCE, Universidade do Estado do Rio de Janeiro).

All results of the paper are theoretical and no data are used. The Python scripts solve the equations of the paper at the parameter values quoted. The Lean files check some of the algebraic steps of the proofs.

## Python

Requirements: Python 3 with numpy, scipy and matplotlib. Commands are run from the root of the repository.

| Item in the paper | Command |
|---|---|
| Tables 1 and 2, slopes and largest transfers | `python reproduce.py` |
| Table 3, the example with risk aversion 10 (Supplement S.1), two incomes (Section 6 and Supplement S.6), abundant status | `python reproduce.py` |
| Peak wealth of pursuers and density jump at the line (Corollary 3 in Section 5, numbers in Section 8); share of the gain kept under cohort balance (Sections 6 and 9) | `python reproduce.py scope` (log: `logs/scope.log`) |
| Remark 1 (risk aversion 2: a higher line is left later) | `python reproduce.py remark1` (log: `logs/remark1.log`) |
| Fee at effective taste zero (Section 6) and Supplement S.3 | `cd code && python fee_parametrization.py` |
| Figures 1 and 2 (written to `figures/`) | `python reproduce.py figures` |
| Supplement S.1 (300 draws, risk aversion above one) | `cd code && python sigma_draws.py 300 7` |
| Supplement S.2 (5000 draws, risky careers) | `cd code && python careers_draws.py 5000 20261205` |
| Supplement S.4, global search for the example of Supplement S.1, bound of Theorem 4(a) | `cd code && python transition_and_search.py` |
| Numbers after Propositions 1, 3 and 4, Propositions S.1 and S.3; turning points in Appendix D | `cd code && python further_results.py` |
| Supplement S.5 (finitely many agents, exact quantiles) | `cd code && python finite_population.py` |

`python reproduce.py` takes more than ten minutes on a modest laptop, and the two sets of random draws take hours. Logs of the other runs are in `logs/`.

## Lean

The folder `lean/` is a Lake project (Lean 4 and Mathlib v4.36.0).

```
cd lean
lake exe cache get
lake build
lake env lean Axioms.lean
```

The files prove elementary algebraic and real-analysis steps used in the proofs. They do not formalize the control problem, the existence and uniqueness of equilibrium, or any theorem of the paper in full. There is no `sorry`, and `Axioms.lean` lists the axioms behind each statement.

| File | Lean statement | Step in the paper |
|---|---|---|
| `Fee.lean` | `feeMap_strictMono`, `le_feeMap_iff`, `fee_consumption`, `fee_utility` | Lemma 2: the change of variable |
| | `fee_parametrization`, `effective_taste` | Theorem 4(a): budget and effective taste |
| | `fee_converse` | Theorem 4(b) |
| `Order.lean` | `g_strictMonoOn`, `entry_fraction`, `exit_fraction` | Theorem 2: the two leading fractions lie in (0,1) |
| | `duration_contraction` | Theorem 2: the inequality 0 < t2'(s) - t1'(s) < 1, given those bounds |
| | `sum_increases_at_two` | Proposition 4: the derivative identity |
| `Cohort.lean` | `cohort_denominator` | Theorem 4(a): the denominator under cohort balance |
| | `mirrored_dates`, `sinh_mul_lt`, `mirrored_sum_lt_two` | Proposition 4: the step giving a + b > T |
| | `sinh_div_lt`, `present_value_per_year` | Proposition 4: from a + b > T to kappa < 1 |
| `Careers.lean` | `entry_term_bound` | Theorem 5(a), Appendix C: the final bound on the entry term |
| | `gamble_width`, `local_criterion` | Proposition S.1 (supplement) |
| | `log_stability`, `sqrt_sum_sq_le` | Lemma 3: the pointwise inequalities |

## License

MIT.
