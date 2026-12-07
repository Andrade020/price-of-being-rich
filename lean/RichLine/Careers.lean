/-
Risky careers: the chain of inequalities that gives concavity above the income at which
pursuit begins (Theorem 5(a), appendix C) and the algebra of the local welfare criterion
(Proposition S.1 of the supplement). Also the pointwise inequality behind Lemma 3.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

namespace RichLine

open Real

/-- Appendix C, final bound: `y² ∂_y [ξ α / (y (y + r))]` at fixed duration is smaller than
`(1 - ξ) / (y + r)`. Here `ξ = e^(-ρ a)`, `ω = r / ρ`, `α = 1/A - 1/c`, `C = ξ + ω A (1 - ξ)`,
`E = ξ^(ω-1) C` and `Λ = ω (C - A) / C`. -/
theorem entry_term_bound {A c ξ ω : ℝ} (hA : 0 < A) (hAc : A < c) (hc : c < 1) (hξ0 : 0 < ξ)
    (hξ1 : ξ < 1) (hω : 1 < ω) :
    let C := ξ + ω * A * (1 - ξ)
    let E := ξ ^ (ω - 1) * C
    let Λ := ω * (C - A) / C
    ξ * (1 / A - 1 / c) * ((1 - E) / Λ - 1 - E) < 1 - ξ := by
  intro C E Λ
  have hω0 : 0 < ω := by linarith
  have h1ξ : 0 < 1 - ξ := by linarith
  have h1A : 0 < 1 - A := by linarith
  have hc0 : 0 < c := lt_trans hA hAc
  have hC0 : 0 < C := by
    have : 0 < ω * A * (1 - ξ) := mul_pos (mul_pos hω0 hA) h1ξ
    simp only [C]; linarith
  have hCA : 0 < C - A := by
    have e : C - A = ξ * (1 - A) + (ω - 1) * (A * (1 - ξ)) := by simp only [C]; ring
    rw [e]
    have : 0 < ξ * (1 - A) := mul_pos hξ0 h1A
    have : 0 < (ω - 1) * (A * (1 - ξ)) := mul_pos (by linarith) (mul_pos hA h1ξ)
    linarith
  have hΛ : 0 < Λ := div_pos (mul_pos hω0 hCA) hC0
  have hE0 : 0 < E := mul_pos (rpow_pos_of_pos hξ0 _) hC0
  -- `E ≥ ξ^ω`, because `C ≥ ξ`
  have hEω : ξ ^ ω ≤ E := by
    have e : ξ ^ ω = ξ ^ (ω - 1) * ξ := by
      rw [← rpow_add_one hξ0.ne']; ring_nf
    rw [e]
    refine mul_le_mul_of_nonneg_left ?_ (rpow_pos_of_pos hξ0 _).le
    have : 0 ≤ ω * A * (1 - ξ) := (mul_pos (mul_pos hω0 hA) h1ξ).le
    simp only [C]; linarith
  -- Bernoulli
  have hBern : 1 - ω * (1 - ξ) ≤ ξ ^ ω := by
    have := one_add_mul_self_le_rpow_one_add (s := ξ - 1) (by linarith) hω.le
    have e : 1 + (ξ - 1) = ξ := by ring
    rw [e] at this
    linarith
  have h1E : 1 - E ≤ ω * (1 - ξ) := by linarith
  have hstep1 : (1 - E) / Λ ≤ (1 - ξ) * C / (C - A) := by
    have e : (1 - ξ) * C / (C - A) = ω * (1 - ξ) / Λ := by
      simp only [Λ]; field_simp
    rw [e]
    exact div_le_div_of_nonneg_right h1E hΛ.le
  have hstep2 : ξ * ((1 - E) / Λ - 1) ≤ ξ * (A - ξ * C) / (C - A) := by
    have e : ξ * (A - ξ * C) / (C - A) = ξ * ((1 - ξ) * C / (C - A) - 1) := by
      field_simp
      ring
    rw [e]
    exact mul_le_mul_of_nonneg_left (by linarith) hξ0.le
  have hstep3 : ξ * (A - ξ * C) / (C - A) ≤ A * (1 - ξ) / (1 - A) := by
    rw [div_le_div_iff₀ hCA h1A]
    set C0 := ξ + A * (1 - ξ) with hC0def
    have hClow : C0 ≤ C := by
      have : 0 ≤ (ω - 1) * (A * (1 - ξ)) := (mul_pos (by linarith) (mul_pos hA h1ξ)).le
      simp only [C, hC0def]; nlinarith
    -- the difference of the two sides is increasing in `C` and nonnegative at `C0`
    have hfac : A * (1 - ξ) * (C - A) - ξ * (A - ξ * C) * (1 - A)
        = (C - C0) * (A * (1 - ξ) + ξ ^ 2 * (1 - A)) + ξ ^ 3 * (1 - A) ^ 2 := by
      rw [hC0def]; ring
    have h1 : 0 ≤ (C - C0) * (A * (1 - ξ) + ξ ^ 2 * (1 - A)) :=
      mul_nonneg (by linarith)
        (add_nonneg (mul_nonneg hA.le h1ξ.le) (mul_nonneg (sq_nonneg _) h1A.le))
    have h2 : 0 ≤ ξ ^ 3 * (1 - A) ^ 2 := mul_nonneg (pow_nonneg hξ0.le _) (sq_nonneg _)
    linarith
  have hchain : ξ * ((1 - E) / Λ - 1) ≤ A * (1 - ξ) / (1 - A) := le_trans hstep2 hstep3
  have hdrop : ξ * ((1 - E) / Λ - 1 - E) < ξ * ((1 - E) / Λ - 1) :=
    mul_lt_mul_of_pos_left (by linarith) hξ0
  have hlt : ξ * ((1 - E) / Λ - 1 - E) < A * (1 - ξ) / (1 - A) := lt_of_lt_of_le hdrop hchain
  have hα : 0 < 1 / A - 1 / c := by
    have := one_div_lt_one_div_of_lt hA hAc
    linarith
  have hαA : (1 / A - 1 / c) * (A / (1 - A)) < 1 := by
    have e : (1 / A - 1 / c) * (A / (1 - A)) = (c - A) / (c * (1 - A)) := by
      field_simp
    rw [e, div_lt_one (mul_pos hc0 h1A)]
    nlinarith
  calc ξ * (1 / A - 1 / c) * ((1 - E) / Λ - 1 - E)
      = (1 / A - 1 / c) * (ξ * ((1 - E) / Λ - 1 - E)) := by ring
    _ < (1 / A - 1 / c) * (A * (1 - ξ) / (1 - A)) := mul_lt_mul_of_pos_left hlt hα
    _ = ((1 / A - 1 / c) * (A / (1 - A))) * (1 - ξ) := by ring
    _ < 1 * (1 - ξ) := mul_lt_mul_of_pos_right hαA h1ξ
    _ = 1 - ξ := one_mul _

/-- Proposition S.1: the tangency condition gives the width of the gamble. -/
theorem gamble_width {D P yH yL m : ℝ} (hD : 0 < D) (hP : 0 < P) (hH : 0 < yH) (hL : 0 < yL)
    (hm : m = 1 / yH) (htan : D / yH + P / yH ^ 2 = D / yL) :
    (yH - yL) / yH = 1 / (1 + D / (m * P)) := by
  have hyL : yL = D * yH ^ 2 / (D * yH + P) := by
    have hden : 0 < D * yH + P := by positivity
    rw [eq_div_iff hden.ne']
    field_simp at htan
    nlinarith
  have hden : 0 < D * yH + P := by positivity
  rw [hyL, hm]
  field_simp
  ring

/-- Proposition S.1: the sign of the bracket, with `s = τ'_y(y_H)`, `m_H = 1 / y_H` and elasticity
`ε = y_H s / τ_H`. -/
theorem local_criterion {s yH yL τH k : ℝ} (hs : 0 < s) (hH : 0 < yH) (hτ : 0 < τH) (hk : 0 < k)
    (hw : (yH - yL) / yH = 1 / k) :
    0 < 1 / s - (yH - yL) / τH ↔ yH * s / τH < k := by
  have e : yH - yL = yH / k := by
    field_simp at hw ⊢
    linarith
  rw [e, sub_pos, div_div, div_lt_div_iff₀ (mul_pos hk hτ) hs, div_lt_iff₀ hτ]
  constructor <;> intro h <;> linarith

/-- The pointwise inequality behind Lemma 3. -/
theorem log_stability {U : ℝ} (hU : 0 < U) : (sqrt U - 1) ^ 2 ≤ U - 1 - log U := by
  have hs : 0 < sqrt U := sqrt_pos.mpr hU
  have h := log_le_sub_one_of_pos hs
  rw [log_sqrt hU.le] at h
  have e : (sqrt U - 1) ^ 2 = U - 2 * sqrt U + 1 := by
    rw [sub_sq, sq_sqrt hU.le]; ring
  rw [e]
  linarith

/-- The second pointwise inequality used with the Cauchy-Schwarz inequality. -/
theorem sqrt_sum_sq_le {U : ℝ} (hU : 0 ≤ U) : (sqrt U + 1) ^ 2 ≤ 2 * (U + 1) := by
  have e : (sqrt U + 1) ^ 2 = U + 2 * sqrt U + 1 := by
    rw [add_sq, sq_sqrt hU]; ring
  have h : 0 ≤ (sqrt U - 1) ^ 2 := sq_nonneg _
  rw [sub_sq, sq_sqrt hU] at h
  rw [e]
  linarith

end RichLine
