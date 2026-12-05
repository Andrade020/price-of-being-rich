/-
The central step of Theorem 2 (a higher line): monotonicity of `(w - 1) w^(-σ)` for relative
risk aversion `σ ≤ 1`, the bounds on the two leading fractions, and the inequality
`0 < t₂'(s) - t₁'(s) < 1`.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Tactic

namespace RichLine

open Real Set

/-- `w H'(w) = σ g(w)` with `g(w) = (w - 1) w^(-σ)`. -/
noncomputable def g (σ w : ℝ) : ℝ := (w - 1) * w ^ (-σ)

/-- For `σ ∈ [0, 1]` the function `g` is strictly increasing on the positive numbers, so that
`|g|` decreases below one and increases above one. -/
theorem g_strictMonoOn {σ : ℝ} (h0 : 0 ≤ σ) (h1 : σ ≤ 1) : StrictMonoOn (g σ) (Ioi 0) := by
  have hd : ∀ w : ℝ, 0 < w →
      HasDerivAt (g σ) (w ^ (-σ - 1) * (w * (1 - σ) + σ)) w := by
    intro w hw
    have h : HasDerivAt (fun x : ℝ => (x - 1) * x ^ (-σ))
        (1 * w ^ (-σ) + (w - 1) * (-σ * w ^ (-σ - 1))) w :=
      ((hasDerivAt_id w).sub_const 1).mul (hasDerivAt_rpow_const (Or.inl hw.ne'))
    have e : w ^ (-σ) = w ^ (-σ - 1) * w := by
      rw [← rpow_add_one hw.ne']; ring_nf
    have : 1 * w ^ (-σ) + (w - 1) * (-σ * w ^ (-σ - 1))
        = w ^ (-σ - 1) * (w * (1 - σ) + σ) := by
      rw [e]; ring
    rw [this] at h
    exact h
  apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
  · exact fun w hw => (hd w hw).continuousAt.continuousWithinAt
  · intro w hw
    rw [interior_Ioi] at hw
    have hw0 : 0 < w := hw
    rw [(hd w hw0).deriv]
    have : 0 < w * (1 - σ) + σ := by
      rcases h0.eq_or_lt with h | h
      · rw [← h]; linarith
      · nlinarith [mul_nonneg hw0.le (by linarith : 0 ≤ 1 - σ)]
    exact mul_pos (rpow_pos_of_pos hw0 _) this

lemma g_one (σ : ℝ) : g σ 1 = 0 := by simp [g]

/-- Entry side: `0 < c H'(c) / (A H'(A)) < 1` when `0 < A < c < 1`. -/
theorem entry_fraction {σ A c : ℝ} (h0 : 0 ≤ σ) (h1 : σ ≤ 1) (hA : 0 < A) (hAc : A < c)
    (hc : c < 1) : 0 < g σ c / g σ A ∧ g σ c / g σ A < 1 := by
  have hm := g_strictMonoOn h0 h1
  have hc0 : 0 < c := lt_trans hA hAc
  have hAcg : g σ A < g σ c := hm hA hc0 hAc
  have hc1 : g σ c < 0 := by
    have := hm hc0 (show (0 : ℝ) < 1 from one_pos) hc
    rwa [g_one] at this
  have hAneg : g σ A < 0 := lt_trans hAcg hc1
  refine ⟨div_pos_of_neg_of_neg hc1 hAneg, ?_⟩
  rw [div_lt_one_of_neg hAneg]
  exact hAcg

/-- Exit side: `0 < d H'(d) / (B H'(B)) < 1` when `1 < d < B`. -/
theorem exit_fraction {σ d B : ℝ} (h0 : 0 ≤ σ) (h1 : σ ≤ 1) (hd : 1 < d) (hdB : d < B) :
    0 < g σ d / g σ B ∧ g σ d / g σ B < 1 := by
  have hm := g_strictMonoOn h0 h1
  have hd0 : (0 : ℝ) < d := lt_trans one_pos hd
  have hB0 : (0 : ℝ) < B := lt_trans hd0 hdB
  have hpos : 0 < g σ d := by
    have := hm (show (0 : ℝ) < 1 from one_pos) hd0 hd
    rwa [g_one] at this
  have hlt : g σ d < g σ B := hm hd0 hB0 hdB
  have hBpos : 0 < g σ B := lt_trans hpos hlt
  exact ⟨div_pos hpos hBpos, (div_lt_one hBpos).mpr hlt⟩

/-- The inequality (A.4). `α` and `β` are the leading fractions, `lc < 0 < ld` the
logarithmic derivatives of `c` and `d`, which differ by `k`, and `p₁ > k A`, `p₂ > k B` the
partial derivatives of the two equations with respect to the dates. -/
theorem duration_contraction {A B α β lc ld k p₁ p₂ : ℝ} (hk : 0 < k) (hA : 0 < A) (hB : 0 < B)
    (hα0 : 0 < α) (hα1 : α < 1) (hβ0 : 0 < β) (hβ1 : β < 1) (hlc : lc < 0) (hld : 0 < ld)
    (hsum : ld - lc = k) (hp₁ : k * A < p₁) (hp₂ : k * B < p₂) :
    0 < B * (β * ld) / p₂ - A * (α * lc) / p₁ ∧
      B * (β * ld) / p₂ - A * (α * lc) / p₁ < 1 := by
  have hp1 : 0 < p₁ := lt_trans (mul_pos hk hA) hp₁
  have hp2 : 0 < p₂ := lt_trans (mul_pos hk hB) hp₂
  have h2 : 0 < B * (β * ld) / p₂ := div_pos (mul_pos hB (mul_pos hβ0 hld)) hp2
  have h1 : A * (α * lc) / p₁ < 0 :=
    div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hA (mul_neg_of_pos_of_neg hα0 hlc)) hp1
  refine ⟨by linarith, ?_⟩
  have u2 : B * (β * ld) / p₂ < ld / k := by
    rw [div_lt_div_iff₀ hp2 hk]
    have : β * ld < ld := by nlinarith
    calc B * (β * ld) * k = (k * B) * (β * ld) := by ring
      _ < p₂ * (β * ld) := mul_lt_mul_of_pos_right hp₂ (mul_pos hβ0 hld)
      _ < p₂ * ld := mul_lt_mul_of_pos_left this hp2
      _ = ld * p₂ := by ring
  have u1 : -(A * (α * lc) / p₁) < -lc / k := by
    rw [← neg_div, div_lt_div_iff₀ hp1 hk]
    have hn : 0 < α * (-lc) := mul_pos hα0 (by linarith)
    have : α * (-lc) < -lc := by nlinarith
    calc -(A * (α * lc)) * k = (k * A) * (α * (-lc)) := by ring
      _ < p₁ * (α * (-lc)) := mul_lt_mul_of_pos_right hp₁ hn
      _ < p₁ * (-lc) := mul_lt_mul_of_pos_left this hp1
      _ = -lc * p₁ := by ring
  have : ld / k + -lc / k = 1 := by
    rw [← add_div, ← sub_eq_add_neg, hsum, div_self hk.ne']
  linarith

/-- The derivative step in the proof of Proposition 4: at a point with `A = 1 - v` and
`B = 1 + v` the sum `A + B` would be increasing in the taste. -/
theorem sum_increases_at_two {v : ℝ} (hv : v ≠ 0) :
    (1 + v) ^ 2 / v - (1 - v) ^ 2 / v = 4 := by
  field_simp
  ring

end RichLine
