/-
The fee on being rich (Lemma 2 and Theorem 4(a)-(b) of the paper): the algebra of the
change of variable and of the budget parametrization.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

namespace RichLine

open Real

/-- The change of variable `W ↦ W + (ν⁻¹ - 1) max (W - M) 0`. -/
noncomputable def feeMap (ν M W : ℝ) : ℝ := W + (ν⁻¹ - 1) * max (W - M) 0

lemma feeMap_of_le {ν M W : ℝ} (h : W ≤ M) : feeMap ν M W = W := by
  have : max (W - M) 0 = 0 := max_eq_right (by linarith)
  simp [feeMap, this]

lemma feeMap_of_ge {ν M W : ℝ} (h : M ≤ W) : feeMap ν M W = M + (W - M) / ν := by
  have : max (W - M) 0 = W - M := max_eq_left (by linarith)
  rw [feeMap, this, div_eq_inv_mul]
  ring

/-- The map is strictly increasing, hence one to one on wealth levels. -/
theorem feeMap_strictMono {ν M : ℝ} (h0 : 0 < ν) (h1 : ν ≤ 1) : StrictMono (feeMap ν M) := by
  intro a b hab
  have hinv : (0 : ℝ) ≤ ν⁻¹ - 1 := by
    have : 1 ≤ ν⁻¹ := (one_le_inv₀ h0).mpr h1
    linarith
  have hmax : max (a - M) 0 ≤ max (b - M) 0 := max_le_max (by linarith) le_rfl
  have := mul_le_mul_of_nonneg_left hmax hinv
  unfold feeMap
  linarith

/-- The map does not change the dates at which wealth is at or above the line. -/
theorem le_feeMap_iff {ν M W : ℝ} (h0 : 0 < ν) : M ≤ feeMap ν M W ↔ M ≤ W := by
  constructor
  · intro h
    by_contra hW
    rw [not_le] at hW
    rw [feeMap_of_le hW.le] at h
    linarith
  · intro h
    rw [feeMap_of_ge h]
    have : 0 ≤ (W - M) / ν := div_nonneg (by linarith) h0.le
    linarith

/-- Above the line, consumption on the transformed path is consumption with the fee divided
by `ν`. Here `Y = W - M`, `Y'` is its derivative and `K` is `r M + Z`. -/
theorem fee_consumption {ν K f r Y Y' : ℝ} (h0 : 0 < ν) (hf : K - f = ν * K) :
    K + (r * Y - Y') / ν = (K - f + r * Y - Y') / ν := by
  have h : ν ≠ 0 := h0.ne'
  rw [hf]
  field_simp
  ring

/-- The flow utility with the fee equals the flow utility without it at the effective taste. -/
theorem fee_utility {ν x θ : ℝ} (h0 : 0 < ν) (hx : 0 < x) :
    log x + θ = log (x / ν) + (θ + log ν) := by
  rw [log_div hx.ne' h0.ne']
  ring

/-- Theorem 4(a): with `Z = 1 / (1 - qκχ)`, `f = χ Z` and `M = Z m`, income is one plus the
transfer, and the fee is the share `χ / (1 + r m)` of total income at the line. -/
theorem fee_parametrization {q κ χ r m Z f R : ℝ} (hden : 0 < 1 - q * κ * χ)
    (hZ : Z = 1 / (1 - q * κ * χ)) (hf : f = χ * Z) (hR : R = κ * q * f) :
    Z = 1 + R ∧ f / (r * (Z * m) + Z) = χ / (1 + r * m) := by
  have hZpos : 0 < Z := by rw [hZ]; positivity
  have hd : (1 - q * κ * χ) ≠ 0 := hden.ne'
  constructor
  · rw [hR, hf, hZ]
    field_simp
    ring
  · have hsum : r * (Z * m) + Z = Z * (1 + r * m) := by ring
    rw [hsum, hf, mul_comm χ Z, mul_div_mul_left _ _ hZpos.ne']

/-- With `χ = (1 + r m)(1 - e^(η - θ))`, the effective taste of the fee is `η`. -/
theorem effective_taste {χ r m θ η : ℝ} (hm : 0 < 1 + r * m)
    (hχ : χ = (1 + r * m) * (1 - exp (η - θ))) :
    θ + log (1 - χ / (1 + r * m)) = η := by
  have h : χ / (1 + r * m) = 1 - exp (η - θ) := by
    rw [hχ]
    field_simp
  rw [h, sub_sub_cancel, log_exp]
  ring

/-- Theorem 4(b): budget balance gives back the parametrization. -/
theorem fee_converse {q κ χ f Z : ℝ} (hZ : 0 < Z) (hf : f = χ * Z) (hb : Z = 1 + q * κ * f) :
    1 - q * κ * χ = 1 / Z := by
  rw [eq_div_iff hZ.ne']
  have : Z = 1 + q * κ * χ * Z := by
    rw [hf] at hb
    linear_combination hb
  linear_combination this

end RichLine
