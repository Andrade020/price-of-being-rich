/-
Cohort balance (Theorem 4(a), last statement, and the end of the proof of Proposition 4):
the denominator never vanishes, the identity at mirrored dates, the hyperbolic inequalities,
and the comparison of present values for an interval centred after mid life.
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Tactic

namespace RichLine

open Real Set

/-- Present value at rate `r` of one unit per unit of time between `a` and `b`. -/
noncomputable def PV (r a b : ℝ) : ℝ := (exp (-r * a) - exp (-r * b)) / r

lemma PV_pos {r a b : ℝ} (hr : 0 < r) (hab : a < b) : 0 < PV r a b := by
  unfold PV
  apply div_pos _ hr
  have : -r * b < -r * a := by nlinarith
  have := exp_lt_exp.mpr this
  linarith

/-- `q κ χ < 1` under cohort balance. The hypothesis `1 + r m ≤ e^(r a)` says that wealth
reaches the line `m` no earlier than date `a` at income one. -/
theorem cohort_denominator {r m a b T q θ η : ℝ} (hr : 0 < r) (hm : 0 ≤ m) (ha : 0 ≤ a)
    (hab : a < b) (hbT : b ≤ T) (hq : 0 ≤ q) (hqτ : q ≤ (b - a) / T) (hη : η ≤ θ)
    (hreach : 1 + r * m ≤ exp (r * a)) :
    q * (PV r a b / ((b - a) / T * PV r 0 T)) * ((1 + r * m) * (1 - exp (η - θ))) < 1 := by
  have hT : 0 < T := by linarith
  have hτ : 0 < (b - a) / T := div_pos (by linarith) hT
  have hP : 0 < PV r a b := PV_pos hr hab
  have hP0 : 0 < PV r 0 T := PV_pos hr hT
  have he1 : exp (η - θ) ≤ 1 := by
    rw [← exp_zero]; exact exp_le_exp.mpr (by linarith)
  have he0 : 0 < exp (η - θ) := exp_pos _
  have hkey : exp (r * a) * PV r a b ≤ PV r 0 T := by
    unfold PV
    rw [← mul_div_assoc]
    apply div_le_div_of_nonneg_right _ hr.le
    have h1 : exp (r * a) * exp (-r * a) = 1 := by
      rw [← exp_add]; simp
    have h2 : exp (r * a) * exp (-r * b) = exp (-r * (b - a)) := by
      rw [← exp_add]; ring_nf
    have h3 : exp (-r * T) ≤ exp (-r * (b - a)) := exp_le_exp.mpr (by nlinarith)
    have h4 : exp (-r * (0 : ℝ)) = 1 := by simp
    rw [mul_sub, h1, h2, h4]
    linarith
  have hfrac : q / ((b - a) / T) ≤ 1 := (div_le_one hτ).mpr hqτ
  have hlast : (1 + r * m) * PV r a b ≤ PV r 0 T :=
    le_trans (mul_le_mul_of_nonneg_right hreach hP.le) hkey
  have hrw : q * (PV r a b / ((b - a) / T * PV r 0 T)) * ((1 + r * m) * (1 - exp (η - θ)))
      = (q / ((b - a) / T)) * (((1 + r * m) * PV r a b) / PV r 0 T) * (1 - exp (η - θ)) := by
    field_simp
  rw [hrw]
  have hA : ((1 + r * m) * PV r a b) / PV r 0 T ≤ 1 := (div_le_one hP0).mpr hlast
  have hA0 : 0 ≤ ((1 + r * m) * PV r a b) / PV r 0 T :=
    div_nonneg (mul_nonneg (by nlinarith) hP.le) hP0.le
  have hprod : (q / ((b - a) / T)) * (((1 + r * m) * PV r a b) / PV r 0 T) ≤ 1 :=
    (mul_le_mul hfrac hA hA0 zero_le_one).trans (one_mul 1).le
  have hq0 : 0 ≤ (q / ((b - a) / T)) * (((1 + r * m) * PV r a b) / PV r 0 T) :=
    mul_nonneg (div_nonneg hq hτ.le) hA0
  have : (q / ((b - a) / T)) * (((1 + r * m) * PV r a b) / PV r 0 T) * (1 - exp (η - θ))
      ≤ 1 * (1 - exp (η - θ)) := mul_le_mul_of_nonneg_right hprod (by linarith)
  linarith

/-- The identity at mirrored dates, with `y = e^(r a)`, `w = e^(ρ a)` and `c = ρ / r`. -/
theorem mirrored_dates {c E y w : ℝ} (hy : y ≠ 0) (hw0 : w ≠ 0) (hw : w - 1 ≠ 0) :
    c * (E * y - 1) / (w - 1) + c * (1 - E / y) / (1 - 1 / w)
      = (1 - w / y ^ 2) * (c * (E * y - 1) / (w - 1)) + c * (w / (w - 1)) * (1 - 1 / y ^ 2) := by
  have h1 : 1 - 1 / w = (w - 1) / w := by field_simp
  rw [h1]
  field_simp
  ring

/-- `sinh (k x) < k sinh x` for `x > 0` and `0 < k < 1`. -/
theorem sinh_mul_lt {k x : ℝ} (hk0 : 0 < k) (hk1 : k < 1) (hx : 0 < x) :
    sinh (k * x) < k * sinh x := by
  have hconv : StrictConvexOn ℝ (Ici (0 : ℝ)) sinh := by
    apply strictConvexOn_of_deriv2_pos (convex_Ici 0) continuous_sinh.continuousOn
    intro y hy
    rw [interior_Ici] at hy
    have : deriv^[2] sinh y = sinh y := by
      simp [Function.iterate_succ, Real.deriv_sinh, Real.deriv_cosh]
    rw [this]
    exact sinh_pos_iff.mpr hy
  have h := hconv.2 (mem_Ici.mpr hx.le) (mem_Ici.mpr le_rfl) hx.ne' hk0 (by linarith : 0 < 1 - k)
    (by ring)
  simpa using h

/-- With `X < 1`, `w = e^(c x)` and `y = e^x`, the sum at mirrored dates is below two. -/
theorem mirrored_sum_lt_two {c x X : ℝ} (hc0 : 0 < c) (hc1 : c < 1) (hx : 0 < x) (hX : X < 1) :
    (1 - exp (c * x) / exp x ^ 2) * X
      + c * (exp (c * x) / (exp (c * x) - 1)) * (1 - 1 / exp x ^ 2) < 2 := by
  set w := exp (c * x) with hw
  set y := exp x with hy
  have hy0 : 0 < y := exp_pos _
  have hw0 : 0 < w := exp_pos _
  have hy1 : 1 < y := one_lt_exp_iff.mpr hx
  have hw1 : 1 < w := one_lt_exp_iff.mpr (by positivity)
  have hwy : w < y := exp_lt_exp.mpr (by nlinarith)
  have hcoef : 0 < 1 - w / y ^ 2 := by
    have : w / y ^ 2 < 1 := by
      rw [div_lt_one (by positivity)]
      nlinarith
    linarith
  have hmain : c * (y ^ 2 - 1) * w < (w - 1) * (y ^ 2 + w) := by
    have h := sinh_mul_lt (k := 1 - c) (x := x) (by linarith) (by linarith) hx
    have e1 : exp ((1 - c) * x) = y / w := by
      rw [hy, hw, ← exp_sub]; ring_nf
    have e2 : exp (-((1 - c) * x)) = w / y := by
      rw [hy, hw, ← exp_sub]; ring_nf
    have e3 : exp (-x) = 1 / y := by
      rw [hy, exp_neg, one_div]
    rw [sinh_eq, sinh_eq, e1, e2, e3, ← hy] at h
    have h' := mul_lt_mul_of_pos_right h (by positivity : (0 : ℝ) < 2 * y * w)
    have l : (y / w - w / y) / 2 * (2 * y * w) = y ^ 2 - w ^ 2 := by field_simp
    have rr : (1 - c) * ((y - 1 / y) / 2) * (2 * y * w) = (1 - c) * (y ^ 2 - 1) * w := by
      field_simp
    rw [l, rr] at h'
    nlinarith
  have hsecond : c * (w / (w - 1)) * (1 - 1 / y ^ 2) < 1 + w / y ^ 2 := by
    have hw' : 0 < w - 1 := by linarith
    have l : c * (w / (w - 1)) * (1 - 1 / y ^ 2) = c * (y ^ 2 - 1) * w / ((w - 1) * y ^ 2) := by
      field_simp
    have rr : 1 + w / y ^ 2 = (w - 1) * (y ^ 2 + w) / ((w - 1) * y ^ 2) := by
      field_simp
    rw [l, rr]
    exact div_lt_div_of_pos_right hmain (by positivity)
  have hfirst : (1 - w / y ^ 2) * X < (1 - w / y ^ 2) * 1 := mul_lt_mul_of_pos_left hX hcoef
  linarith

/-- `sinh x / x` is strictly increasing on the positive numbers. -/
theorem sinh_div_lt {x y : ℝ} (hx : 0 < x) (hxy : x < y) : sinh x / x < sinh y / y := by
  have hy : 0 < y := lt_trans hx hxy
  have h := sinh_mul_lt (k := x / y) (x := y) (div_pos hx hy) ((div_lt_one hy).mpr hxy) hy
  rw [div_mul_cancel₀ x hy.ne'] at h
  rw [div_lt_div_iff₀ hx hy]
  have h' := mul_lt_mul_of_pos_right h hy
  have : x / y * sinh y * y = sinh y * x := by field_simp
  linarith

lemma PV_eq_sinh {r a b : ℝ} (hr : r ≠ 0) (hab : b - a ≠ 0) :
    PV r a b / (b - a)
      = exp (-r * ((a + b) / 2)) * (sinh (r * ((b - a) / 2)) / (r * ((b - a) / 2))) := by
  have h1 : exp (-r * a) = exp (-r * ((a + b) / 2)) * exp (r * ((b - a) / 2)) := by
    rw [← exp_add]; ring_nf
  have h2 : exp (-r * b) = exp (-r * ((a + b) / 2)) * exp (-(r * ((b - a) / 2))) := by
    rw [← exp_add]; ring_nf
  unfold PV
  rw [h1, h2, sinh_eq]
  field_simp

/-- Proposition 4, last step: an interval above the line with `a + b > T` has a lower present
value per unit of time than the whole life, so that `κ < 1`. -/
theorem present_value_per_year {r a b T : ℝ} (hr : 0 < r) (hab : a < b) (hbT : b ≤ T)
    (hmid : T < a + b) : PV r a b / (b - a) < PV r 0 T / T := by
  have hT : 0 < T := by linarith
  have h0 : PV r 0 T / T = exp (-r * (T / 2)) * (sinh (r * (T / 2)) / (r * (T / 2))) := by
    have := PV_eq_sinh (r := r) (a := 0) (b := T) hr.ne' (by linarith : T - 0 ≠ 0)
    simpa using this
  rw [PV_eq_sinh hr.ne' (by linarith : b - a ≠ 0), h0]
  have hhalf : (b - a) / 2 < T / 2 := by linarith
  have hx : 0 < r * ((b - a) / 2) := mul_pos hr (by linarith)
  have hxy : r * ((b - a) / 2) < r * (T / 2) := mul_lt_mul_of_pos_left hhalf hr
  have hs := sinh_div_lt hx hxy
  have he : exp (-r * ((a + b) / 2)) < exp (-r * (T / 2)) := exp_lt_exp.mpr (by nlinarith)
  have hspos : 0 ≤ sinh (r * ((b - a) / 2)) / (r * ((b - a) / 2)) :=
    div_nonneg (sinh_nonneg_iff.mpr hx.le) hx.le
  exact mul_lt_mul'' he hs (exp_pos _).le hspos

end RichLine
