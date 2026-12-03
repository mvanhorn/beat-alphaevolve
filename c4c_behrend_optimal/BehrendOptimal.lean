import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Nat.Prime.Infinite
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Combinatorics.Additive.AP.Three.Defs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Optimal Two-Band Building Block for Behrend's Construction (C_4c / Erdős #142)

We construct a one-parameter family of two-band building blocks in `[0, 1) × (ℝ / ℤ)`
parameterized by slope `k ∈ [1/2, 3/4]` and band separation `ε ∈ (0, 1/48]`, with
area approaching `1/2 - k/6 - 1/(16*k)`.

By AM-GM, the unique global maximum of `1/2 - k/6 - 1/(16*k)` is attained at
`k* = √6 / 4`, yielding exact limiting area
`A* = 1/2 - 1/(2*√6) = 5 / (12 + 2*√6) ≈ 0.295875854768`,
which improves the Behrend constant `C_4c` for 3-AP-free subsets of `{1, ..., N}` to
`C_4c ≤ 2 * √(log₂((12 + 2*√6) / 5)) ≈ 2.6509893444`
(natural-log constant `2 * √(log((12 + 2*√6) / 5)) ≈ 2.2070934028`).
-/

namespace BehrendOptimal

noncomputable section

/-- Valid geometric parameters for the optimal two-band building block. -/
structure BlockParams where
  k : ℝ
  eps : ℝ
  hk_lo : 1 / 2 ≤ k
  hk_hi : k ≤ 3 / 4
  heps_pos : 0 < eps
  heps_hi : eps ≤ 1 / 48

namespace BlockParams

def c2 (P : BlockParams) : ℝ := P.k / 3
def c1 (P : BlockParams) : ℝ := P.k / 6
def c0 (P : BlockParams) : ℝ := 1 / 4 - P.k / 3
def M (P : BlockParams) : ℝ := 20 / P.eps ^ 2

lemma c0_add_c2 (P : BlockParams) : P.c0 + P.c2 = 1 / 4 := by
  unfold c0 c2; ring

lemma c1_add_c2 (P : BlockParams) : P.c1 + P.c2 = P.k / 2 := by
  unfold c1 c2; ring

lemma k_pos (P : BlockParams) : 0 < P.k := by linarith [P.hk_lo]

lemma M_pos (P : BlockParams) : 0 < P.M := by
  have := P.heps_pos
  unfold M; positivity

lemma M_ge_two (P : BlockParams) : 2 ≤ P.M := by
  unfold M
  have heps := P.heps_pos
  have h1 : P.eps ^ 2 ≤ (1 / 48 : ℝ) ^ 2 := by nlinarith [P.heps_pos, P.heps_hi]
  have h2 : 0 < P.eps ^ 2 := by positivity
  rw [le_div_iff₀ h2]
  nlinarith

end BlockParams

/-! ### Section 1: Continuous Geometry and Potential Gap -/

def Lower (P : BlockParams) (s a : ℝ) : Prop :=
  0 < s ∧ s ≤ 1 / 2 ∧ |a| < 1 / 4 ∧ |a| < P.c0 + P.k * s

def Upper (P : BlockParams) (s u : ℝ) : Prop :=
  1 / 2 + P.eps ≤ s ∧ s < 5 / 6 ∧ |u| < 1 / 8 ∧
    |u| < P.c1 + P.k * (s - 1 / 2) ∧
    |u| < P.c2 - P.k * (s - 1 / 2)

def InBlock (P : BlockParams) (s a : ℝ) : Prop :=
  Lower P s a ∨ Upper P s (a - 1 / 4) ∨ Upper P s (a - 3 / 4)

def HasLocal (P : BlockParams) (s a u : ℝ) : Prop :=
  (Lower P s u ∧ a = u) ∨
  (Upper P s u ∧ ∃ i : ℤ, (i = 0 ∨ i = 1) ∧ a = u + 1 / 4 + (i : ℝ) / 2)

lemma local_inBlock {P : BlockParams} {s a u : ℝ} (h : HasLocal P s a u) : InBlock P s a := by
  rcases h with ⟨hL, rfl⟩ | ⟨hU, i, rfl | rfl, rfl⟩
  · exact Or.inl hL
  · right; left; convert hU using 2; ring
  · right; right; convert hU using 2; ring

lemma block_s_bounds {P : BlockParams} {s a : ℝ} (h : InBlock P s a) : 0 < s ∧ s < 5 / 6 := by
  rcases h with h | h | h
  · exact ⟨h.1, by linarith [h.2.1]⟩
  · exact ⟨by linarith [h.1, P.heps_pos], h.2.1⟩
  · exact ⟨by linarith [h.1, P.heps_pos], h.2.1⟩

lemma local_bounds {P : BlockParams} {s a u : ℝ} (h : HasLocal P s a u) :
    |u| < 1 / 4 ∧ |a| < 1 := by
  rcases h with ⟨hL, rfl⟩ | ⟨hU, i, rfl | rfl, rfl⟩
  · exact ⟨hL.2.2.1, lt_trans hL.2.2.1 (by norm_num)⟩
  · have hu := abs_lt.mp hU.2.2.1
    exact ⟨lt_trans hU.2.2.1 (by norm_num), abs_lt.mpr ⟨by norm_num; linarith, by norm_num; linarith⟩⟩
  · have hu := abs_lt.mp hU.2.2.1
    exact ⟨lt_trans hU.2.2.1 (by norm_num), abs_lt.mpr ⟨by norm_num; linarith, by norm_num; linarith⟩⟩

lemma no_int_between {m : ℤ} {j : ℤ} (h1 : (m : ℝ) < (j : ℝ)) (h2 : (j : ℝ) < (m : ℝ) + 1) :
    False := by
  have hm : m < j := by exact_mod_cast h1
  have hj : j < m + 1 := by exact_mod_cast h2
  omega

lemma no_up_LL {P : BlockParams} {sx sy sz ax ay az cy : ℝ} {j : ℤ}
    (hx : Lower P sx ax) (hz : Lower P sz az) (hy : Upper P sy (ay - cy))
    (hc : cy = 1 / 4 ∨ cy = 3 / 4)
    (hs : 2 * sy = sx + sz + 1)
    (ha : ax + az - 2 * ay = (j : ℝ)) : False := by
  have bx := abs_lt.mp hx.2.2.2
  have bz := abs_lt.mp hz.2.2.2
  have by' := abs_lt.mp hy.2.2.2.2
  have hsum : P.c0 + P.k * sx + (P.c0 + P.k * sz) + 2 * (P.c2 - P.k * (sy - 1 / 2)) = 1 / 2 := by
    have h02 := P.c0_add_c2
    have hks : P.k * (2 * sy) = P.k * (sx + sz + 1) := congrArg (P.k * ·) hs
    linarith
  have h1 : -(1 / 2 : ℝ) < ax + az - 2 * (ay - cy) := by linarith [bx.1, bz.1, by'.2, hsum]
  have h2 : ax + az - 2 * (ay - cy) < (1 / 2 : ℝ) := by linarith [bx.2, bz.2, by'.1, hsum]
  rcases hc with rfl | rfl
  · exact no_int_between (m := -1) (by push_cast; linarith) (by push_cast; linarith)
  · exact no_int_between (m := -2) (by push_cast; linarith) (by push_cast; linarith)

lemma no_up_LH {P : BlockParams} {sx sy sz ax ay az cy cz : ℝ} {j : ℤ}
    (hx : Lower P sx ax) (hz : Upper P sz (az - cz)) (hy : Upper P sy (ay - cy))
    (hc : cy = 1 / 4 ∨ cy = 3 / 4) (hd : cz = 1 / 4 ∨ cz = 3 / 4)
    (hs : 2 * sy = sx + sz + 1)
    (ha : ax + az - 2 * ay = (j : ℝ)) : False := by
  have bx := abs_lt.mp hx.2.2.2
  have bz := abs_lt.mp hz.2.2.2.1
  have by' := abs_lt.mp hy.2.2.2.2
  have hsum : (P.c0 + P.k * sx) + (P.c1 + P.k * (sz - 1 / 2)) + 2 * (P.c2 - P.k * (sy - 1 / 2)) = 1 / 4 := by
    have h02 := P.c0_add_c2
    have h12 := P.c1_add_c2
    have hks : P.k * (2 * sy) = P.k * (sx + sz + 1) := congrArg (P.k * ·) hs
    linarith
  have h1 : -(1 / 4 : ℝ) < ax + (az - cz) - 2 * (ay - cy) := by linarith [bx.1, bz.1, by'.2, hsum]
  have h2 : ax + (az - cz) - 2 * (ay - cy) < (1 / 4 : ℝ) := by linarith [bx.2, bz.2, by'.1, hsum]
  rcases hc with rfl | rfl <;> rcases hd with rfl | rfl
  · exact no_int_between (m := -1) (by push_cast; linarith) (by push_cast; linarith)
  · exact no_int_between (m := 0) (by push_cast; linarith) (by push_cast; linarith)
  · exact no_int_between (m := -2) (by push_cast; linarith) (by push_cast; linarith)
  · exact no_int_between (m := -1) (by push_cast; linarith) (by push_cast; linarith)

lemma no_up_HH {P : BlockParams} {sx sy sz ux uy uz : ℝ}
    (hx : Upper P sx ux) (hz : Upper P sz uz) (hy : Upper P sy uy)
    (hs : 2 * sy = sx + sz + 1) : False := by
  linarith [hx.1, hz.1, hy.2.1, P.heps_pos]

theorem no_upward {P : BlockParams} {sx sy sz ax ay az : ℝ} {j : ℤ}
    (hx : InBlock P sx ax) (hy : InBlock P sy ay) (hz : InBlock P sz az)
    (hs : 2 * sy = sx + sz + 1) (ha : ax + az - 2 * ay = (j : ℝ)) : False := by
  have hxs := (block_s_bounds hx).1
  have hzs := (block_s_bounds hz).1
  rcases hy with hy | hy | hy
  · linarith [hy.2.1]
  · rcases hx with hx | hx | hx <;> rcases hz with hz | hz | hz
    · exact no_up_LL hx hz hy (Or.inl rfl) hs ha
    · exact no_up_LH hx hz hy (Or.inl rfl) (Or.inl rfl) hs ha
    · exact no_up_LH hx hz hy (Or.inl rfl) (Or.inr rfl) hs ha
    · exact no_up_LH hz hx hy (Or.inl rfl) (Or.inl rfl) (by linarith) (by linarith)
    · exact no_up_HH hx hz hy hs
    · exact no_up_HH hx hz hy hs
    · exact no_up_LH hz hx hy (Or.inl rfl) (Or.inr rfl) (by linarith) (by linarith)
    · exact no_up_HH hx hz hy hs
    · exact no_up_HH hx hz hy hs
  · rcases hx with hx | hx | hx <;> rcases hz with hz | hz | hz
    · exact no_up_LL hx hz hy (Or.inr rfl) hs ha
    · exact no_up_LH hx hz hy (Or.inr rfl) (Or.inl rfl) hs ha
    · exact no_up_LH hx hz hy (Or.inr rfl) (Or.inr rfl) hs ha
    · exact no_up_LH hz hx hy (Or.inr rfl) (Or.inl rfl) (by linarith) (by linarith)
    · exact no_up_HH hx hz hy hs
    · exact no_up_HH hx hz hy hs
    · exact no_up_LH hz hx hy (Or.inr rfl) (Or.inr rfl) (by linarith) (by linarith)
    · exact no_up_HH hx hz hy hs
    · exact no_up_HH hx hz hy hs

theorem midpoint_s_le {P : BlockParams} {sx sy sz ax ay az : ℝ} {j k_c : ℤ}
    (hx : InBlock P sx ax) (hy : InBlock P sy ay) (hz : InBlock P sz az)
    (hs : 2 * sy = sx + sz + (k_c : ℝ)) (ha : ax + az - 2 * ay = (j : ℝ)) :
    2 * sy ≤ sx + sz := by
  have hxs := (block_s_bounds hx).1
  have hzs := (block_s_bounds hz).1
  have hys := (block_s_bounds hy).2
  have hk : k_c < 2 := by exact_mod_cast (show (k_c : ℝ) < 2 by linarith)
  by_contra hn
  have hkp : 0 < k_c := by exact_mod_cast (show (0 : ℝ) < (k_c : ℝ) by linarith)
  have he : k_c = 1 := by omega
  subst he
  exact no_upward hx hy hz (by simpa using hs) ha

lemma upper_local_mean {ux uy uz : ℝ} {ix iy iz j : ℤ}
    (hx : |ux| < 1 / 8) (hy : |uy| < 1 / 8) (hz : |uz| < 1 / 8)
    (hix : ix = 0 ∨ ix = 1) (hiz : iz = 0 ∨ iz = 1)
    (ha : (ux + 1 / 4 + (ix : ℝ) / 2) + (uz + 1 / 4 + (iz : ℝ) / 2) -
          2 * (uy + 1 / 4 + (iy : ℝ) / 2) = (j : ℝ)) :
    ix = iz ∧ ux + uz = 2 * uy := by
  have bx := abs_lt.mp hx
  have by' := abs_lt.mp hy
  have bz := abs_lt.mp hz
  have he : ((2 * j - ix - iz + 2 * iy : ℤ) : ℝ) = 2 * (ux + uz - 2 * uy) := by
    push_cast; linarith
  have hlo : (-1 : ℤ) < 2 * j - ix - iz + 2 * iy := by
    exact_mod_cast (show (-1 : ℝ) < ((2 * j - ix - iz + 2 * iy : ℤ) : ℝ) by
      rw [he]; linarith [bx.1, by'.2, bz.1])
  have hhi : 2 * j - ix - iz + 2 * iy < 1 := by
    exact_mod_cast (show ((2 * j - ix - iz + 2 * iy : ℤ) : ℝ) < 1 by
      rw [he]; linarith [bx.2, by'.1, bz.2])
  have hz0 : 2 * j - ix - iz + 2 * iy = 0 := by omega
  have hcast : ((2 * j - ix - iz + 2 * iy : ℤ) : ℝ) = 0 := by exact_mod_cast hz0
  exact ⟨by omega, by linarith⟩

lemma same_band_local_mean {P : BlockParams} {sx sy sz ax ay az ux uy uz : ℝ} {j : ℤ}
    (hx : HasLocal P sx ax ux) (hy : HasLocal P sy ay uy) (hz : HasLocal P sz az uz)
    (hs : 2 * sy = sx + sz) (ha : ax + az - 2 * ay = (j : ℝ))
    (hband : (sx ≤ 1 / 2 ∧ sz ≤ 1 / 2) ∨ (1 / 2 + P.eps ≤ sx ∧ 1 / 2 + P.eps ≤ sz)) :
    ux + uz = 2 * uy ∧ ax - az = ux - uz := by
  rcases hband with ⟨hsx, hsz⟩ | ⟨hsx, hsz⟩
  · have hsy : sy ≤ 1 / 2 := by linarith
    rcases hx with ⟨hxL, hax⟩ | ⟨hxU, _⟩
    · rcases hz with ⟨hzL, haz⟩ | ⟨hzU, _⟩
      · rcases hy with ⟨hyL, hay⟩ | ⟨hyU, _⟩
        · have bx := abs_lt.mp hxL.2.2.1
          have by' := abs_lt.mp hyL.2.2.1
          have bz := abs_lt.mp hzL.2.2.1
          have hj1 : (-1 : ℤ) < j := by exact_mod_cast (show (-1 : ℝ) < j by linarith)
          have hj2 : j < 1 := by exact_mod_cast (show (j : ℝ) < 1 by linarith)
          have hj0 : j = 0 := by omega
          subst hj0; norm_num at ha
          exact ⟨by linarith, by linarith⟩
        · linarith [hyU.1, P.heps_pos]
      · linarith [hzU.1, P.heps_pos]
    · linarith [hxU.1, P.heps_pos]
  · have hsy : 1 / 2 + P.eps ≤ sy := by linarith
    rcases hx with ⟨hxL, _⟩ | ⟨hxU, ix, hix, hax⟩
    · linarith [hxL.2.1, P.heps_pos]
    rcases hz with ⟨hzL, _⟩ | ⟨hzU, iz, hiz, haz⟩
    · linarith [hzL.2.1, P.heps_pos]
    rcases hy with ⟨hyL, _⟩ | ⟨hyU, iy, _, hay⟩
    · linarith [hyL.2.1, P.heps_pos]
    have he := upper_local_mean (iy := iy) (j := j) hxU.2.2.1 hyU.2.2.1 hzU.2.2.1 hix hiz (by linarith)
    have hic : (ix : ℝ) = (iz : ℝ) := by exact_mod_cast he.1
    exact ⟨he.2, by linarith⟩

def potential (P : BlockParams) (s u : ℝ) : ℝ := P.M * s ^ 2 + 2 * u ^ 2

lemma potential_bounds {P : BlockParams} {s a u : ℝ} (h : HasLocal P s a u) :
    0 ≤ potential P s u ∧ potential P s u ≤ P.M + 1 := by
  have hs := block_s_bounds (local_inBlock h)
  have hu := abs_lt.mp (local_bounds h).1
  have hs2 : s ^ 2 ≤ 1 := by nlinarith [hs.1, hs.2]
  have hu2 : u ^ 2 ≤ 1 / 16 := by nlinarith [hu.1, hu.2]
  have hM := P.M_pos
  unfold potential
  constructor <;> nlinarith [sq_nonneg s, sq_nonneg u]

lemma large_s_gap {P : BlockParams} {sx sy sz ax ay az ux uy uz : ℝ}
    (hx : HasLocal P sx ax ux) (hy : HasLocal P sy ay uy) (hz : HasLocal P sz az uz)
    (hcurv : (sx - sz) ^ 2 / 2 ≤ sx ^ 2 + sz ^ 2 - 2 * sy ^ 2)
    (hlarge : P.eps ^ 2 / 2 ≤ sx ^ 2 + sz ^ 2 - 2 * sy ^ 2) :
    (sx - sz) ^ 2 + (ax - az) ^ 2 ≤
      potential P sx ux + potential P sz uz - 2 * potential P sy uy := by
  have bx := abs_lt.mp (local_bounds hx).2
  have bz := abs_lt.mp (local_bounds hz).2
  have by' := abs_lt.mp (local_bounds hy).1
  have ha2 : (ax - az) ^ 2 ≤ 4 := by nlinarith [bx.1, bx.2, bz.1, bz.2]
  have hu2 : uy ^ 2 ≤ 1 / 16 := by nlinarith [by'.1, by'.2]
  have hMsplit : (sx - sz) ^ 2 + 5 ≤ P.M * (sx ^ 2 + sz ^ 2 - 2 * sy ^ 2) := by
    have heps := P.heps_pos
    have he2 : 0 < P.eps ^ 2 := by positivity
    have heps_ne : P.eps ≠ 0 := ne_of_gt heps
    have hM2 : P.M = 20 / P.eps ^ 2 := rfl
    have hMe : P.M * (P.eps ^ 2 / 2) = 10 := by
      rw [hM2]; field_simp; ring
    have hMsub : 2 ≤ P.M / 2 := by
      rw [hM2]
      have h1 : P.eps ^ 2 ≤ (1 / 48 : ℝ) ^ 2 := by nlinarith [P.heps_pos, P.heps_hi]
      rw [le_div_iff₀ (by positivity : (0 : ℝ) < 2)]
      rw [le_div_iff₀ he2]
      nlinarith
    have h1 : (P.M / 2) * (P.eps ^ 2 / 2) = 5 := by linarith
    have h2 : (P.M / 2) * ((sx - sz) ^ 2 / 2) ≤ (P.M / 2) * (sx ^ 2 + sz ^ 2 - 2 * sy ^ 2) :=
      mul_le_mul_of_nonneg_left hcurv (by linarith [P.M_pos])
    have h3 : (P.M / 2) * (P.eps ^ 2 / 2) ≤ (P.M / 2) * (sx ^ 2 + sz ^ 2 - 2 * sy ^ 2) :=
      mul_le_mul_of_nonneg_left hlarge (by linarith [P.M_pos])
    nlinarith [sq_nonneg (sx - sz)]
  unfold potential
  nlinarith [sq_nonneg ux, sq_nonneg uz]

/-- Main geometric estimate: every modular 3-AP in `InBlock P` pays at least
the squared Euclidean endpoint distance in potential curvature. -/
theorem potential_gap {P : BlockParams} {sx sy sz ax ay az ux uy uz : ℝ} {j k_c : ℤ}
    (hx : HasLocal P sx ax ux) (hy : HasLocal P sy ay uy) (hz : HasLocal P sz az uz)
    (hs : 2 * sy = sx + sz + (k_c : ℝ)) (ha : ax + az - 2 * ay = (j : ℝ)) :
    (sx - sz) ^ 2 + (ax - az) ^ 2 ≤
      potential P sx ux + potential P sz uz - 2 * potential P sy uy := by
  have hle := midpoint_s_le (local_inBlock hx) (local_inBlock hy) (local_inBlock hz) hs ha
  have hk : k_c ≤ 0 := by exact_mod_cast (show (k_c : ℝ) ≤ 0 by linarith)
  have hsy := (block_s_bounds (local_inBlock hy)).1
  have hcurv : (sx - sz) ^ 2 / 2 ≤ sx ^ 2 + sz ^ 2 - 2 * sy ^ 2 := by
    nlinarith [sq_nonneg (sx - sz)]
  by_cases hzero : k_c = 0
  · subst hzero; norm_num at hs
    have hband_x : sx ≤ 1 / 2 ∨ 1 / 2 + P.eps ≤ sx := by
      rcases hx with ⟨h, _⟩ | ⟨h, _⟩; exact Or.inl h.2.1; exact Or.inr h.1
    have hband_z : sz ≤ 1 / 2 ∨ 1 / 2 + P.eps ≤ sz := by
      rcases hz with ⟨h, _⟩ | ⟨h, _⟩; exact Or.inl h.2.1; exact Or.inr h.1
    rcases hband_x with hxl | hxh <;> rcases hband_z with hzl | hzh
    · have hm := same_band_local_mean hx hy hz hs ha (Or.inl ⟨hxl, hzl⟩)
      rw [hm.2]; unfold potential
      have hM2 := P.M_ge_two
      rw [show sy = (sx + sz) / 2 by linarith, show uy = (ux + uz) / 2 by linarith [hm.1]]
      nlinarith [sq_nonneg (sx - sz)]
    · apply large_s_gap hx hy hz hcurv
      have hdiff : P.eps ≤ sz - sx := by linarith
      have : P.eps ^ 2 / 2 ≤ (sx - sz) ^ 2 / 2 := by nlinarith [P.heps_pos]
      linarith
    · apply large_s_gap hx hy hz hcurv
      have hdiff : P.eps ≤ sx - sz := by linarith
      have : P.eps ^ 2 / 2 ≤ (sx - sz) ^ 2 / 2 := by nlinarith [P.heps_pos]
      linarith
    · have hm := same_band_local_mean hx hy hz hs ha (Or.inr ⟨hxh, hzh⟩)
      rw [hm.2]; unfold potential
      have hM2 := P.M_ge_two
      rw [show sy = (sx + sz) / 2 by linarith, show uy = (ux + uz) / 2 by linarith [hm.1]]
      nlinarith [sq_nonneg (sx - sz)]
  · have hkm : k_c ≤ -1 := by omega
    have hkm' : (k_c : ℝ) ≤ -1 := by exact_mod_cast hkm
    have hgap1 : 1 / 2 ≤ sx ^ 2 + sz ^ 2 - 2 * sy ^ 2 := by
      nlinarith [sq_nonneg (sx - sz), hsy]
    apply large_s_gap hx hy hz hcurv
    have he2 : P.eps ^ 2 / 2 ≤ 1 / 2 := by nlinarith [P.heps_pos, P.heps_hi]
    linarith

/-! ### Exact Optimal Slope `k* = √6 / 4` and Area Formula -/

def areaFormula (k : ℝ) : ℝ := 1 / 2 - k / 6 - 1 / (16 * k)

lemma optimal_k_bounds : 1 / 2 ≤ Real.sqrt 6 / 4 ∧ Real.sqrt 6 / 4 ≤ 3 / 4 := by
  have h4 : (2 : ℝ) ≤ Real.sqrt 6 := by
    rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
    exact Real.sqrt_le_sqrt (by norm_num)
  have h9 : Real.sqrt 6 ≤ 3 := by
    rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 3)]
    exact Real.sqrt_le_sqrt (by norm_num)
  constructor <;> linarith

lemma areaFormula_optimal :
    areaFormula (Real.sqrt 6 / 4) = 5 / (12 + 2 * Real.sqrt 6) := by
  unfold areaFormula
  have hs6_pos : (0 : ℝ) < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  have hs6_sq : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hden : 12 + 2 * Real.sqrt 6 ≠ 0 := by positivity
  have hs6_ne : Real.sqrt 6 ≠ 0 := ne_of_gt hs6_pos
  field_simp
  nlinarith [hs6_sq]

lemma areaFormula_amgm (k : ℝ) (hk : 0 < k) :
    areaFormula k ≤ areaFormula (Real.sqrt 6 / 4) := by
  unfold areaFormula
  have hs6_pos : (0 : ℝ) < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  have hs6_sq : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hsq : 0 ≤ (4 * k - Real.sqrt 6) ^ 2 := sq_nonneg _
  have h1 : 1 / (2 * Real.sqrt 6) ≤ k / 6 + 1 / (16 * k) := by
    have hden : 0 < 96 * k * Real.sqrt 6 := by positivity
    rw [div_le_iff₀ (by positivity : 0 < 2 * Real.sqrt 6)]
    have hmul : 1 ≤ (k / 6 + 1 / (16 * k)) * (2 * Real.sqrt 6) := by
      rw [show (k / 6 + 1 / (16 * k)) * (2 * Real.sqrt 6) =
          (16 * k ^ 2 + 6) * Real.sqrt 6 / (48 * k) by field_simp; ring]
      rw [le_div_iff₀ (by positivity : (0 : ℝ) < 48 * k)]
      nlinarith [hsq, hs6_sq, hs6_pos]
    linarith
  have heq : Real.sqrt 6 / 4 / 6 + 1 / (16 * (Real.sqrt 6 / 4)) = 1 / (2 * Real.sqrt 6) := by
    field_simp; nlinarith [hs6_sq]
  linarith

/-! ### Section 2: Finite Lattice Block on `(ZMod p)²` and Exact Density Lower Bound -/

section LatticeCounting

open scoped BigOperators

lemma card_int_open_interval {A B : ℤ} {α β : ℝ} (hA : (A : ℝ) ≤ α) (hB : β ≤ (B : ℝ)) :
    β - α - 2 ≤ (((Finset.Ioo A B).filter (fun y : ℤ => α < (y : ℝ) ∧ (y : ℝ) < β)).card : ℝ) := by
  by_cases hgap : β - α ≤ 2
  · have hnn : (0 : ℝ) ≤ (((Finset.Ioo A B).filter (fun y : ℤ => α < (y : ℝ) ∧ (y : ℝ) < β)).card : ℝ) :=
      Nat.cast_nonneg _
    linarith
  push Not at hgap
  let lo : ℤ := ⌊α⌋ + 1
  let hi : ℤ := ⌈β⌉
  have hlo_gt : α < (lo : ℝ) := by
    dsimp [lo]; push_cast; exact Int.lt_floor_add_one α
  have hhi_ge : β ≤ (hi : ℝ) := Int.le_ceil β
  have hhi_lt : (hi : ℝ) < β + 1 := Int.ceil_lt_add_one β
  have hlo_le : (lo : ℝ) ≤ α + 1 := by
    dsimp [lo]; push_cast; linarith [Int.floor_le α]
  have hsub : Finset.Ico lo hi ⊆ (Finset.Ioo A B).filter (fun y : ℤ => α < (y : ℝ) ∧ (y : ℝ) < β) := by
    intro y hy
    rw [Finset.mem_Ico] at hy
    rw [Finset.mem_filter, Finset.mem_Ioo]
    have hy_lo : (lo : ℝ) ≤ (y : ℝ) := by exact_mod_cast hy.1
    have hy_hi : (y : ℝ) < (hi : ℝ) := by exact_mod_cast hy.2
    have hy_gt_α : α < (y : ℝ) := lt_of_lt_of_le hlo_gt hy_lo
    have hy_lt_β : (y : ℝ) < β := by
      by_contra hge; push Not at hge
      have hceil : hi ≤ y := Int.ceil_le.mpr hge
      omega
    have hAy : A < y := by exact_mod_cast lt_of_le_of_lt hA hy_gt_α
    have hyB : y < B := by exact_mod_cast lt_of_lt_of_le hy_lt_β hB
    exact ⟨⟨hAy, hyB⟩, hy_gt_α, hy_lt_β⟩
  have hcard : (Finset.Ico lo hi).card ≤
      ((Finset.Ioo A B).filter (fun y : ℤ => α < (y : ℝ) ∧ (y : ℝ) < β)).card :=
    Finset.card_le_card hsub
  have hlohi : lo ≤ hi := by
    have : (lo : ℝ) ≤ (hi : ℝ) := by linarith
    exact_mod_cast this
  have hcard_eq : ((Finset.Ico lo hi).card : ℝ) = (hi : ℝ) - (lo : ℝ) := by
    rw [Int.card_Ico]
    have hnn : 0 ≤ hi - lo := by omega
    have hcast : ((hi - lo).toNat : ℤ) = hi - lo := Int.toNat_of_nonneg hnn
    have hcastR : (((hi - lo).toNat : ℤ) : ℝ) = ((hi - lo : ℤ) : ℝ) := by exact_mod_cast hcast
    push_cast at hcastR
    exact hcastR
  have hle : ((Finset.Ico lo hi).card : ℝ) ≤
      (((Finset.Ioo A B).filter (fun y : ℤ => α < (y : ℝ) ∧ (y : ℝ) < β)).card : ℝ) := by
    exact_mod_cast hcard
  linarith

lemma sum_Ico_linear (L R : ℕ) (hLR : L ≤ R) (a b : ℝ) :
    ∑ X ∈ Finset.Ico L R, (a + b * (X : ℝ)) =
      ((R : ℝ) - (L : ℝ)) * (a + b * ((L : ℝ) + (R : ℝ) - 1) / 2) := by
  induction R, hLR using Nat.le_induction with
  | base => simp
  | succ m hm ih =>
    rw [Finset.sum_Ico_succ_top hm, ih]
    push_cast
    ring

/-- General Riemann lower bound for summing a linear slice width `2*p*(u + v*(X/p)) - 2`
over `X ∈ Finset.Ico ⌈α*p⌉₊ ⌊β*p⌋₊`. -/
lemma sum_strip_linear (p : ℕ) (hp : 0 < p) {α β u v : ℝ}
    (hα0 : 0 ≤ α) (hαβ : α ≤ β) (hβ1 : β ≤ 1)
    (hbound : ∀ s, α ≤ s → s ≤ β → 0 ≤ u + v * s ∧ u + v * s ≤ 1 / 2)
    (hv : |v| ≤ 1) :
    2 * (p : ℝ) ^ 2 * ((β - α) * (u + v * (α + β) / 2)) - 6 * (p : ℝ) ≤
      ∑ X ∈ Finset.Ico ⌈α * (p : ℝ)⌉₊ ⌊β * (p : ℝ)⌋₊,
        (2 * (p : ℝ) * (u + v * ((X : ℝ) / (p : ℝ))) - 2) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hp_ne : (p : ℝ) ≠ 0 := ne_of_gt hpR
  let L : ℕ := ⌈α * (p : ℝ)⌉₊
  let R : ℕ := ⌊β * (p : ℝ)⌋₊
  have hmid_val := hbound ((α + β) / 2) (by linarith) (by linarith)
  by_cases hLR : L ≤ R
  · have hL_lo : α * (p : ℝ) ≤ (L : ℝ) := Nat.le_ceil _
    have hL_hi : (L : ℝ) < α * (p : ℝ) + 1 := Nat.ceil_lt_add_one (by positivity)
    have hR_hi : (R : ℝ) ≤ β * (p : ℝ) := Nat.floor_le (by nlinarith)
    have hR_lo : β * (p : ℝ) - 1 < (R : ℝ) := by linarith [Nat.lt_floor_add_one (β * (p : ℝ))]
    have hrw : ∀ X : ℕ, 2 * (p : ℝ) * (u + v * ((X : ℝ) / (p : ℝ))) - 2 =
        (2 * (p : ℝ) * u - 2) + (2 * v) * (X : ℝ) := by
      intro X; field_simp; ring
    simp_rw [hrw]
    rw [sum_Ico_linear L R hLR]
    have hRL_lo : (β - α) * (p : ℝ) - 2 ≤ (R : ℝ) - (L : ℝ) := by linarith
    have hRL_hi : (R : ℝ) - (L : ℝ) ≤ (β - α) * (p : ℝ) := by linarith
    have hRL_nn : 0 ≤ (R : ℝ) - (L : ℝ) := by
      have : (L : ℝ) ≤ (R : ℝ) := by exact_mod_cast hLR
      linarith
    have hLR_avg_lo : (α + β) * (p : ℝ) - 2 ≤ (L : ℝ) + (R : ℝ) - 1 := by linarith
    have hLR_avg_hi : (L : ℝ) + (R : ℝ) - 1 ≤ (α + β) * (p : ℝ) := by linarith
    have hv_b := abs_le.mp hv
    have hdiff_v : -2 ≤ v * (((L : ℝ) + (R : ℝ) - 1) - (α + β) * (p : ℝ)) := by
      nlinarith [hv_b.1, hv_b.2]
    have h1 : 2 * (p : ℝ) * (u + v * (α + β) / 2) - 4 ≤
        (2 * (p : ℝ) * u - 2) + 2 * v * ((L : ℝ) + (R : ℝ) - 1) / 2 := by
      linarith
    have h2 : ((R : ℝ) - (L : ℝ)) * (2 * (p : ℝ) * (u + v * (α + β) / 2) - 4) ≤
        ((R : ℝ) - (L : ℝ)) * ((2 * (p : ℝ) * u - 2) + 2 * v * ((L : ℝ) + (R : ℝ) - 1) / 2) :=
      mul_le_mul_of_nonneg_left h1 hRL_nn
    have hβα_le : β - α ≤ 1 := by linarith
    let mid : ℝ := u + v * ((α + β) / 2)
    have hmid_eq : u + v * (α + β) / 2 = mid := by dsimp [mid]; ring
    have hmid_nn : 0 ≤ mid := hmid_val.1
    have hmid_hi : mid ≤ 1 / 2 := hmid_val.2
    have hpm : 0 ≤ 2 * (p : ℝ) * mid := by positivity
    have h3 : ((β - α) * (p : ℝ) - 2) * (2 * (p : ℝ) * mid) ≤ ((R : ℝ) - (L : ℝ)) * (2 * (p : ℝ) * mid) :=
      mul_le_mul_of_nonneg_right hRL_lo hpm
    have h4 : 4 * ((R : ℝ) - (L : ℝ)) ≤ 4 * (p : ℝ) := by nlinarith
    have h5 : 2 * (2 * (p : ℝ) * mid) ≤ 2 * (p : ℝ) := by nlinarith
    have h6 : ((β - α) * (p : ℝ)) * (2 * (p : ℝ) * mid) = 2 * (p : ℝ) ^ 2 * ((β - α) * mid) := by ring
    rw [hmid_eq] at h2 ⊢
    linarith
  · have hL_hi : (L : ℝ) < α * (p : ℝ) + 1 := Nat.ceil_lt_add_one (by positivity)
    have hR_lo : β * (p : ℝ) - 1 < (R : ℝ) := by linarith [Nat.lt_floor_add_one (β * (p : ℝ))]
    have hlt : (R : ℝ) < (L : ℝ) := by exact_mod_cast (Nat.lt_of_not_ge hLR)
    have hgap : (β - α) * (p : ℝ) < 2 := by linarith
    have hEmpty : Finset.Ico L R = ∅ := Finset.Ico_eq_empty (by omega)
    rw [hEmpty, Finset.sum_empty]
    let mid : ℝ := u + v * ((α + β) / 2)
    have hmid_eq : u + v * (α + β) / 2 = mid := by dsimp [mid]; ring
    have h1 : (β - α) * (p : ℝ) * mid ≤ 1 := by
      have hba : 0 ≤ (β - α) * (p : ℝ) := mul_nonneg (by linarith) hpR.le
      nlinarith [hmid_val.1, hmid_val.2]
    have h2 : 2 * (p : ℝ) ^ 2 * ((β - α) * mid) = 2 * (p : ℝ) * ((β - α) * (p : ℝ) * mid) := by ring
    rw [hmid_eq]
    nlinarith

/-! Explicit finite lattice block on `(ZMod p) × (ZMod p)` -/

def lowerSlice (P : BlockParams) (p : ℕ) (X : ℕ) : Finset ℤ :=
  (Finset.Ioo (-(p : ℤ)) (p : ℤ)).filter fun Y =>
    |(Y : ℝ) / (p : ℝ)| < 1 / 4 ∧ |(Y : ℝ) / (p : ℝ)| < P.c0 + P.k * ((X : ℝ) / (p : ℝ))

def upperSlice (P : BlockParams) (p : ℕ) (c : ℝ) (X : ℕ) : Finset ℤ :=
  (Finset.Ioo (0 : ℤ) (p : ℤ)).filter fun Y =>
    |(Y : ℝ) / (p : ℝ) - c| < 1 / 8 ∧
    |(Y : ℝ) / (p : ℝ) - c| < P.c1 + P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) ∧
    |(Y : ℝ) / (p : ℝ) - c| < P.c2 - P.k * ((X : ℝ) / (p : ℝ) - 1 / 2)

def lowerX (p : ℕ) : Finset ℕ :=
  (Finset.range p).filter fun X => 0 < X ∧ (X : ℝ) / (p : ℝ) ≤ 1 / 2

def upperX (P : BlockParams) (p : ℕ) : Finset ℕ :=
  (Finset.range p).filter fun X => 1 / 2 + P.eps ≤ (X : ℝ) / (p : ℝ) ∧ (X : ℝ) / (p : ℝ) < 5 / 6

def lowerBlock (P : BlockParams) (p : ℕ) : Finset (ZMod p × ZMod p) :=
  ((lowerX p).sigma (lowerSlice P p)).image fun q => ((q.1 : ZMod p), (q.2 : ZMod p))

def upperBlock (P : BlockParams) (p : ℕ) (c : ℝ) : Finset (ZMod p × ZMod p) :=
  ((upperX P p).sigma (upperSlice P p c)).image fun q => ((q.1 : ZMod p), (q.2 : ZMod p))

def finiteBlock (P : BlockParams) (p : ℕ) : Finset (ZMod p × ZMod p) :=
  lowerBlock P p ∪ (upperBlock P p (1 / 4) ∪ upperBlock P p (3 / 4))

lemma zmod_int_eq_of_abs_lt {p : ℕ} (hp : 0 < p) {a b : ℤ}
    (hmod : (a : ZMod p) = (b : ZMod p)) (hlt : |(a : ℝ) - (b : ℝ)| < (p : ℝ)) : a = b := by
  have hdvd : (p : ℤ) ∣ a - b := (ZMod.intCast_eq_intCast_iff_dvd_sub b a p).mp hmod.symm
  rcases hdvd with ⟨q, hq⟩
  have hqR : (a : ℝ) - (b : ℝ) = (p : ℝ) * (q : ℝ) := by exact_mod_cast hq
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have habs : |(q : ℝ)| < 1 := by
    rw [hqR, abs_mul, abs_of_pos hpR] at hlt
    nlinarith
  have hq1 : (-1 : ℤ) < q := by exact_mod_cast (abs_lt.mp habs).1
  have hq2 : q < 1 := by exact_mod_cast (abs_lt.mp habs).2
  have hq0 : q = 0 := by omega
  rw [hq0, mul_zero] at hq
  omega

lemma zmod_nat_eq_of_lt {p : ℕ} {a b : ℕ} (ha : a < p) (hb : b < p)
    (hmod : (a : ZMod p) = (b : ZMod p)) : a = b := by
  have h : a % p = b % p := (ZMod.natCast_eq_natCast_iff' a b p).mp hmod
  rwa [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at h

lemma lowerBlock_card (P : BlockParams) (p : ℕ) (hp : 0 < p) :
    (lowerBlock P p).card = ∑ X ∈ lowerX p, (lowerSlice P p X).card := by
  rw [lowerBlock, Finset.card_image_of_injOn, Finset.card_sigma]
  intro q1 hq1 q2 hq2 heq
  simp only [Finset.mem_coe, Finset.mem_sigma, lowerX, lowerSlice, Finset.mem_filter,
    Finset.mem_range, Finset.mem_Ioo] at hq1 hq2
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hX : q1.1 = q2.1 := zmod_nat_eq_of_lt hq1.1.1 hq2.1.1 (congrArg Prod.fst heq)
  have hY1 : |(q1.2 : ℝ)| < (p : ℝ) / 4 := by
    have := hq1.2.2.1; rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR] at this; linarith
  have hY2 : |(q2.2 : ℝ)| < (p : ℝ) / 4 := by
    have := hq2.2.2.1; rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR] at this; linarith
  have hdiff : |(q1.2 : ℝ) - (q2.2 : ℝ)| < (p : ℝ) := by
    have := abs_lt.mp hY1; have := abs_lt.mp hY2; rw [abs_lt]; constructor <;> linarith
  have hY : q1.2 = q2.2 := zmod_int_eq_of_abs_lt hp (congrArg Prod.snd heq) hdiff
  exact Sigma.ext hX (heq_of_eq hY)

lemma upperBlock_card (P : BlockParams) (p : ℕ) (hp : 0 < p) (c : ℝ) :
    (upperBlock P p c).card = ∑ X ∈ upperX P p, (upperSlice P p c X).card := by
  rw [upperBlock, Finset.card_image_of_injOn, Finset.card_sigma]
  intro q1 hq1 q2 hq2 heq
  simp only [Finset.mem_coe, Finset.mem_sigma, upperX, upperSlice, Finset.mem_filter,
    Finset.mem_range, Finset.mem_Ioo] at hq1 hq2
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hX : q1.1 = q2.1 := zmod_nat_eq_of_lt hq1.1.1 hq2.1.1 (congrArg Prod.fst heq)
  have hY1 : |(q1.2 : ℝ) - c * (p : ℝ)| < (p : ℝ) / 8 := by
    have := hq1.2.2.1
    rw [show (q1.2 : ℝ) / (p : ℝ) - c = ((q1.2 : ℝ) - c * (p : ℝ)) / (p : ℝ) by field_simp] at this
    rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR] at this; linarith
  have hY2 : |(q2.2 : ℝ) - c * (p : ℝ)| < (p : ℝ) / 8 := by
    have := hq2.2.2.1
    rw [show (q2.2 : ℝ) / (p : ℝ) - c = ((q2.2 : ℝ) - c * (p : ℝ)) / (p : ℝ) by field_simp] at this
    rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR] at this; linarith
  have hdiff : |(q1.2 : ℝ) - (q2.2 : ℝ)| < (p : ℝ) := by
    have := abs_lt.mp hY1; have := abs_lt.mp hY2; rw [abs_lt]; constructor <;> linarith
  have hY : q1.2 = q2.2 := zmod_int_eq_of_abs_lt hp (congrArg Prod.snd heq) hdiff
  exact Sigma.ext hX (heq_of_eq hY)

lemma finiteBlock_card_eq (P : BlockParams) (p : ℕ) (hp : 0 < p) :
    (finiteBlock P p).card =
      (lowerBlock P p).card + (upperBlock P p (1 / 4)).card + (upperBlock P p (3 / 4)).card := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hdisj_u : Disjoint (upperBlock P p (1 / 4)) (upperBlock P p (3 / 4)) := by
    rw [Finset.disjoint_left]
    intro v hv1 hv2
    simp only [upperBlock, Finset.mem_image, Finset.mem_sigma, upperX, upperSlice,
      Finset.mem_filter, Finset.mem_range, Finset.mem_Ioo] at hv1 hv2
    rcases hv1 with ⟨q1, hq1, rfl⟩
    rcases hv2 with ⟨q2, hq2, heq⟩
    have hY1 := abs_lt.mp hq1.2.2.1
    have hY2 := abs_lt.mp hq2.2.2.1
    have hlt1 : (0 : ℝ) < (q1.2 : ℝ) / (p : ℝ) ∧ (q1.2 : ℝ) / (p : ℝ) < 1 / 2 := by
      constructor <;> linarith
    have hlt2 : (1 / 2 : ℝ) < (q2.2 : ℝ) / (p : ℝ) ∧ (q2.2 : ℝ) / (p : ℝ) < 1 := by
      constructor <;> linarith
    have hdiff : |(q2.2 : ℝ) - (q1.2 : ℝ)| < (p : ℝ) := by
      rw [abs_lt]
      have h1 : (0 : ℝ) < (q1.2 : ℝ) := (div_pos_iff_of_pos_right hpR).mp hlt1.1
      have h2 : (q1.2 : ℝ) < (p : ℝ) / 2 := by
        have := (div_lt_iff₀ hpR).mp hlt1.2; linarith
      have h3 : (p : ℝ) / 2 < (q2.2 : ℝ) := by
        have := (lt_div_iff₀ hpR).mp hlt2.1; linarith
      have h4 : (q2.2 : ℝ) < (p : ℝ) := by
        have := (div_lt_iff₀ hpR).mp hlt2.2; linarith
      constructor <;> linarith
    have hY : q2.2 = q1.2 := zmod_int_eq_of_abs_lt hp (congrArg Prod.snd heq) hdiff
    rw [hY] at hlt2
    linarith
  have hdisj_lu : Disjoint (lowerBlock P p) (upperBlock P p (1 / 4) ∪ upperBlock P p (3 / 4)) := by
    rw [Finset.disjoint_left]
    intro v hvL hvU
    simp only [lowerBlock, upperBlock, Finset.mem_union, Finset.mem_image, Finset.mem_sigma,
      lowerX, upperX, Finset.mem_filter, Finset.mem_range] at hvL hvU
    rcases hvL with ⟨q1, hq1, rfl⟩
    rcases hvU with ⟨q2, hq2, heq⟩ | ⟨q2, hq2, heq⟩
    · have hX : q2.1 = q1.1 := zmod_nat_eq_of_lt hq2.1.1 hq1.1.1 (congrArg Prod.fst heq)
      rw [hX] at hq2
      linarith [hq1.1.2.2, hq2.1.2.1, P.heps_pos]
    · have hX : q2.1 = q1.1 := zmod_nat_eq_of_lt hq2.1.1 hq1.1.1 (congrArg Prod.fst heq)
      rw [hX] at hq2
      linarith [hq1.1.2.2, hq2.1.2.1, P.heps_pos]
  rw [finiteBlock, Finset.card_union_of_disjoint hdisj_lu, Finset.card_union_of_disjoint hdisj_u]
  ring

/-- Every point in `finiteBlock P p` admits integer lifts `(X, Y)` and local coordinate `u`
satisfying `HasLocal P (X / p) (Y / p) u`. -/
lemma finiteBlock_lift_functions (P : BlockParams) (p : ℕ) (hp : 0 < p) :
    ∃ (X : ZMod p × ZMod p → ℕ) (Y : ZMod p × ZMod p → ℤ) (U : ZMod p × ZMod p → ℝ),
      ∀ v ∈ finiteBlock P p,
        ((X v : ZMod p) = v.1) ∧ ((Y v : ZMod p) = v.2) ∧
        HasLocal P ((X v : ℝ) / (p : ℝ)) ((Y v : ℝ) / (p : ℝ)) (U v) := by
  classical
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hpoint : ∀ v ∈ finiteBlock P p,
      ∃ (x : ℕ) (y : ℤ) (u : ℝ),
        ((x : ZMod p) = v.1) ∧ ((y : ZMod p) = v.2) ∧
        HasLocal P ((x : ℝ) / (p : ℝ)) ((y : ℝ) / (p : ℝ)) u := by
    intro v hv
    simp only [finiteBlock, lowerBlock, upperBlock, Finset.mem_union, Finset.mem_image,
      Finset.mem_sigma, lowerX, lowerSlice, upperX, upperSlice, Finset.mem_filter,
      Finset.mem_range, Finset.mem_Ioo] at hv
    rcases hv with ⟨⟨x, y⟩, ⟨⟨_, hxpos, hxle⟩, ⟨_, hy1, hy2⟩⟩, rfl⟩ |
      ⟨⟨x, y⟩, ⟨⟨_, hxlo, hxhi⟩, ⟨_, hy1, hy2, hy3⟩⟩, rfl⟩ |
      ⟨⟨x, y⟩, ⟨⟨_, hxlo, hxhi⟩, ⟨_, hy1, hy2, hy3⟩⟩, rfl⟩
    · refine ⟨x, y, (y : ℝ) / (p : ℝ), rfl, rfl, Or.inl ⟨?_, rfl⟩⟩
      have hxR : (0 : ℝ) < x := by exact_mod_cast hxpos
      exact ⟨div_pos hxR hpR, hxle, hy1, hy2⟩
    · refine ⟨x, y, (y : ℝ) / (p : ℝ) - 1 / 4, rfl, rfl, Or.inr ⟨⟨hxlo, hxhi, hy1, hy2, hy3⟩, 0, Or.inl rfl, ?_⟩⟩
      ring
    · refine ⟨x, y, (y : ℝ) / (p : ℝ) - 3 / 4, rfl, rfl, Or.inr ⟨⟨hxlo, hxhi, hy1, hy2, hy3⟩, 1, Or.inr rfl, ?_⟩⟩
      ring
  refine ⟨fun v => if h : v ∈ finiteBlock P p then (hpoint v h).choose else 0,
          fun v => if h : v ∈ finiteBlock P p then (hpoint v h).choose_spec.choose else 0,
          fun v => if h : v ∈ finiteBlock P p then (hpoint v h).choose_spec.choose_spec.choose else 0,
          ?_⟩
  intro v hv
  simp only [dif_pos hv]
  exact (hpoint v hv).choose_spec.choose_spec.choose_spec

lemma lowerSlice_card_ge (P : BlockParams) (p : ℕ) (hp : 0 < p) (X : ℕ) (w : ℝ)
    (_hw_nn : 0 ≤ w) (hw1 : w ≤ 1 / 4) (hw2 : w ≤ P.c0 + P.k * ((X : ℝ) / (p : ℝ))) :
    2 * (p : ℝ) * w - 2 ≤ ((lowerSlice P p X).card : ℝ) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hsub : (Finset.Ioo (-(p : ℤ)) (p : ℤ)).filter (fun y : ℤ => -(w * (p : ℝ)) < (y : ℝ) ∧ (y : ℝ) < w * (p : ℝ))
      ⊆ lowerSlice P p X := by
    intro y hy
    simp only [lowerSlice, Finset.mem_filter, Finset.mem_Ioo] at hy ⊢
    refine ⟨hy.1, ?_, ?_⟩
    · rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR, abs_lt]
      constructor <;> nlinarith
    · rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR, abs_lt]
      constructor <;> nlinarith
  have h1 := card_int_open_interval (A := -(p : ℤ)) (B := (p : ℤ)) (α := -(w * (p : ℝ))) (β := w * (p : ℝ))
    (by push_cast; nlinarith) (by push_cast; nlinarith)
  have h2 : (((Finset.Ioo (-(p : ℤ)) (p : ℤ)).filter (fun y : ℤ => -(w * (p : ℝ)) < (y : ℝ) ∧ (y : ℝ) < w * (p : ℝ))).card : ℝ)
      ≤ ((lowerSlice P p X).card : ℝ) := by exact_mod_cast Finset.card_le_card hsub
  linarith

lemma upperSlice_card_ge (P : BlockParams) (p : ℕ) (hp : 0 < p) (c : ℝ) (hc1 : 1 / 8 ≤ c) (hc2 : c ≤ 7 / 8)
    (X : ℕ) (w : ℝ) (_hw_nn : 0 ≤ w) (hw1 : w ≤ 1 / 8)
    (hw2 : w ≤ P.c1 + P.k * ((X : ℝ) / (p : ℝ) - 1 / 2))
    (hw3 : w ≤ P.c2 - P.k * ((X : ℝ) / (p : ℝ) - 1 / 2)) :
    2 * (p : ℝ) * w - 2 ≤ ((upperSlice P p c X).card : ℝ) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hsub : (Finset.Ioo (0 : ℤ) (p : ℤ)).filter
        (fun y : ℤ => (c - w) * (p : ℝ) < (y : ℝ) ∧ (y : ℝ) < (c + w) * (p : ℝ))
      ⊆ upperSlice P p c X := by
    intro y hy
    simp only [upperSlice, Finset.mem_filter, Finset.mem_Ioo] at hy ⊢
    have hdiv : |(y : ℝ) / (p : ℝ) - c| < w := by
      rw [show (y : ℝ) / (p : ℝ) - c = ((y : ℝ) - c * (p : ℝ)) / (p : ℝ) by field_simp]
      rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR, abs_lt]
      constructor <;> linarith [hy.2.1, hy.2.2]
    exact ⟨hy.1, lt_of_lt_of_le hdiv hw1, lt_of_lt_of_le hdiv hw2, lt_of_lt_of_le hdiv hw3⟩
  have h1 := card_int_open_interval (A := 0) (B := (p : ℤ)) (α := (c - w) * (p : ℝ)) (β := (c + w) * (p : ℝ))
    (by push_cast; nlinarith) (by push_cast; nlinarith)
  have h2 : (((Finset.Ioo (0 : ℤ) (p : ℤ)).filter
        (fun y : ℤ => (c - w) * (p : ℝ) < (y : ℝ) ∧ (y : ℝ) < (c + w) * (p : ℝ))).card : ℝ)
      ≤ ((upperSlice P p c X).card : ℝ) := by exact_mod_cast Finset.card_le_card hsub
  linarith

lemma lowerBlock_density (P : BlockParams) (p : ℕ) (hp : 0 < p) (hp_ge : (48 : ℝ) ≤ (p : ℝ)) :
    (1 / 4 - P.k / 9) * (p : ℝ) ^ 2 - 13 * (p : ℝ) ≤ ((lowerBlock P p).card : ℝ) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hk_lo := P.hk_lo
  have hk_hi := P.hk_hi
  have hk_pos := P.k_pos
  let α1 : ℝ := 1 / (p : ℝ)
  have hα1_pos : 0 < α1 := by dsimp [α1]; positivity
  have hα1_le : α1 ≤ 1 / 48 := by dsimp [α1]; rw [div_le_iff₀ hpR]; linarith
  let I1 := Finset.Ico ⌈α1 * (p : ℝ)⌉₊ ⌊(1 / 3 : ℝ) * (p : ℝ)⌋₊
  let I2 := Finset.Ico ⌈(1 / 3 : ℝ) * (p : ℝ)⌉₊ ⌊(1 / 2 : ℝ) * (p : ℝ)⌋₊
  have hI1_sub : I1 ⊆ lowerX p := by
    intro X hX; rw [Finset.mem_Ico] at hX
    rw [lowerX, Finset.mem_filter, Finset.mem_range]
    have hα1p : α1 * (p : ℝ) = 1 := by dsimp [α1]; field_simp
    have hX1 : 1 ≤ X := by
      have : 1 ≤ ⌈α1 * (p : ℝ)⌉₊ := by rw [hα1p]; norm_num
      omega
    have hXhi : (X : ℝ) < (1 / 3 : ℝ) * (p : ℝ) :=
      lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le (by positivity))
    have hXp : X < p := by exact_mod_cast (show (X : ℝ) < p by linarith)
    have hXhalf : (X : ℝ) / (p : ℝ) ≤ 1 / 2 := by rw [div_le_iff₀ hpR]; linarith
    exact ⟨hXp, by omega, hXhalf⟩
  have hI2_sub : I2 ⊆ lowerX p := by
    intro X hX; rw [Finset.mem_Ico] at hX
    rw [lowerX, Finset.mem_filter, Finset.mem_range]
    have hXlo : (1 / 3 : ℝ) * (p : ℝ) ≤ (X : ℝ) := le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
    have hXhi : (X : ℝ) < (1 / 2 : ℝ) * (p : ℝ) :=
      lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le (by positivity))
    have hXp : X < p := by exact_mod_cast (show (X : ℝ) < p by linarith)
    have hXpos : 0 < X := by exact_mod_cast (show (0 : ℝ) < X by linarith)
    have hXhalf : (X : ℝ) / (p : ℝ) ≤ 1 / 2 := by rw [div_le_iff₀ hpR]; linarith
    exact ⟨hXp, hXpos, hXhalf⟩
  have hI12_disj : Disjoint I1 I2 := by
    rw [Finset.disjoint_left]; intro X h1 h2; rw [Finset.mem_Ico] at h1 h2
    have hlt : (X : ℝ) < (1 / 3 : ℝ) * (p : ℝ) := lt_of_lt_of_le (by exact_mod_cast h1.2) (Nat.floor_le (by positivity))
    have hge : (1 / 3 : ℝ) * (p : ℝ) ≤ (X : ℝ) := le_trans (Nat.le_ceil _) (by exact_mod_cast h2.1)
    linarith
  have hS1 : 2 * (p : ℝ) ^ 2 * ((1 / 3 - α1) * (P.c0 + P.k * (α1 + 1 / 3) / 2)) - 6 * (p : ℝ) ≤
      ∑ X ∈ I1, ((lowerSlice P p X).card : ℝ) := by
    have hlin := sum_strip_linear p hp (α := α1) (β := 1 / 3) (u := P.c0) (v := P.k)
      hα1_pos.le (by linarith) (by norm_num)
      (fun s hs1 hs2 => by unfold BlockParams.c0; constructor <;> nlinarith)
      (by rw [abs_le]; constructor <;> linarith)
    refine le_trans hlin (Finset.sum_le_sum fun X hX => ?_)
    rw [Finset.mem_Ico] at hX
    have hXhi : (X : ℝ) / (p : ℝ) < 1 / 3 := by
      rw [div_lt_iff₀ hpR]
      exact lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le (by positivity))
    have hXnn : (0 : ℝ) ≤ (X : ℝ) / (p : ℝ) := div_nonneg (Nat.cast_nonneg _) hpR.le
    apply lowerSlice_card_ge P p hp X _ (by unfold BlockParams.c0; nlinarith)
      (by unfold BlockParams.c0; nlinarith) le_rfl
  have hS2 : 2 * (p : ℝ) ^ 2 * ((1 / 2 - 1 / 3) * (1 / 4 : ℝ)) - 6 * (p : ℝ) ≤
      ∑ X ∈ I2, ((lowerSlice P p X).card : ℝ) := by
    have hlin := sum_strip_linear p hp (α := 1 / 3) (β := 1 / 2) (u := 1 / 4) (v := 0)
      (by norm_num) (by norm_num) (by norm_num) (fun _ _ _ => by norm_num) (by norm_num)
    simp only [zero_mul, zero_div, add_zero] at hlin
    refine le_trans hlin (Finset.sum_le_sum fun X hX => ?_)
    rw [Finset.mem_Ico] at hX
    have hXlo : (1 / 3 : ℝ) ≤ (X : ℝ) / (p : ℝ) := by
      rw [le_div_iff₀ hpR]; exact le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
    apply lowerSlice_card_ge P p hp X (1 / 4) (by norm_num) le_rfl (by unfold BlockParams.c0; nlinarith)
  have hsum_sub : ∑ X ∈ I1, ((lowerSlice P p X).card : ℝ) + ∑ X ∈ I2, ((lowerSlice P p X).card : ℝ) ≤
      ((lowerBlock P p).card : ℝ) := by
    rw [lowerBlock_card P p hp]
    have hcast : ((∑ X ∈ lowerX p, (lowerSlice P p X).card : ℕ) : ℝ) =
        ∑ X ∈ lowerX p, ((lowerSlice P p X).card : ℝ) := by push_cast; rfl
    rw [hcast, ← Finset.sum_union hI12_disj]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.union_subset hI1_sub hI2_sub) (fun _ _ _ => Nat.cast_nonneg _)
  have hLower_alg :
      (1 / 4 - P.k / 9) - α1 ≤
        2 * ((1 / 3 - α1) * (P.c0 + P.k * (α1 + 1 / 3) / 2)) + 2 * ((1 / 2 - 1 / 3) * (1 / 4 : ℝ)) := by
    unfold BlockParams.c0
    nlinarith [sq_nonneg α1]
  have hm := mul_le_mul_of_nonneg_left hLower_alg (sq_nonneg (p : ℝ))
  have hcancel : (p : ℝ) ^ 2 * α1 = (p : ℝ) := by dsimp [α1]; field_simp
  linarith

lemma upperBlock_area_alg (P : BlockParams) :
    let t1 : ℝ := (1 / 8 - P.c1) / P.k
    let t2 : ℝ := (P.c2 - 1 / 8) / P.k
    let β3 : ℝ := max (1 / 2 + P.eps) (1 / 2 + t1)
    (1 / 2) * (1 / 4 - P.k / 18 - 1 / (16 * P.k) - P.eps / 2) ≤
      2 * ((β3 - (1 / 2 + P.eps)) * ((P.c1 - P.k / 2) + P.k * ((1 / 2 + P.eps) + β3) / 2)) +
      2 * ((1 / 2 + t2 - β3) * (1 / 8 : ℝ)) +
      2 * ((5 / 6 - (1 / 2 + t2)) * ((P.c2 + P.k / 2) + (-P.k) * ((1 / 2 + t2) + 5 / 6) / 2)) := by
  intro t1 t2 β3
  have hk_pos := P.k_pos
  have heps := P.heps_pos
  have hk_hi := P.hk_hi
  have hkt1 : P.k * t1 = 1 / 8 - P.c1 := by dsimp [t1]; field_simp
  have ht1_nn : 0 ≤ t1 := by dsimp [t1, BlockParams.c1]; exact div_nonneg (by linarith) hk_pos.le
  have hunclipped :
      2 * (t1 * (P.c1 + P.k * t1 / 2)) + 2 * ((t2 - t1) * (1 / 8 : ℝ)) +
      2 * ((1 / 3 - t2) * (P.c2 - P.k * (t2 + 1 / 3) / 2)) =
      (1 / 2) * (1 / 4 - P.k / 18 - 1 / (16 * P.k)) := by
    dsimp [t1, t2, BlockParams.c1, BlockParams.c2]
    have hk_ne : P.k ≠ 0 := ne_of_gt hk_pos
    field_simp; ring
  have h3_eq :
      2 * ((5 / 6 - (1 / 2 + t2)) * ((P.c2 + P.k / 2) + (-P.k) * ((1 / 2 + t2) + 5 / 6) / 2)) =
      2 * ((1 / 3 - t2) * (P.c2 - P.k * (t2 + 1 / 3) / 2)) := by ring
  rcases max_choice (1 / 2 + P.eps) (1 / 2 + t1) with hβ | hβ
  · have hβ_eq : β3 = 1 / 2 + P.eps := hβ
    rw [hβ_eq]
    have ht1_le_eps : t1 ≤ P.eps := by
      have := le_max_right (1 / 2 + P.eps) (1 / 2 + t1); linarith
    have h_c1 : P.c1 + P.k * t1 / 2 ≤ 1 / 8 := by linarith [hkt1, mul_nonneg hk_pos.le ht1_nn]
    have hm1 : t1 * (P.c1 + P.k * t1 / 2) ≤ t1 * (1 / 8) := mul_le_mul_of_nonneg_left h_c1 ht1_nn
    linarith [hunclipped, h3_eq]
  · have hβ_eq : β3 = 1 / 2 + t1 := hβ
    rw [hβ_eq]
    have heps_le_t1 : P.eps ≤ t1 := by
      have := le_max_left (1 / 2 + P.eps) (1 / 2 + t1); linarith
    have hm_eps : P.k * P.eps ≤ P.k * t1 := mul_le_mul_of_nonneg_left heps_le_t1 hk_pos.le
    have h_c1 : P.c1 + P.k * P.eps / 2 ≤ 1 / 8 := by linarith [hkt1, mul_nonneg hk_pos.le heps.le]
    have hm1 : P.eps * (P.c1 + P.k * P.eps / 2) ≤ P.eps * (1 / 8) := mul_le_mul_of_nonneg_left h_c1 heps.le
    have hdiff :
        2 * ((1 / 2 + t1 - (1 / 2 + P.eps)) * ((P.c1 - P.k / 2) + P.k * ((1 / 2 + P.eps) + (1 / 2 + t1)) / 2)) =
        2 * (t1 * (P.c1 + P.k * t1 / 2)) - 2 * (P.eps * (P.c1 + P.k * P.eps / 2)) := by ring
    linarith [hunclipped, h3_eq, hdiff]

lemma upperBlock_J1_bound (P : BlockParams) (p : ℕ) (hp : 0 < p) (c : ℝ) (hc1 : 1 / 8 ≤ c) (hc2 : c ≤ 7 / 8) :
    let t1 : ℝ := (1 / 8 - P.c1) / P.k
    let β3 : ℝ := max (1 / 2 + P.eps) (1 / 2 + t1)
    2 * (p : ℝ) ^ 2 * ((β3 - (1 / 2 + P.eps)) * ((P.c1 - P.k / 2) + P.k * ((1 / 2 + P.eps) + β3) / 2)) - 6 * (p : ℝ) ≤
      ∑ X ∈ Finset.Ico ⌈(1 / 2 + P.eps) * (p : ℝ)⌉₊ ⌊β3 * (p : ℝ)⌋₊, ((upperSlice P p c X).card : ℝ) := by
  intro t1 β3
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have heps := P.heps_pos; have hk_lo := P.hk_lo; have hk_hi := P.hk_hi; have hk_pos := P.k_pos
  have hkt1 : P.k * t1 = 1 / 8 - P.c1 := by dsimp [t1]; field_simp
  let t2 : ℝ := (P.c2 - 1 / 8) / P.k
  have hkt2 : P.k * t2 = P.c2 - 1 / 8 := by dsimp [t2]; field_simp
  have ht1_le_t2 : t1 ≤ t2 := by
    dsimp [t1, t2, BlockParams.c1, BlockParams.c2]; rw [div_le_div_iff_of_pos_right hk_pos]; linarith
  have ht2_le : t2 ≤ 1 / 3 := by dsimp [t2, BlockParams.c2]; rw [div_le_iff₀ hk_pos]; linarith
  have ht2_gt_eps : P.eps ≤ t2 := by
    have : 1 / 12 ≤ t2 := by dsimp [t2, BlockParams.c2]; rw [le_div_iff₀ hk_pos]; linarith
    linarith [P.heps_hi]
  have hβ3_lo : 1 / 2 + P.eps ≤ β3 := le_max_left _ _
  have hβ3_le : β3 ≤ 1 / 2 + t2 := max_le (by linarith) (by linarith)
  have hβ3p_nn : 0 ≤ β3 * (p : ℝ) := mul_nonneg (by linarith) hpR.le
  by_cases hcase : 1 / 2 + P.eps = β3
  · have hzero : β3 - (1 / 2 + P.eps) = 0 := by linarith
    rw [hzero]; simp only [zero_mul, mul_zero, zero_sub]
    have hnn : (0 : ℝ) ≤ ∑ X ∈ Finset.Ico ⌈(1 / 2 + P.eps) * (p : ℝ)⌉₊ ⌊β3 * (p : ℝ)⌋₊,
        ((upperSlice P p c X).card : ℝ) := Finset.sum_nonneg fun _ _ => Nat.cast_nonneg _
    linarith
  · have hβ3_eq : β3 = 1 / 2 + t1 := by
      rcases max_choice (1 / 2 + P.eps) (1 / 2 + t1) with h | h
      · exact absurd h.symm hcase
      · exact h
    have hlin := sum_strip_linear p hp (α := 1 / 2 + P.eps) (β := β3) (u := P.c1 - P.k / 2) (v := P.k)
      (by linarith) hβ3_lo (by linarith)
      (fun s hs1 hs2 => by
        rw [hβ3_eq] at hs2
        have h1 : 0 ≤ P.k * (s - 1 / 2) := mul_nonneg hk_pos.le (by linarith)
        have h2 : P.k * (s - 1 / 2) ≤ P.k * t1 := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
        have hc1_nn : 0 ≤ P.c1 := by unfold BlockParams.c1; linarith
        constructor <;> linarith)
      (by rw [abs_le]; constructor <;> linarith)
    refine le_trans hlin (Finset.sum_le_sum fun X hX => ?_)
    rw [Finset.mem_Ico] at hX
    have hXlo : 1 / 2 + P.eps ≤ (X : ℝ) / (p : ℝ) := by
      rw [le_div_iff₀ hpR]; exact le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
    have hXhi : (X : ℝ) / (p : ℝ) < 1 / 2 + t1 := by
      rw [← hβ3_eq, div_lt_iff₀ hpR]
      exact lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le hβ3p_nn)
    have hm1 : 0 ≤ P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) := mul_nonneg hk_pos.le (by linarith)
    have hm2 : P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) ≤ P.k * t1 := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
    have hm3 : P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) ≤ P.k * t2 := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
    have hc1_nn : 0 ≤ P.c1 := by unfold BlockParams.c1; linarith
    apply upperSlice_card_ge P p hp c hc1 hc2 X ((P.c1 - P.k / 2) + P.k * ((X : ℝ) / (p : ℝ)))
      (by linarith) (by linarith) (by linarith) (by linarith)

lemma upperBlock_J2_bound (P : BlockParams) (p : ℕ) (hp : 0 < p) (c : ℝ) (hc1 : 1 / 8 ≤ c) (hc2 : c ≤ 7 / 8) :
    let t1 : ℝ := (1 / 8 - P.c1) / P.k
    let t2 : ℝ := (P.c2 - 1 / 8) / P.k
    let β3 : ℝ := max (1 / 2 + P.eps) (1 / 2 + t1)
    2 * (p : ℝ) ^ 2 * ((1 / 2 + t2 - β3) * (1 / 8 : ℝ)) - 6 * (p : ℝ) ≤
      ∑ X ∈ Finset.Ico ⌈β3 * (p : ℝ)⌉₊ ⌊(1 / 2 + t2) * (p : ℝ)⌋₊, ((upperSlice P p c X).card : ℝ) := by
  intro t1 t2 β3
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have heps := P.heps_pos; have hk_lo := P.hk_lo; have hk_hi := P.hk_hi; have hk_pos := P.k_pos
  have hkt1 : P.k * t1 = 1 / 8 - P.c1 := by dsimp [t1]; field_simp
  have hkt2 : P.k * t2 = P.c2 - 1 / 8 := by dsimp [t2]; field_simp
  have ht1_le_t2 : t1 ≤ t2 := by
    dsimp [t1, t2, BlockParams.c1, BlockParams.c2]; rw [div_le_div_iff_of_pos_right hk_pos]; linarith
  have ht2_le : t2 ≤ 1 / 3 := by dsimp [t2, BlockParams.c2]; rw [div_le_iff₀ hk_pos]; linarith
  have ht2_gt_eps : P.eps ≤ t2 := by
    have : 1 / 12 ≤ t2 := by dsimp [t2, BlockParams.c2]; rw [le_div_iff₀ hk_pos]; linarith
    linarith [P.heps_hi]
  have hβ3_lo : 1 / 2 + P.eps ≤ β3 := le_max_left _ _
  have hβ3_t1 : 1 / 2 + t1 ≤ β3 := le_max_right _ _
  have hβ3_le : β3 ≤ 1 / 2 + t2 := max_le (by linarith) (by linarith)
  have ht2p_nn : 0 ≤ (1 / 2 + t2) * (p : ℝ) := mul_nonneg (by linarith) hpR.le
  have hlin := sum_strip_linear p hp (α := β3) (β := 1 / 2 + t2) (u := 1 / 8) (v := 0)
    (by linarith) hβ3_le (by linarith) (fun _ _ _ => by norm_num) (by norm_num)
  simp only [zero_mul, zero_div, add_zero] at hlin
  refine le_trans hlin (Finset.sum_le_sum fun X hX => ?_)
  rw [Finset.mem_Ico] at hX
  have hXlo : 1 / 2 + t1 ≤ (X : ℝ) / (p : ℝ) := by
    have : β3 ≤ (X : ℝ) / (p : ℝ) := by
      rw [le_div_iff₀ hpR]; exact le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
    linarith
  have hXhi : (X : ℝ) / (p : ℝ) < 1 / 2 + t2 := by
    rw [div_lt_iff₀ hpR]; exact lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le ht2p_nn)
  have hm1 : P.k * t1 ≤ P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
  have hm2 : P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) ≤ P.k * t2 := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
  apply upperSlice_card_ge P p hp c hc1 hc2 X (1 / 8) (by norm_num) le_rfl (by linarith) (by linarith)

lemma upperBlock_J3_bound (P : BlockParams) (p : ℕ) (hp : 0 < p) (c : ℝ) (hc1 : 1 / 8 ≤ c) (hc2 : c ≤ 7 / 8) :
    let t2 : ℝ := (P.c2 - 1 / 8) / P.k
    2 * (p : ℝ) ^ 2 * ((5 / 6 - (1 / 2 + t2)) * ((P.c2 + P.k / 2) + (-P.k) * ((1 / 2 + t2) + 5 / 6) / 2)) - 6 * (p : ℝ) ≤
      ∑ X ∈ Finset.Ico ⌈(1 / 2 + t2) * (p : ℝ)⌉₊ ⌊(5 / 6 : ℝ) * (p : ℝ)⌋₊, ((upperSlice P p c X).card : ℝ) := by
  intro t2
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hk_lo := P.hk_lo; have hk_hi := P.hk_hi; have hk_pos := P.k_pos
  let t1 : ℝ := (1 / 8 - P.c1) / P.k
  have hkt1 : P.k * t1 = 1 / 8 - P.c1 := by dsimp [t1]; field_simp
  have hkt2 : P.k * t2 = P.c2 - 1 / 8 := by dsimp [t2]; field_simp
  have ht1_le_t2 : t1 ≤ t2 := by
    dsimp [t1, t2, BlockParams.c1, BlockParams.c2]; rw [div_le_div_iff_of_pos_right hk_pos]; linarith
  have ht2_le : t2 ≤ 1 / 3 := by dsimp [t2, BlockParams.c2]; rw [div_le_iff₀ hk_pos]; linarith
  have ht2_nn : 0 ≤ t2 := by dsimp [t2, BlockParams.c2]; exact div_nonneg (by linarith) hk_pos.le
  have hlin := sum_strip_linear p hp (α := 1 / 2 + t2) (β := 5 / 6) (u := P.c2 + P.k / 2) (v := -P.k)
    (by linarith) (by linarith) (by norm_num)
    (fun s hs1 hs2 => by
      have hm1 : P.k * t2 ≤ P.k * (s - 1 / 2) := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
      have hm2 : P.k * (s - 1 / 2) ≤ P.k * (1 / 3) := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
      have hc2_eq : P.c2 = P.k / 3 := rfl
      constructor <;> linarith)
    (by rw [abs_neg, abs_le]; constructor <;> linarith)
  refine le_trans hlin (Finset.sum_le_sum fun X hX => ?_)
  rw [Finset.mem_Ico] at hX
  have hXlo : 1 / 2 + t2 ≤ (X : ℝ) / (p : ℝ) := by
    rw [le_div_iff₀ hpR]; exact le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
  have hXhi : (X : ℝ) / (p : ℝ) < 5 / 6 := by
    rw [div_lt_iff₀ hpR]; exact lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le (by positivity))
  have hm1 : P.k * t1 ≤ P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
  have hm2 : P.k * t2 ≤ P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
  have hm3 : P.k * ((X : ℝ) / (p : ℝ) - 1 / 2) ≤ P.k * (1 / 3) := mul_le_mul_of_nonneg_left (by linarith) hk_pos.le
  have hc2_eq : P.c2 = P.k / 3 := rfl
  apply upperSlice_card_ge P p hp c hc1 hc2 X ((P.c2 + P.k / 2) + (-P.k) * ((X : ℝ) / (p : ℝ)))
    (by linarith) (by linarith) (by linarith) (by linarith)

lemma upperBlock_density (P : BlockParams) (p : ℕ) (hp : 0 < p) (c : ℝ) (hc1 : 1 / 8 ≤ c) (hc2 : c ≤ 7 / 8) :
    (1 / 2) * (1 / 4 - P.k / 18 - 1 / (16 * P.k) - P.eps / 2) * (p : ℝ) ^ 2 - 18 * (p : ℝ) ≤
      ((upperBlock P p c).card : ℝ) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have heps := P.heps_pos; have hk_lo := P.hk_lo; have hk_hi := P.hk_hi; have hk_pos := P.k_pos
  let t1 : ℝ := (1 / 8 - P.c1) / P.k
  let t2 : ℝ := (P.c2 - 1 / 8) / P.k
  have ht1_le_t2 : t1 ≤ t2 := by
    dsimp [t1, t2, BlockParams.c1, BlockParams.c2]; rw [div_le_div_iff_of_pos_right hk_pos]; linarith
  have ht2_le : t2 ≤ 1 / 3 := by dsimp [t2, BlockParams.c2]; rw [div_le_iff₀ hk_pos]; linarith
  have ht2_gt_eps : P.eps ≤ t2 := by
    have : 1 / 12 ≤ t2 := by dsimp [t2, BlockParams.c2]; rw [le_div_iff₀ hk_pos]; linarith
    linarith [P.heps_hi]
  let β3 : ℝ := max (1 / 2 + P.eps) (1 / 2 + t1)
  have hβ3_lo : 1 / 2 + P.eps ≤ β3 := le_max_left _ _
  have hβ3_le : β3 ≤ 1 / 2 + t2 := max_le (by linarith) (by linarith)
  have hβ3p_nn : 0 ≤ β3 * (p : ℝ) := mul_nonneg (by linarith) hpR.le
  have ht2p_nn : 0 ≤ (1 / 2 + t2) * (p : ℝ) := mul_nonneg (by linarith) hpR.le
  let J1 := Finset.Ico ⌈(1 / 2 + P.eps) * (p : ℝ)⌉₊ ⌊β3 * (p : ℝ)⌋₊
  let J2 := Finset.Ico ⌈β3 * (p : ℝ)⌉₊ ⌊(1 / 2 + t2) * (p : ℝ)⌋₊
  let J3 := Finset.Ico ⌈(1 / 2 + t2) * (p : ℝ)⌉₊ ⌊(5 / 6 : ℝ) * (p : ℝ)⌋₊
  have hJ1_sub : J1 ⊆ upperX P p := by
    intro X hX; rw [Finset.mem_Ico] at hX; rw [upperX, Finset.mem_filter, Finset.mem_range]
    have hlo : 1 / 2 + P.eps ≤ (X : ℝ) / (p : ℝ) := by
      rw [le_div_iff₀ hpR]; exact le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
    have hhi : (X : ℝ) / (p : ℝ) < β3 := by
      rw [div_lt_iff₀ hpR]; exact lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le hβ3p_nn)
    have h56 : (X : ℝ) / (p : ℝ) < 5 / 6 := by linarith
    have hXp : X < p := by exact_mod_cast (show (X : ℝ) < p by rw [div_lt_iff₀ hpR] at h56; linarith)
    exact ⟨hXp, hlo, h56⟩
  have hJ2_sub : J2 ⊆ upperX P p := by
    intro X hX; rw [Finset.mem_Ico] at hX; rw [upperX, Finset.mem_filter, Finset.mem_range]
    have hlo : β3 ≤ (X : ℝ) / (p : ℝ) := by
      rw [le_div_iff₀ hpR]; exact le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
    have hhi : (X : ℝ) / (p : ℝ) < 1 / 2 + t2 := by
      rw [div_lt_iff₀ hpR]; exact lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le ht2p_nn)
    have h56 : (X : ℝ) / (p : ℝ) < 5 / 6 := by linarith
    have hXp : X < p := by exact_mod_cast (show (X : ℝ) < p by rw [div_lt_iff₀ hpR] at h56; linarith)
    exact ⟨hXp, le_trans hβ3_lo hlo, h56⟩
  have hJ3_sub : J3 ⊆ upperX P p := by
    intro X hX; rw [Finset.mem_Ico] at hX; rw [upperX, Finset.mem_filter, Finset.mem_range]
    have hlo : 1 / 2 + t2 ≤ (X : ℝ) / (p : ℝ) := by
      rw [le_div_iff₀ hpR]; exact le_trans (Nat.le_ceil _) (by exact_mod_cast hX.1)
    have hhi : (X : ℝ) / (p : ℝ) < 5 / 6 := by
      rw [div_lt_iff₀ hpR]; exact lt_of_lt_of_le (by exact_mod_cast hX.2) (Nat.floor_le (by positivity))
    have hXp : X < p := by exact_mod_cast (show (X : ℝ) < p by rw [div_lt_iff₀ hpR] at hhi; linarith)
    exact ⟨hXp, by linarith, hhi⟩
  have hJ12_disj : Disjoint J1 J2 := by
    rw [Finset.disjoint_left]; intro X h1 h2; rw [Finset.mem_Ico] at h1 h2
    have hlt : (X : ℝ) < β3 * (p : ℝ) := lt_of_lt_of_le (by exact_mod_cast h1.2) (Nat.floor_le hβ3p_nn)
    have hge : β3 * (p : ℝ) ≤ (X : ℝ) := le_trans (Nat.le_ceil _) (by exact_mod_cast h2.1)
    linarith
  have hJ12_3_disj : Disjoint (J1 ∪ J2) J3 := by
    rw [Finset.disjoint_left]; intro X h12 h3
    rw [Finset.mem_union] at h12; rw [Finset.mem_Ico] at h3
    have hge : (1 / 2 + t2) * (p : ℝ) ≤ (X : ℝ) := le_trans (Nat.le_ceil _) (by exact_mod_cast h3.1)
    rcases h12 with h1 | h2
    · rw [Finset.mem_Ico] at h1
      have hlt : (X : ℝ) < β3 * (p : ℝ) := lt_of_lt_of_le (by exact_mod_cast h1.2) (Nat.floor_le hβ3p_nn)
      have hle : β3 * (p : ℝ) ≤ (1 / 2 + t2) * (p : ℝ) := mul_le_mul_of_nonneg_right hβ3_le hpR.le
      linarith
    · rw [Finset.mem_Ico] at h2
      have hlt : (X : ℝ) < (1 / 2 + t2) * (p : ℝ) := lt_of_lt_of_le (by exact_mod_cast h2.2) (Nat.floor_le ht2p_nn)
      linarith
  have hU1 := upperBlock_J1_bound P p hp c hc1 hc2
  have hU2 := upperBlock_J2_bound P p hp c hc1 hc2
  have hU3 := upperBlock_J3_bound P p hp c hc1 hc2
  have hsum_sub : ∑ X ∈ J1, ((upperSlice P p c X).card : ℝ) + ∑ X ∈ J2, ((upperSlice P p c X).card : ℝ) +
      ∑ X ∈ J3, ((upperSlice P p c X).card : ℝ) ≤ ((upperBlock P p c).card : ℝ) := by
    rw [upperBlock_card P p hp c]
    have hcast : ((∑ X ∈ upperX P p, (upperSlice P p c X).card : ℕ) : ℝ) =
        ∑ X ∈ upperX P p, ((upperSlice P p c X).card : ℝ) := by push_cast; rfl
    rw [hcast, ← Finset.sum_union hJ12_disj, ← Finset.sum_union hJ12_3_disj]
    exact Finset.sum_le_sum_of_subset_of_nonneg
      (Finset.union_subset (Finset.union_subset hJ1_sub hJ2_sub) hJ3_sub) (fun _ _ _ => Nat.cast_nonneg _)
  have hUpper_alg := upperBlock_area_alg P
  have hm := mul_le_mul_of_nonneg_left hUpper_alg (sq_nonneg (p : ℝ))
  dsimp only at hU1 hU2 hU3 hUpper_alg hm
  linarith

/-- Exact lattice-point density bound for `finiteBlock P p`:
for any `p` with `100 / P.eps ≤ p`, `(areaFormula P.k - P.eps) * p^2 ≤ (finiteBlock P p).card`. -/
theorem finiteBlock_density (P : BlockParams) (p : ℕ) (hp : 0 < p)
    (hp_big : 100 / P.eps ≤ (p : ℝ)) :
    (areaFormula P.k - P.eps) * (p : ℝ) ^ 2 ≤ ((finiteBlock P p).card : ℝ) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have heps := P.heps_pos
  have hp_ge_48 : (48 : ℝ) ≤ (p : ℝ) := by
    have h1 : 100 * 48 ≤ 100 / P.eps := by
      rw [le_div_iff₀ heps]; linarith [P.heps_hi]
    linarith
  have hL := lowerBlock_density P p hp hp_ge_48
  have hU1 := upperBlock_density P p hp (1 / 4) (by norm_num) (by norm_num)
  have hU2 := upperBlock_density P p hp (3 / 4) (by norm_num) (by norm_num)
  have htot : ((finiteBlock P p).card : ℝ) =
      ((lowerBlock P p).card : ℝ) + ((upperBlock P p (1 / 4)).card : ℝ) + ((upperBlock P p (3 / 4)).card : ℝ) := by
    exact_mod_cast finiteBlock_card_eq P p hp
  have h50 : 50 * (p : ℝ) ≤ (P.eps / 2) * (p : ℝ) ^ 2 := by
    have h1 : 100 ≤ (p : ℝ) * P.eps := (div_le_iff₀ heps).mp hp_big
    nlinarith
  have harea_eq : (areaFormula P.k - P.eps) * (p : ℝ) ^ 2 =
      (1 / 4 - P.k / 9) * (p : ℝ) ^ 2 +
      (1 / 4 - P.k / 18 - 1 / (16 * P.k) - P.eps / 2) * (p : ℝ) ^ 2 -
      (P.eps / 2) * (p : ℝ) ^ 2 := by
    unfold areaFormula; ring
  linarith

end LatticeCounting

/-! ### Section 3: Product Shell and Prime-Torus-to-Integers Transfer -/

section TorusTransfer

open scoped BigOperators

private lemma abs_int_le_floor_of_lt {z : ℤ} {x : ℝ} (_hx : 0 ≤ x) (h : |(z : ℝ)| < x) :
    |(z : ℝ)| ≤ (⌊x⌋₊ : ℝ) := by
  rcases le_or_gt (0 : ℤ) z with hz | hz
  · have hzR : (0 : ℝ) ≤ (z : ℝ) := by exact_mod_cast hz
    rw [abs_of_nonneg hzR] at h ⊢
    have hnat : (z.toNat : ℝ) = (z : ℝ) := by exact_mod_cast Int.toNat_of_nonneg hz
    have hle : z.toNat ≤ ⌊x⌋₊ := Nat.le_floor (by linarith)
    rw [← hnat]; exact_mod_cast hle
  · have hzR : (z : ℝ) < 0 := by exact_mod_cast hz
    rw [abs_of_neg hzR] at h ⊢
    have hnn : (0 : ℤ) ≤ -z := by omega
    have hnat : ((-z).toNat : ℝ) = -(z : ℝ) := by
      have h1 : ((-z).toNat : ℤ) = -z := Int.toNat_of_nonneg hnn
      have h2 : (((-z).toNat : ℤ) : ℝ) = ((-z : ℤ) : ℝ) := by exact_mod_cast h1
      push_cast at h2; exact h2
    have hle : (-z).toNat ≤ ⌊x⌋₊ := Nat.le_floor (by linarith)
    rw [← hnat]; exact_mod_cast hle

/-! Short boxes on `(Fin m → ZMod p × ZMod p)` and product-shell pigeonhole -/

def shortInterval (p R : ℕ) : Finset (ZMod p) :=
  (Finset.Icc (-(R : ℤ)) (R : ℤ)).image (Int.cast : ℤ → ZMod p)

lemma card_shortInterval_le (p R : ℕ) : (shortInterval p R).card ≤ 2 * R + 1 := by
  calc (shortInterval p R).card
      ≤ (Finset.Icc (-(R : ℤ)) (R : ℤ)).card := Finset.card_image_le
    _ = ((R : ℤ) + 1 - -(R : ℤ)).toNat := Int.card_Icc _ _
    _ = 2 * R + 1 := by omega

lemma mem_shortInterval_of_abs_le {p R : ℕ} {z : ℤ} (hz : |(z : ℝ)| ≤ (R : ℝ)) :
    (z : ZMod p) ∈ shortInterval p R := by
  rw [shortInterval, Finset.mem_image]
  refine ⟨z, Finset.mem_Icc.mpr ?_, rfl⟩
  have h1 := abs_le.mp hz
  constructor
  · have : (-(R : ℤ) : ℝ) ≤ (z : ℝ) := by push_cast; linarith
    exact_mod_cast this
  · exact_mod_cast h1.2

lemma neg_mem_shortInterval {p R : ℕ} {x : ZMod p} (hx : x ∈ shortInterval p R) :
    -x ∈ shortInterval p R := by
  rw [shortInterval, Finset.mem_image] at hx ⊢
  rcases hx with ⟨z, hz, rfl⟩
  rw [Finset.mem_Icc] at hz
  refine ⟨-z, Finset.mem_Icc.mpr ⟨by omega, by omega⟩, by push_cast; rfl⟩

def shortBox (p m R : ℕ) : Finset (Fin m → ZMod p × ZMod p) :=
  Fintype.piFinset fun _ => shortInterval p R ×ˢ shortInterval p R

lemma card_shortBox_le (p m R : ℕ) : (shortBox p m R).card ≤ ((2 * R + 1) ^ 2) ^ m := by
  rw [shortBox, Fintype.card_piFinset]
  calc ∏ _i : Fin m, (shortInterval p R ×ˢ shortInterval p R).card
      = ((shortInterval p R).card * (shortInterval p R).card) ^ m := by
        simp [Finset.card_product, Finset.prod_const]
    _ = ((shortInterval p R).card ^ 2) ^ m := by simp [sq]
    _ ≤ ((2 * R + 1) ^ 2) ^ m := by
        exact Nat.pow_le_pow_left (Nat.pow_le_pow_left (card_shortInterval_le p R) 2) m

lemma neg_mem_shortBox {p m R : ℕ} {w : Fin m → ZMod p × ZMod p} (hw : w ∈ shortBox p m R) :
    -w ∈ shortBox p m R := by
  rw [shortBox, Fintype.mem_piFinset] at hw ⊢
  intro i
  have hi := Finset.mem_product.mp (hw i)
  exact Finset.mem_product.mpr ⟨neg_mem_shortInterval hi.1, neg_mem_shortInterval hi.2⟩

/-- Product-shell pigeonhole on `G = (Fin m → ZMod p × ZMod p)`:
produces a dense shell `S ⊆ (finiteBlock P p)^m` whose 3-APs have `z - x ∈ shortBox p m ⌊p / K⌋₊`. -/
lemma exists_potential_shell (P : BlockParams) (p m K : ℕ) (hp : 0 < p) (hm : 0 < m) (hK : 0 < K) :
    let L : ℕ := ⌈((m : ℝ) * (P.M + 1) + 1) * (8 * (K : ℝ) ^ 2)⌉₊
    ∃ S : Finset (Fin m → ZMod p × ZMod p),
      ((finiteBlock P p).card : ℝ) ^ m / (L : ℝ) ≤ (S.card : ℝ) ∧
      ∀ x ∈ S, ∀ y ∈ S, ∀ z ∈ S, x + z = y + y →
        z - x ∈ shortBox p m ⌊(p : ℝ) / (K : ℝ)⌋₊ := by
  classical
  intro L
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hKR : (0 : ℝ) < K := by exact_mod_cast hK
  have hM_nn : 0 ≤ P.M := by unfold BlockParams.M; positivity
  have hL_pos_R : (0 : ℝ) < ((m : ℝ) * (P.M + 1) + 1) * (8 * (K : ℝ) ^ 2) := by positivity
  have hL_pos : 0 < L := Nat.ceil_pos.mpr hL_pos_R
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL_pos
  obtain ⟨X, Y, U, hXYU⟩ := finiteBlock_lift_functions P p hp
  let B : Finset (Fin m → ZMod p × ZMod p) := Fintype.piFinset fun _ => finiteBlock P p
  let Φ : (Fin m → ZMod p × ZMod p) → ℝ :=
    fun x => ∑ i : Fin m, potential P ((X (x i) : ℝ) / (p : ℝ)) (U (x i))
  let w : ℝ := ((m : ℝ) * (P.M + 1) + 1) / (L : ℝ)
  have hw_pos : 0 < w := by dsimp [w]; positivity
  have hw_le : 2 * w ≤ 1 / (K : ℝ) ^ 2 := by
    have hL_ge : ((m : ℝ) * (P.M + 1) + 1) * (8 * (K : ℝ) ^ 2) ≤ (L : ℝ) := Nat.le_ceil _
    dsimp [w]
    rw [show 2 * (((m : ℝ) * (P.M + 1) + 1) / (L : ℝ)) = (2 * ((m : ℝ) * (P.M + 1) + 1)) / (L : ℝ) by ring]
    rw [div_le_div_iff₀ hLR (sq_pos_of_pos hKR)]
    nlinarith
  let shell : ℕ → Finset (Fin m → ZMod p × ZMod p) :=
    fun j => B.filter fun x => (j : ℝ) * w ≤ Φ x ∧ Φ x < ((j : ℝ) + 1) * w
  have hB_sub : B ⊆ (Finset.range L).biUnion shell := by
    intro x hx
    have hΦ_nn : 0 ≤ Φ x := by
      apply Finset.sum_nonneg; intro i _
      have hi : x i ∈ finiteBlock P p := (Fintype.mem_piFinset.mp hx) i
      exact (potential_bounds (hXYU (x i) hi).2.2).1
    have hΦ_lt : Φ x < (m : ℝ) * (P.M + 1) + 1 := by
      have hle : Φ x ≤ ∑ _i : Fin m, (P.M + 1) := by
        apply Finset.sum_le_sum; intro i _
        have hi : x i ∈ finiteBlock P p := (Fintype.mem_piFinset.mp hx) i
        exact (potential_bounds (hXYU (x i) hi).2.2).2
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hle
      linarith
    let j : ℕ := ⌊Φ x / w⌋₊
    have hj_lt : j < L := by
      have hdiv_lt : Φ x / w < (L : ℝ) := by
        rw [div_lt_iff₀ hw_pos]
        have : (L : ℝ) * w = (m : ℝ) * (P.M + 1) + 1 := by dsimp [w]; field_simp
        linarith
      exact_mod_cast lt_of_le_of_lt (Nat.floor_le (div_nonneg hΦ_nn hw_pos.le)) hdiv_lt
    rw [Finset.mem_biUnion]
    refine ⟨j, Finset.mem_range.mpr hj_lt, ?_⟩
    rw [Finset.mem_filter]
    refine ⟨hx, ?_, ?_⟩
    · have : (j : ℝ) ≤ Φ x / w := Nat.floor_le (div_nonneg hΦ_nn hw_pos.le)
      exact (le_div_iff₀ hw_pos).mp this
    · have : Φ x / w < (j : ℝ) + 1 := Nat.lt_floor_add_one (Φ x / w)
      exact (div_lt_iff₀ hw_pos).mp this
  have hsum_ge : (B.card : ℝ) ≤ ∑ j ∈ Finset.range L, ((shell j).card : ℝ) := by
    have h1 : B.card ≤ ∑ j ∈ Finset.range L, (shell j).card :=
      le_trans (Finset.card_le_card hB_sub) Finset.card_biUnion_le
    exact_mod_cast h1
  have hne : (Finset.range L).Nonempty := ⟨0, Finset.mem_range.mpr hL_pos⟩
  obtain ⟨j0, hj0, hmax⟩ := Finset.exists_max_image (Finset.range L) (fun j => (shell j).card) hne
  refine ⟨shell j0, ?_, ?_⟩
  · have hB_card : (B.card : ℝ) = ((finiteBlock P p).card : ℝ) ^ m := by
      have : B.card = (finiteBlock P p).card ^ m := by
        simp [B, Fintype.card_piFinset, Finset.prod_const]
      exact_mod_cast this
    have hle_sum : ∑ j ∈ Finset.range L, ((shell j).card : ℝ) ≤ (L : ℝ) * ((shell j0).card : ℝ) := by
      calc ∑ j ∈ Finset.range L, ((shell j).card : ℝ)
          ≤ ∑ _j ∈ Finset.range L, ((shell j0).card : ℝ) :=
            Finset.sum_le_sum fun j hj => by exact_mod_cast hmax j hj
        _ = (L : ℝ) * ((shell j0).card : ℝ) := by
            simp [Finset.sum_const, nsmul_eq_mul]
    rw [← hB_card, div_le_iff₀ hLR]
    linarith
  · intro x hx y hy z hz hap
    rw [Finset.mem_filter] at hx hy hz
    have hcoord : ∀ i : Fin m,
        2 * potential P ((X (y i) : ℝ) / (p : ℝ)) (U (y i)) +
        ((((X (x i) : ℝ) / (p : ℝ)) - ((X (z i) : ℝ) / (p : ℝ))) ^ 2 +
         (((Y (x i) : ℝ) / (p : ℝ)) - ((Y (z i) : ℝ) / (p : ℝ))) ^ 2) ≤
        potential P ((X (x i) : ℝ) / (p : ℝ)) (U (x i)) +
        potential P ((X (z i) : ℝ) / (p : ℝ)) (U (z i)) := by
      intro i
      have hxi := hXYU (x i) ((Fintype.mem_piFinset.mp hx.1) i)
      have hyi := hXYU (y i) ((Fintype.mem_piFinset.mp hy.1) i)
      have hzi := hXYU (z i) ((Fintype.mem_piFinset.mp hz.1) i)
      have hapi : x i + z i = y i + y i := congrFun hap i
      have hXmod : (((2 * (X (y i) : ℤ) - (X (x i) : ℤ) - (X (z i) : ℤ)) : ℤ) : ZMod p) = 0 := by
        have h1 : (x i).1 + (z i).1 = (y i).1 + (y i).1 := congrArg Prod.fst hapi
        rw [← hxi.1, ← hyi.1, ← hzi.1] at h1
        push_cast
        linear_combination -h1
      have hYmod : (((Y (x i) + Y (z i) - 2 * Y (y i)) : ℤ) : ZMod p) = 0 := by
        have h2 : (x i).2 + (z i).2 = (y i).2 + (y i).2 := congrArg Prod.snd hapi
        rw [← hxi.2.1, ← hyi.2.1, ← hzi.2.1] at h2
        push_cast
        linear_combination h2
      obtain ⟨kc, hkc⟩ := (ZMod.intCast_zmod_eq_zero_iff_dvd _ p).mp hXmod
      obtain ⟨jc, hjc⟩ := (ZMod.intCast_zmod_eq_zero_iff_dvd _ p).mp hYmod
      have hkcR : 2 * ((X (y i) : ℝ) / (p : ℝ)) = (X (x i) : ℝ) / (p : ℝ) + (X (z i) : ℝ) / (p : ℝ) + (kc : ℝ) := by
        have hcast : 2 * ((X (y i) : ℤ) : ℝ) - ((X (x i) : ℤ) : ℝ) - ((X (z i) : ℤ) : ℝ) = (p : ℝ) * (kc : ℝ) := by
          exact_mod_cast hkc
        push_cast at hcast
        field_simp
        linarith
      have hjcR : (Y (x i) : ℝ) / (p : ℝ) + (Y (z i) : ℝ) / (p : ℝ) - 2 * ((Y (y i) : ℝ) / (p : ℝ)) = (jc : ℝ) := by
        have hcast : (Y (x i) : ℝ) + (Y (z i) : ℝ) - 2 * (Y (y i) : ℝ) = (p : ℝ) * (jc : ℝ) := by
          exact_mod_cast hjc
        field_simp
        linarith
      have hgap := potential_gap hxi.2.2 hyi.2.2 hzi.2.2 hkcR hjcR
      linarith
    have hsum_gap : ∑ i : Fin m,
        ((((X (x i) : ℝ) / (p : ℝ)) - ((X (z i) : ℝ) / (p : ℝ))) ^ 2 +
         (((Y (x i) : ℝ) / (p : ℝ)) - ((Y (z i) : ℝ) / (p : ℝ))) ^ 2) < 2 * w := by
      have hle := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hcoord i
      have hL : ∑ i : Fin m, (2 * potential P ((X (y i) : ℝ) / (p : ℝ)) (U (y i)) +
          ((((X (x i) : ℝ) / (p : ℝ)) - ((X (z i) : ℝ) / (p : ℝ))) ^ 2 +
           (((Y (x i) : ℝ) / (p : ℝ)) - ((Y (z i) : ℝ) / (p : ℝ))) ^ 2)) =
        2 * Φ y + ∑ i : Fin m, ((((X (x i) : ℝ) / (p : ℝ)) - ((X (z i) : ℝ) / (p : ℝ))) ^ 2 +
          (((Y (x i) : ℝ) / (p : ℝ)) - ((Y (z i) : ℝ) / (p : ℝ))) ^ 2) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum]
      have hR : ∑ i : Fin m, (potential P ((X (x i) : ℝ) / (p : ℝ)) (U (x i)) +
          potential P ((X (z i) : ℝ) / (p : ℝ)) (U (z i))) = Φ x + Φ z :=
        Finset.sum_add_distrib
      linarith [hx.2.2, hz.2.2, hy.2.1]
    rw [shortBox, Fintype.mem_piFinset]
    intro i
    have hterm_le :
        (((X (x i) : ℝ) / (p : ℝ)) - ((X (z i) : ℝ) / (p : ℝ))) ^ 2 +
        (((Y (x i) : ℝ) / (p : ℝ)) - ((Y (z i) : ℝ) / (p : ℝ))) ^ 2 < 2 * w := by
      have hsingle := Finset.single_le_sum
        (f := fun j : Fin m =>
          (((X (x j) : ℝ) / (p : ℝ)) - ((X (z j) : ℝ) / (p : ℝ))) ^ 2 +
          (((Y (x j) : ℝ) / (p : ℝ)) - ((Y (z j) : ℝ) / (p : ℝ))) ^ 2)
        (fun j _ => by positivity) (Finset.mem_univ i)
      linarith
    have hX_sq : (((X (z i) : ℝ) - (X (x i) : ℝ)) / (p : ℝ)) ^ 2 < (1 / (K : ℝ)) ^ 2 := by
      have h1 : (((X (z i) : ℝ) - (X (x i) : ℝ)) / (p : ℝ)) ^ 2 =
          (((X (x i) : ℝ) / (p : ℝ)) - ((X (z i) : ℝ) / (p : ℝ))) ^ 2 := by ring
      have h2 : (1 / (K : ℝ)) ^ 2 = 1 / (K : ℝ) ^ 2 := by ring
      rw [h1, h2]
      nlinarith [sq_nonneg (((Y (x i) : ℝ) / (p : ℝ)) - ((Y (z i) : ℝ) / (p : ℝ))), hw_le]
    have hY_sq : (((Y (z i) : ℝ) - (Y (x i) : ℝ)) / (p : ℝ)) ^ 2 < (1 / (K : ℝ)) ^ 2 := by
      have h1 : (((Y (z i) : ℝ) - (Y (x i) : ℝ)) / (p : ℝ)) ^ 2 =
          (((Y (x i) : ℝ) / (p : ℝ)) - ((Y (z i) : ℝ) / (p : ℝ))) ^ 2 := by ring
      have h2 : (1 / (K : ℝ)) ^ 2 = 1 / (K : ℝ) ^ 2 := by ring
      rw [h1, h2]
      nlinarith [sq_nonneg (((X (x i) : ℝ) / (p : ℝ)) - ((X (z i) : ℝ) / (p : ℝ))), hw_le]
    have hX_abs : |(((X (z i) : ℤ) - (X (x i) : ℤ) : ℤ) : ℝ)| ≤ ((⌊(p : ℝ) / (K : ℝ)⌋₊ : ℕ) : ℝ) := by
      apply abs_int_le_floor_of_lt (div_nonneg hpR.le hKR.le)
      have hsq : |((X (z i) : ℝ) - (X (x i) : ℝ)) / (p : ℝ)| < 1 / (K : ℝ) := by
        have := sq_lt_sq.mp hX_sq
        rwa [abs_of_pos (div_pos (by norm_num) hKR)] at this
      rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR] at hsq
      have hrew : (1 : ℝ) / (K : ℝ) * (p : ℝ) = (p : ℝ) / (K : ℝ) := by ring
      push_cast; linarith
    have hY_abs : |(((Y (z i) - Y (x i)) : ℤ) : ℝ)| ≤ ((⌊(p : ℝ) / (K : ℝ)⌋₊ : ℕ) : ℝ) := by
      apply abs_int_le_floor_of_lt (div_nonneg hpR.le hKR.le)
      have hsq : |((Y (z i) : ℝ) - (Y (x i) : ℝ)) / (p : ℝ)| < 1 / (K : ℝ) := by
        have := sq_lt_sq.mp hY_sq
        rwa [abs_of_pos (div_pos (by norm_num) hKR)] at this
      rw [abs_div, abs_of_pos hpR, div_lt_iff₀ hpR] at hsq
      have hrew : (1 : ℝ) / (K : ℝ) * (p : ℝ) = (p : ℝ) / (K : ℝ) := by ring
      push_cast; linarith
    have hxi := hXYU (x i) ((Fintype.mem_piFinset.mp hx.1) i)
    have hzi := hXYU (z i) ((Fintype.mem_piFinset.mp hz.1) i)
    refine Finset.mem_product.mpr ⟨?_, ?_⟩
    · have h1 : (z - x) i = (z i) - (x i) := rfl
      rw [h1]
      have hfst : (z i - x i).1 = (((X (z i) : ℤ) - (X (x i) : ℤ) : ℤ) : ZMod p) := by
        push_cast; rw [hzi.1, hxi.1]; rfl
      rw [hfst]
      exact mem_shortInterval_of_abs_le hX_abs
    · have h1 : (z - x) i = (z i) - (x i) := rfl
      rw [h1]
      have hsnd : (z i - x i).2 = ((Y (z i) - Y (x i) : ℤ) : ZMod p) := by
        push_cast; rw [hzi.2.1, hxi.2.1]; rfl
      rw [hsnd]
      exact mem_shortInterval_of_abs_le hY_abs

/-- Slope-and-shift averaging (Green-Wolf / EHPS) on `G = (Fin m → ZMod p × ZMod p)`:
if `S ⊆ G` forces `z - x ∈ shortBox p m R` for all 3-APs and `N * |shortBox| < |G|`,
then `addRothNumber (Finset.Icc 1 N) ≥ N * |S| / |G|`. -/
lemma roth_of_short_differences {p m R N : ℕ} (hp : p.Prime) (hNp : N ≤ p)
    (S : Finset (Fin m → ZMod p × ZMod p))
    (hS_ap : ∀ x ∈ S, ∀ y ∈ S, ∀ z ∈ S, x + z = y + y → z - x ∈ shortBox p m R)
    (hsmall : N * (shortBox p m R).card < (p ^ 2) ^ m) :
    (N : ℝ) * (S.card : ℝ) / ((p : ℝ) ^ 2) ^ m ≤ (addRothNumber (Finset.Icc 1 N) : ℝ) := by
  classical
  have hp_ne0 : NeZero p := ⟨hp.ne_zero⟩
  let G := Fin m → ZMod p × ZMod p
  have hG_card : Fintype.card G = (p ^ 2) ^ m := by
    simp [G, Fintype.card_pi, Fintype.card_prod, ZMod.card, sq]
  have hG_pos : 0 < Fintype.card G := by
    rw [hG_card]; exact pow_pos (pow_pos hp.pos 2) m
  have hG_pos_R : (0 : ℝ) < Fintype.card G := by exact_mod_cast hG_pos
  -- Step 1: For every d ∈ Ico 1 N, multiplication by d is a bijection on G.
  have hbad_d : ∀ d ∈ Finset.Ico 1 N,
      (Finset.univ.filter fun v : G => d • v ∈ shortBox p m R).card = (shortBox p m R).card := by
    intro d hd
    rw [Finset.mem_Ico] at hd
    have hd_ndvd : ¬ p ∣ d := fun hdvd => by
      have hle : p ≤ d := Nat.le_of_dvd (by omega) hdvd
      omega
    have hcop : Nat.Coprime d p := (hp.coprime_iff_not_dvd.mpr hd_ndvd).symm
    let u : (ZMod p)ˣ := ZMod.unitOfCoprime d hcop
    have hu_val : (u : ZMod p) = (d : ZMod p) := ZMod.coe_unitOfCoprime d hcop
    let inv_d : ZMod p := (u⁻¹ : (ZMod p)ˣ)
    have hmul_inv : (d : ZMod p) * inv_d = 1 := by
      dsimp [inv_d]; rw [← hu_val]; exact Units.mul_inv u
    have hinv_mul : inv_d * (d : ZMod p) = 1 := by
      dsimp [inv_d]; rw [← hu_val]; exact Units.inv_mul u
    let mul_inv : G → G := fun w i => (inv_d * (w i).1, inv_d * (w i).2)
    have hsmul_eq : ∀ (v : G) (i : Fin m), (d • v) i = ((d : ZMod p) * (v i).1, (d : ZMod p) * (v i).2) := by
      intro v i
      change (d • (v i).1, d • (v i).2) = _
      ext <;> simp [nsmul_eq_mul]
    apply Finset.card_bij (fun v _ => d • v)
    · intro v hv; exact (Finset.mem_filter.mp hv).2
    · intro v1 _ v2 _ heq
      funext i
      have hi := congrFun heq i
      rw [hsmul_eq, hsmul_eq] at hi
      have h1 : (d : ZMod p) * (v1 i).1 = (d : ZMod p) * (v2 i).1 := congrArg Prod.fst hi
      have h2 : (d : ZMod p) * (v1 i).2 = (d : ZMod p) * (v2 i).2 := congrArg Prod.snd hi
      ext
      · calc (v1 i).1 = (inv_d * (d : ZMod p)) * (v1 i).1 := by rw [hinv_mul, one_mul]
          _ = inv_d * ((d : ZMod p) * (v1 i).1) := by rw [mul_assoc]
          _ = inv_d * ((d : ZMod p) * (v2 i).1) := by rw [h1]
          _ = (inv_d * (d : ZMod p)) * (v2 i).1 := by rw [mul_assoc]
          _ = (v2 i).1 := by rw [hinv_mul, one_mul]
      · calc (v1 i).2 = (inv_d * (d : ZMod p)) * (v1 i).2 := by rw [hinv_mul, one_mul]
          _ = inv_d * ((d : ZMod p) * (v1 i).2) := by rw [mul_assoc]
          _ = inv_d * ((d : ZMod p) * (v2 i).2) := by rw [h2]
          _ = (inv_d * (d : ZMod p)) * (v2 i).2 := by rw [mul_assoc]
          _ = (v2 i).2 := by rw [hinv_mul, one_mul]
    · intro w hw
      have hcomp : d • mul_inv w = w := by
        funext i; rw [hsmul_eq]; ext <;>
          simp only [mul_inv, ← mul_assoc, hmul_inv, one_mul]
      exact ⟨mul_inv w, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by rwa [hcomp]⟩, hcomp⟩
  -- Step 2: Exists good slope v : G avoiding shortBox for all d ∈ Ico 1 N.
  have hex_v : ∃ v : G, ∀ d ∈ Finset.Ico 1 N, d • v ∉ shortBox p m R := by
    let Bad : Finset G := (Finset.Ico 1 N).biUnion fun d =>
      Finset.univ.filter fun v : G => d • v ∈ shortBox p m R
    have hBad_lt : Bad.card < Fintype.card G := by
      calc Bad.card
          ≤ ∑ d ∈ Finset.Ico 1 N, (Finset.univ.filter fun v : G => d • v ∈ shortBox p m R).card :=
            Finset.card_biUnion_le
        _ = ∑ _d ∈ Finset.Ico 1 N, (shortBox p m R).card := Finset.sum_congr rfl hbad_d
        _ = (Finset.Ico 1 N).card * (shortBox p m R).card := by simp [Finset.sum_const]
        _ ≤ N * (shortBox p m R).card := Nat.mul_le_mul_right _ (by simp [Nat.card_Ico])
        _ < Fintype.card G := by rwa [hG_card]
    have hne : (Finset.univ \ Bad).Nonempty := by
      rw [Finset.nonempty_iff_ne_empty]
      intro hempty
      have hsub : (Finset.univ : Finset G) ⊆ Bad := Finset.sdiff_eq_empty_iff_subset.mp hempty
      have := Finset.card_le_card hsub
      rw [Finset.card_univ] at this
      omega
    rcases hne with ⟨v, hv⟩
    rw [Finset.mem_sdiff] at hv
    refine ⟨v, fun d hd hmem => hv.2 ?_⟩
    exact Finset.mem_biUnion.mpr ⟨d, hd, Finset.mem_filter.mpr ⟨Finset.mem_univ v, hmem⟩⟩
  rcases hex_v with ⟨v, hv⟩
  -- Step 3: Double counting over shifts a : G.
  let A : G → Finset ℕ := fun a => (Finset.Icc 1 N).filter fun n => a + n • v ∈ S
  have hsum_A : ∑ a : G, (A a).card = N * S.card := by
    have h1 : ∀ a : G, (A a).card = ∑ n ∈ Finset.Icc 1 N, if a + n • v ∈ S then 1 else 0 := by
      intro a; dsimp [A]; rw [Finset.card_filter]
    simp_rw [h1]
    rw [Finset.sum_comm]
    have hinner : ∀ n ∈ Finset.Icc 1 N, (∑ a : G, if a + n • v ∈ S then 1 else 0) = S.card := by
      intro n _
      rw [← Finset.card_filter]
      apply Finset.card_bij (fun a _ => a + n • v)
      · intro a ha; exact (Finset.mem_filter.mp ha).2
      · intro a1 _ a2 _ heq; exact add_right_cancel heq
      · intro s hs
        refine ⟨s - n • v, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa using hs⟩, by simp⟩
    rw [Finset.sum_congr rfl hinner]
    simp [Finset.sum_const, Nat.card_Icc]
  have hneG : (Finset.univ : Finset G).Nonempty := Finset.univ_nonempty_iff.mpr (Fintype.card_pos_iff.mp hG_pos)
  obtain ⟨a0, _, hmax⟩ := Finset.exists_max_image (Finset.univ : Finset G) (fun a => (A a).card) hneG
  have hA0_card : (N : ℝ) * (S.card : ℝ) / ((p : ℝ) ^ 2) ^ m ≤ ((A a0).card : ℝ) := by
    have hle : N * S.card ≤ Fintype.card G * (A a0).card := by
      calc N * S.card
          = ∑ a : G, (A a).card := hsum_A.symm
        _ ≤ ∑ _a : G, (A a0).card := Finset.sum_le_sum fun a _ => hmax a (Finset.mem_univ a)
        _ = Fintype.card G * (A a0).card := by simp [Finset.sum_const]
    have hleR : (N : ℝ) * (S.card : ℝ) ≤ (Fintype.card G : ℝ) * ((A a0).card : ℝ) := by exact_mod_cast hle
    have hG_R : (Fintype.card G : ℝ) = ((p : ℝ) ^ 2) ^ m := by exact_mod_cast hG_card
    rw [hG_R] at hleR hG_pos_R
    exact (div_le_iff₀ hG_pos_R).mpr (by linarith)
  -- Step 4: A a0 is ThreeAPFree!
  have hA0_free : ThreeAPFree ((A a0 : Finset ℕ) : Set ℕ) := by
    intro x hx y hy z hz hap
    rw [Finset.mem_coe, Finset.mem_filter, Finset.mem_Icc] at hx hy hz
    by_contra hne
    have hG_ap : (a0 + x • v) + (a0 + z • v) = (a0 + y • v) + (a0 + y • v) := by
      have h1 : (a0 + x • v) + (a0 + z • v) = (a0 + a0) + (x • v + z • v) := add_add_add_comm _ _ _ _
      have h2 : (a0 + y • v) + (a0 + y • v) = (a0 + a0) + (y • v + y • v) := add_add_add_comm _ _ _ _
      rw [h1, h2, ← add_nsmul, hap, add_nsmul]
    have hbox : (a0 + z • v) - (a0 + x • v) ∈ shortBox p m R :=
      hS_ap _ hx.2 _ hy.2 _ hz.2 hG_ap
    have hsub : (a0 + z • v) - (a0 + x • v) = z • v - x • v := by abel
    rw [hsub] at hbox
    rcases lt_trichotomy x z with hlt | heq | hgt
    · have hd_mem : z - x ∈ Finset.Ico 1 N := by rw [Finset.mem_Ico]; omega
      have hdz : (z - x) • v = z • v - x • v := by
        have : (z - x) • v + x • v = z • v := by rw [← add_nsmul, Nat.sub_add_cancel hlt.le]
        exact eq_sub_of_add_eq this
      exact hv (z - x) hd_mem (by rwa [hdz])
    · omega
    · have hd_mem : x - z ∈ Finset.Ico 1 N := by rw [Finset.mem_Ico]; omega
      have hdx : (x - z) • v = -(z • v - x • v) := by
        have : (x - z) • v + z • v = x • v := by rw [← add_nsmul, Nat.sub_add_cancel hgt.le]
        have h1 : (x - z) • v = x • v - z • v := eq_sub_of_add_eq this
        rw [h1]; abel
      exact hv (x - z) hd_mem (by rw [hdx]; exact neg_mem_shortBox hbox)
  have hA0_sub : A a0 ⊆ Finset.Icc 1 N := Finset.filter_subset _ _
  have hroth : (A a0).card ≤ addRothNumber (Finset.Icc 1 N) := hA0_free.le_addRothNumber hA0_sub
  exact le_trans hA0_card (by exact_mod_cast hroth)

/-- Finite quantitative lower bound on `addRothNumber (Finset.Icc 1 N)` from any `BlockParams`:
for any `m ≥ 1`, `t ≥ 1` with `N < t^(2*m)`:
`N * (areaFormula P.k - P.eps)^m / (72 * (m * (P.M + 1) + 1) * t^2 + 1) ≤ addRothNumber (Icc 1 N)`. -/
theorem roth_of_block_params (P : BlockParams) {N m t : ℕ}
    (hm : 0 < m) (ht : 0 < t) (hNt : N < (t ^ 2) ^ m) :
    (N : ℝ) * (areaFormula P.k - P.eps) ^ m /
      (72 * ((m : ℝ) * (P.M + 1) + 1) * (t : ℝ) ^ 2 + 1) ≤
      (addRothNumber (Finset.Icc 1 N) : ℝ) := by
  let K : ℕ := 3 * t
  have hK : 0 < K := by dsimp [K]; omega
  let p0 : ℕ := max (max N K) ⌈100 / P.eps⌉₊
  obtain ⟨p, hp_ge, hp_prime⟩ := Nat.exists_infinite_primes (p0 + 1)
  have hp_pos : 0 < p := hp_prime.pos
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp_pos
  have hp_ge0 : p0 ≤ p := by omega
  have hNp : N ≤ p := le_trans (le_trans (le_max_left N K) (le_max_left (max N K) _)) hp_ge0
  have hKp : K ≤ p := le_trans (le_trans (le_max_right N K) (le_max_left (max N K) _)) hp_ge0
  have hp_eps : 100 / P.eps ≤ (p : ℝ) := by
    have h1 : ⌈100 / P.eps⌉₊ ≤ p := le_trans (le_max_right (max N K) _) hp_ge0
    exact le_trans (Nat.le_ceil _) (by exact_mod_cast h1)
  let L : ℕ := ⌈((m : ℝ) * (P.M + 1) + 1) * (8 * (K : ℝ) ^ 2)⌉₊
  obtain ⟨S, hS_card, hS_ap⟩ := exists_potential_shell P p m K hp_pos hm hK
  let R : ℕ := ⌊(p : ℝ) / (K : ℝ)⌋₊
  have hKR : (0 : ℝ) < K := by exact_mod_cast hK
  have hR_bound : 2 * R + 1 ≤ p / t := by
    -- Actually prove (2 * R + 1) * t ≤ p!
    have h1 : (R : ℝ) ≤ (p : ℝ) / (K : ℝ) := Nat.floor_le (div_nonneg hpR.le hKR.le)
    have h2 : (K : ℝ) ≤ (p : ℝ) := by exact_mod_cast hKp
    have h3 : (2 * (R : ℝ) + 1) * (t : ℝ) ≤ (p : ℝ) := by
      have hK_eq : (K : ℝ) = 3 * (t : ℝ) := by dsimp [K]; push_cast; ring
      have hRt : (R : ℝ) * (3 * (t : ℝ)) ≤ (p : ℝ) := by
        rw [← hK_eq]; exact (le_div_iff₀ hKR).mp h1
      linarith
    have h3N : (2 * R + 1) * t ≤ p := by exact_mod_cast h3
    exact (Nat.le_div_iff_mul_le ht).mpr h3N
  have hsmall : N * (shortBox p m R).card < (p ^ 2) ^ m := by
    have h1 : (shortBox p m R).card ≤ ((2 * R + 1) ^ 2) ^ m := card_shortBox_le p m R
    have h2 : ((2 * R + 1) * t) ^ 2 ≤ p ^ 2 := Nat.pow_le_pow_left ((Nat.le_div_iff_mul_le ht).mp hR_bound) 2
    have h3 : (((2 * R + 1) ^ 2) ^ m) * ((t ^ 2) ^ m) ≤ (p ^ 2) ^ m := by
      calc (((2 * R + 1) ^ 2) ^ m) * ((t ^ 2) ^ m)
          = (((2 * R + 1) ^ 2) * (t ^ 2)) ^ m := (Nat.mul_pow _ _ m).symm
        _ = (((2 * R + 1) * t) ^ 2) ^ m := by rw [← Nat.mul_pow]
        _ ≤ (p ^ 2) ^ m := Nat.pow_le_pow_left h2 m
    have hbox_pos : 0 < ((2 * R + 1) ^ 2) ^ m := by positivity
    calc N * (shortBox p m R).card
        ≤ N * ((2 * R + 1) ^ 2) ^ m := Nat.mul_le_mul_left N h1
      _ < ((t ^ 2) ^ m) * ((2 * R + 1) ^ 2) ^ m := Nat.mul_lt_mul_of_pos_right hNt hbox_pos
      _ = (((2 * R + 1) ^ 2) ^ m) * ((t ^ 2) ^ m) := Nat.mul_comm _ _
      _ ≤ (p ^ 2) ^ m := h3
  have hroth := roth_of_short_differences hp_prime hNp S hS_ap hsmall
  have hdens := finiteBlock_density P p hp_pos hp_eps
  have harea_nn : 0 ≤ areaFormula P.k - P.eps := by
    have hk_lo := P.hk_lo
    have hk_hi := P.hk_hi
    have hk_pos := P.k_pos
    have h1 : 1 / (16 * P.k) ≤ 1 / 8 := by
      rw [div_le_iff₀ (by positivity : (0 : ℝ) < 16 * P.k)]; linarith
    unfold areaFormula
    linarith [P.heps_hi]
  have hpow_dens : (areaFormula P.k - P.eps) ^ m * ((p : ℝ) ^ 2) ^ m ≤ ((finiteBlock P p).card : ℝ) ^ m := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (mul_nonneg harea_nn (sq_nonneg _)) hdens m
  have hM_nn : 0 ≤ P.M := by unfold BlockParams.M; positivity
  have hL_pos : 0 < L := Nat.ceil_pos.mpr (by positivity)
  have hL_pos_R : (0 : ℝ) < L := by exact_mod_cast hL_pos
  have hL_le : (L : ℝ) ≤ 72 * ((m : ℝ) * (P.M + 1) + 1) * (t : ℝ) ^ 2 + 1 := by
    have hlt : (L : ℝ) < ((m : ℝ) * (P.M + 1) + 1) * (8 * (K : ℝ) ^ 2) + 1 :=
      Nat.ceil_lt_add_one (by positivity)
    have hK_eq : (K : ℝ) = 3 * (t : ℝ) := by dsimp [K]; push_cast; ring
    rw [hK_eq] at hlt
    linarith
  have hp2m_pos : (0 : ℝ) < ((p : ℝ) ^ 2) ^ m := by positivity
  have hS_div : (areaFormula P.k - P.eps) ^ m / (L : ℝ) ≤ (S.card : ℝ) / ((p : ℝ) ^ 2) ^ m := by
    calc (areaFormula P.k - P.eps) ^ m / (L : ℝ)
        = ((areaFormula P.k - P.eps) ^ m * ((p : ℝ) ^ 2) ^ m / (L : ℝ)) / ((p : ℝ) ^ 2) ^ m := by
          field_simp
      _ ≤ (((finiteBlock P p).card : ℝ) ^ m / (L : ℝ)) / ((p : ℝ) ^ 2) ^ m := by
          gcongr
      _ ≤ (S.card : ℝ) / ((p : ℝ) ^ 2) ^ m := by
          gcongr
  have hfinal : (N : ℝ) * (areaFormula P.k - P.eps) ^ m /
        (72 * ((m : ℝ) * (P.M + 1) + 1) * (t : ℝ) ^ 2 + 1) ≤
      (N : ℝ) * (S.card : ℝ) / ((p : ℝ) ^ 2) ^ m := by
    calc (N : ℝ) * (areaFormula P.k - P.eps) ^ m /
            (72 * ((m : ℝ) * (P.M + 1) + 1) * (t : ℝ) ^ 2 + 1)
        ≤ (N : ℝ) * (areaFormula P.k - P.eps) ^ m / (L : ℝ) := by
          gcongr
      _ = (N : ℝ) * ((areaFormula P.k - P.eps) ^ m / (L : ℝ)) := by ring
      _ ≤ (N : ℝ) * ((S.card : ℝ) / ((p : ℝ) ^ 2) ^ m) := by gcongr
      _ = (N : ℝ) * (S.card : ℝ) / ((p : ℝ) ^ 2) ^ m := by ring
  exact le_trans hfinal hroth

end TorusTransfer

/-! ### Section 4: Asymptotic Behrend Constant `C_4c` Theorems -/

section MainTheorems

lemma areaFormula_lt_inv_e (P : BlockParams) : areaFormula P.k - P.eps < 1 / 3 := by
  have hk_lo := P.hk_lo
  have hk_pos := P.k_pos
  have h1 : areaFormula P.k ≤ areaFormula (Real.sqrt 6 / 4) := areaFormula_amgm P.k hk_pos
  rw [areaFormula_optimal] at h1
  have hs6 : (2 : ℝ) < Real.sqrt 6 := by
    have : (2 : ℝ) ^ 2 < 6 := by norm_num
    exact (Real.lt_sqrt (by norm_num)).mpr this
  have h2 : 5 / (12 + 2 * Real.sqrt 6) < 1 / 3 := by
    rw [div_lt_div_iff₀ (by positivity) (by norm_num)]; linarith
  linarith [P.heps_pos]

private lemma asymptotic_exp_algebra {A M C δ u L_A : ℝ} {N m t : ℕ}
    (hA_pos : 0 < A) (hM_nn : 0 ≤ M) (hLA_eq : L_A = Real.log (1 / A)) (hLA_pos : 0 < L_A)
    (hδ_eq : δ = C - 2 * Real.sqrt L_A) (hδ_pos : 0 < δ)
    (hN_pos : (0 : ℝ) < N) (hu_ge_1 : 1 ≤ u) (hu_sq : u ^ 2 = Real.log (N : ℝ))
    (hm_pos : 0 < m) (hm_ge : u / Real.sqrt L_A ≤ (m : ℝ)) (hm_le : (m : ℝ) ≤ u / Real.sqrt L_A + 1)
    (ht_le : (t : ℝ) ≤ 2 * (N : ℝ) ^ (1 / (2 * (m : ℝ))))
    (hu_big : 4 * ((288 * (M + 2) + 1) * (1 / A) * (1 / Real.sqrt L_A + 1)) / δ ^ 2 ≤ u) :
    (N : ℝ) * Real.exp (-C * u) ≤
      (N : ℝ) * A ^ m / (72 * ((m : ℝ) * (M + 1) + 1) * (t : ℝ) ^ 2 + 1) := by
  have hmR_pos : (0 : ℝ) < m := by exact_mod_cast hm_pos
  have hsqLA_pos : 0 < Real.sqrt L_A := Real.sqrt_pos.mpr hLA_pos
  have hlogN_nn : 0 ≤ Real.log (N : ℝ) := by rw [← hu_sq]; exact sq_nonneg u
  let r : ℝ := (N : ℝ) ^ (1 / (2 * (m : ℝ)))
  have hr_ge_1 : 1 ≤ r := by
    have hN1 : (1 : ℝ) ≤ (N : ℝ) := by
      have : (0 : ℝ) < Real.log (N : ℝ) := by rw [← hu_sq]; nlinarith
      exact (Real.log_pos_iff hN_pos.le).mp this |>.le
    exact Real.one_le_rpow hN1 (by positivity)
  have hr_sq : r ^ 2 = Real.exp (Real.log (N : ℝ) / (m : ℝ)) := by
    dsimp [r]
    rw [Real.rpow_def_of_pos hN_pos, ← Real.exp_nat_mul]
    congr 1; push_cast; field_simp
  have hdenom_le : 72 * ((m : ℝ) * (M + 1) + 1) * (t : ℝ) ^ 2 + 1 ≤
      (288 * (M + 2) + 1) * (m : ℝ) * Real.exp (Real.log (N : ℝ) / (m : ℝ)) := by
    have ht_sq : (t : ℝ) ^ 2 ≤ 4 * r ^ 2 := by
      have ht_nn : (0 : ℝ) ≤ t := Nat.cast_nonneg t
      nlinarith
    have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm_pos
    have hmp : (m : ℝ) * (M + 1) + 1 ≤ (m : ℝ) * (M + 2) := by nlinarith
    have hmul1 : 72 * ((m : ℝ) * (M + 1) + 1) * (t : ℝ) ^ 2 ≤ 72 * ((m : ℝ) * (M + 2)) * (4 * r ^ 2) :=
      mul_le_mul (by linarith) ht_sq (sq_nonneg _) (by positivity)
    have h1_le : (1 : ℝ) ≤ (m : ℝ) * r ^ 2 := by nlinarith
    rw [← hr_sq]
    linarith
  have hAm_eq : A ^ m = Real.exp (-(m : ℝ) * L_A) := by
    have h1 : A = Real.exp (-L_A) := by
      rw [hLA_eq, Real.log_div (by norm_num) (ne_of_gt hA_pos), Real.log_one, zero_sub, neg_neg, Real.exp_log hA_pos]
    rw [h1, ← Real.exp_nat_mul]
    congr 1; ring
  have hexp_bound : (m : ℝ) * L_A + Real.log (N : ℝ) / (m : ℝ) ≤ 2 * Real.sqrt L_A * u + L_A := by
    have h1 : (m : ℝ) * L_A ≤ u * Real.sqrt L_A + L_A := by
      have hm1 := mul_le_mul_of_nonneg_right hm_le hLA_pos.le
      have hsimp : u / Real.sqrt L_A * L_A = u * Real.sqrt L_A := by
        have hsq : Real.sqrt L_A ^ 2 = L_A := Real.sq_sqrt hLA_pos.le
        field_simp; nlinarith [hsq]
      linarith
    have h2 : Real.log (N : ℝ) / (m : ℝ) ≤ u * Real.sqrt L_A := by
      rw [div_le_iff₀ hmR_pos]
      have hmul := mul_le_mul_of_nonneg_left hm_ge (mul_nonneg (by linarith : 0 ≤ u) hsqLA_pos.le)
      have hsimp : u * Real.sqrt L_A * (u / Real.sqrt L_A) = u ^ 2 := by field_simp
      rw [hsimp, hu_sq] at hmul
      linarith
    linarith
  have hm_le_cu : (m : ℝ) ≤ (1 / Real.sqrt L_A + 1) * u := by
    have : u / Real.sqrt L_A + 1 ≤ u / Real.sqrt L_A + u := by linarith
    have : u / Real.sqrt L_A + u = (1 / Real.sqrt L_A + 1) * u := by ring
    linarith
  have hK0_exp : (288 * (M + 2) + 1) * (m : ℝ) * Real.exp L_A ≤ Real.exp (δ * u) := by
    have hexpL : Real.exp L_A = 1 / A := by rw [hLA_eq, Real.exp_log (div_pos (by norm_num) hA_pos)]
    let K0 : ℝ := (288 * (M + 2) + 1) * (1 / A) * (1 / Real.sqrt L_A + 1)
    have h1 : (288 * (M + 2) + 1) * (m : ℝ) * Real.exp L_A ≤ K0 * u := by
      rw [hexpL]; dsimp [K0]
      have hpos : 0 ≤ (288 * (M + 2) + 1) * (1 / A) := by positivity
      have := mul_le_mul_of_nonneg_left hm_le_cu hpos
      linarith
    have h2 : δ * u / 2 ≤ Real.exp (δ * u / 2) := by linarith [Real.add_one_le_exp (δ * u / 2)]
    have h3 : (δ * u / 2) ^ 2 ≤ Real.exp (δ * u) := by
      have hsq : Real.exp (δ * u / 2) ^ 2 = Real.exp (δ * u) := by
        rw [sq, ← Real.exp_add]; ring_nf
      rw [← hsq]
      exact pow_le_pow_left₀ (by positivity) h2 2
    have h4 : K0 * u ≤ (δ * u / 2) ^ 2 := by
      have h8 : 4 * K0 ≤ δ ^ 2 * u := by
        have := (div_le_iff₀ (sq_pos_of_pos hδ_pos)).mp hu_big
        linarith
      have hmul := mul_le_mul_of_nonneg_right h8 (by linarith : (0 : ℝ) ≤ u)
      linarith
    linarith
  have hden_pos : (0 : ℝ) < 72 * ((m : ℝ) * (M + 1) + 1) * (t : ℝ) ^ 2 + 1 := by positivity
  rw [le_div_iff₀ hden_pos]
  calc (N : ℝ) * Real.exp (-C * u) * (72 * ((m : ℝ) * (M + 1) + 1) * (t : ℝ) ^ 2 + 1)
      ≤ (N : ℝ) * Real.exp (-C * u) * ((288 * (M + 2) + 1) * (m : ℝ) * Real.exp (Real.log (N : ℝ) / (m : ℝ))) := by
        gcongr
    _ = (N : ℝ) * ((288 * (M + 2) + 1) * (m : ℝ) * Real.exp L_A) *
          Real.exp (-C * u - L_A + Real.log (N : ℝ) / (m : ℝ)) := by
        have hexp_split : Real.exp (-C * u) * Real.exp (Real.log (N : ℝ) / (m : ℝ)) =
            Real.exp L_A * Real.exp (-C * u - L_A + Real.log (N : ℝ) / (m : ℝ)) := by
          rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
        linear_combination (N : ℝ) * (288 * (M + 2) + 1) * (m : ℝ) * hexp_split
    _ ≤ (N : ℝ) * Real.exp (δ * u) * Real.exp (-C * u - L_A + Real.log (N : ℝ) / (m : ℝ)) := by
        gcongr
    _ = (N : ℝ) * Real.exp (-(2 * Real.sqrt L_A * u + L_A) + Real.log (N : ℝ) / (m : ℝ)) := by
        rw [mul_assoc, ← Real.exp_add]
        congr 2; rw [hδ_eq]; ring
    _ ≤ (N : ℝ) * Real.exp (-(m : ℝ) * L_A) := by
        gcongr; linarith [hexp_bound]
    _ = (N : ℝ) * A ^ m := by rw [hAm_eq]

/-- Asymptotic Behrend-type bound for any `BlockParams`:
for every `C > 2 * √(log(1 / (areaFormula P.k - P.eps)))`, eventually
`N * exp(-C * √(log N)) ≤ addRothNumber (Finset.Icc 1 N)`. -/
theorem roth_asymptotic_of_block (P : BlockParams) (C : ℝ)
    (hC : 2 * Real.sqrt (Real.log (1 / (areaFormula P.k - P.eps))) < C) :
    ∃ N0 : ℕ, ∀ N : ℕ, N0 ≤ N →
      (N : ℝ) * Real.exp (-C * Real.sqrt (Real.log N)) ≤
        (addRothNumber (Finset.Icc 1 N) : ℝ) := by
  let A : ℝ := areaFormula P.k - P.eps
  have hA_pos : 0 < A := by
    have hk_lo := P.hk_lo; have hk_hi := P.hk_hi; have hk_pos := P.k_pos
    have h1 : 1 / (16 * P.k) ≤ 1 / 8 := by
      rw [div_le_iff₀ (by positivity : (0 : ℝ) < 16 * P.k)]; linarith
    dsimp [A]; unfold areaFormula; linarith [P.heps_hi]
  have hA_lt_third : A < 1 / 3 := areaFormula_lt_inv_e P
  have hinv_gt_3 : (3 : ℝ) < 1 / A := by rw [lt_div_iff₀ hA_pos]; linarith
  let L_A : ℝ := Real.log (1 / A)
  have hLA_pos : 0 < L_A := Real.log_pos (by linarith)
  let δ : ℝ := C - 2 * Real.sqrt L_A
  have hδ_pos : 0 < δ := by dsimp [δ, L_A, A]; linarith
  have hM_nn : 0 ≤ P.M := by unfold BlockParams.M; positivity
  let K0 : ℝ := (288 * (P.M + 2) + 1) * (1 / A) * (1 / Real.sqrt L_A + 1)
  let u0 : ℝ := max 1 (4 * K0 / δ ^ 2)
  let N0 : ℕ := max 3 (⌈Real.exp (u0 ^ 2)⌉₊ + 1)
  refine ⟨N0, fun N hN => ?_⟩
  have hN_ge_3 : 3 ≤ N := le_trans (le_max_left _ _) hN
  have hNR : (3 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN_ge_3
  have hN_pos : (0 : ℝ) < (N : ℝ) := by linarith
  have hN_gt_exp : Real.exp (u0 ^ 2) < (N : ℝ) := by
    have h1 : ⌈Real.exp (u0 ^ 2)⌉₊ + 1 ≤ N := le_trans (le_max_right _ _) hN
    have h2 : Real.exp (u0 ^ 2) ≤ (⌈Real.exp (u0 ^ 2)⌉₊ : ℝ) := Nat.le_ceil _
    have h3 : (⌈Real.exp (u0 ^ 2)⌉₊ : ℝ) + 1 ≤ (N : ℝ) := by exact_mod_cast h1
    linarith
  have hlogN_gt : u0 ^ 2 < Real.log (N : ℝ) := by
    have := Real.log_lt_log (Real.exp_pos _) hN_gt_exp
    rwa [Real.log_exp] at this
  have hlogN_pos : 0 < Real.log (N : ℝ) := lt_of_le_of_lt (sq_nonneg u0) hlogN_gt
  let u : ℝ := Real.sqrt (Real.log (N : ℝ))
  have hu_ge_u0 : u0 ≤ u := by
    have hu0_nn : 0 ≤ u0 := le_trans (by norm_num) (le_max_left _ _)
    exact (Real.le_sqrt hu0_nn hlogN_pos.le).mpr hlogN_gt.le
  have hu_ge_1 : 1 ≤ u := le_trans (le_max_left _ _) hu_ge_u0
  have hu_big : 4 * K0 / δ ^ 2 ≤ u := le_trans (le_max_right _ _) hu_ge_u0
  have hu_sq : u ^ 2 = Real.log (N : ℝ) := Real.sq_sqrt hlogN_pos.le
  let m : ℕ := ⌊u / Real.sqrt L_A⌋₊ + 1
  have hm_pos : 0 < m := Nat.succ_pos _
  have hsqLA_pos : 0 < Real.sqrt L_A := Real.sqrt_pos.mpr hLA_pos
  have hm_ge : u / Real.sqrt L_A ≤ (m : ℝ) := by
    dsimp [m]; push_cast; exact (Nat.lt_floor_add_one _).le
  have hm_le : (m : ℝ) ≤ u / Real.sqrt L_A + 1 := by
    dsimp [m]; push_cast
    have := Nat.floor_le (div_nonneg (by linarith : (0 : ℝ) ≤ u) hsqLA_pos.le)
    linarith
  let r : ℝ := (N : ℝ) ^ (1 / (2 * (m : ℝ)))
  have hr_ge_1 : 1 ≤ r := Real.one_le_rpow (by linarith) (by positivity)
  let t : ℕ := ⌊r⌋₊ + 1
  have ht_pos : 0 < t := Nat.succ_pos _
  have ht_gt_r : r < (t : ℝ) := by dsimp [t]; push_cast; exact Nat.lt_floor_add_one r
  have ht_le_2r : (t : ℝ) ≤ 2 * r := by
    dsimp [t]; push_cast
    have := Nat.floor_le (by linarith : (0 : ℝ) ≤ r)
    linarith
  have hNt : N < (t ^ 2) ^ m := by
    have h1 : (N : ℝ) = (r ^ 2) ^ m := by
      dsimp [r]
      rw [← Real.rpow_natCast, ← Real.rpow_natCast, ← Real.rpow_mul hN_pos.le, ← Real.rpow_mul hN_pos.le]
      have hexp : 1 / (2 * (m : ℝ)) * (2 : ℕ) * (m : ℕ) = 1 := by
        have hmR : (0 : ℝ) < m := by exact_mod_cast hm_pos
        push_cast; field_simp
      rw [hexp, Real.rpow_one]
    have h2 : (r ^ 2) ^ m < (((t : ℝ) ^ 2) ^ m) := by
      exact pow_lt_pow_left₀ (pow_lt_pow_left₀ ht_gt_r (by linarith) (by norm_num)) (by positivity) hm_pos.ne'
    have h3 : (N : ℝ) < (((t ^ 2) ^ m : ℕ) : ℝ) := by push_cast; linarith
    exact_mod_cast h3
  have hbase := roth_of_block_params P hm_pos ht_pos hNt
  have halg := asymptotic_exp_algebra (A := A) (M := P.M) (C := C) (δ := δ) (u := u) (L_A := L_A)
    hA_pos hM_nn rfl hLA_pos rfl hδ_pos hN_pos hu_ge_1 hu_sq hm_pos hm_ge hm_le ht_le_2r hu_big
  exact le_trans halg hbase

/-- Main Theorem 1 (Natural-log Behrend constant):
For every `C > 2 * √(log((12 + 2 * √6) / 5)) ≈ 2.2070934`,
eventually `r_3(N) ≥ N * exp(-C * √(log N))`. -/
theorem behrend_constant_optimal_2band (C : ℝ)
    (hC : 2 * Real.sqrt (Real.log ((12 + 2 * Real.sqrt 6) / 5)) < C) :
    ∃ N0 : ℕ, ∀ N : ℕ, N0 ≤ N →
      (N : ℝ) * Real.exp (-C * Real.sqrt (Real.log N)) ≤
        (addRothNumber (Finset.Icc 1 N) : ℝ) := by
  let A_star : ℝ := 5 / (12 + 2 * Real.sqrt 6)
  have hAstar_pos : 0 < A_star := by dsimp [A_star]; positivity
  have hinv_eq : 1 / A_star = (12 + 2 * Real.sqrt 6) / 5 := by dsimp [A_star]; field_simp
  have hlog_pos : 0 < Real.log (1 / A_star) := by
    rw [hinv_eq]
    apply Real.log_pos
    have : (0 : ℝ) < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
    linarith
  have hC_pos : 0 < C := lt_trans (mul_pos (by norm_num) (Real.sqrt_pos.mpr (by rwa [← hinv_eq]))) hC
  have hC2_gt : Real.log (1 / A_star) < (C / 2) ^ 2 := by
    have h1 : Real.sqrt (Real.log (1 / A_star)) < C / 2 := by rw [hinv_eq]; linarith
    have h2 := pow_lt_pow_left₀ h1 (Real.sqrt_nonneg _) (by norm_num : 2 ≠ 0)
    rwa [Real.sq_sqrt hlog_pos.le] at h2
  have hexp_lt : Real.exp (-((C / 2) ^ 2)) < A_star := by
    have h1 : 1 / A_star < Real.exp ((C / 2) ^ 2) := by
      have := Real.exp_lt_exp.mpr hC2_gt
      rwa [Real.exp_log (div_pos (by norm_num) hAstar_pos)] at this
    rw [Real.exp_neg]
    have h2 : (Real.exp ((C / 2) ^ 2))⁻¹ < (1 / A_star)⁻¹ :=
      inv_strictAnti₀ (div_pos (by norm_num) hAstar_pos) h1
    simpa using h2
  let eps : ℝ := min (1 / 48) ((A_star - Real.exp (-((C / 2) ^ 2))) / 2)
  have heps_pos : 0 < eps := lt_min (by norm_num) (by linarith)
  have heps_hi : eps ≤ 1 / 48 := min_le_left _ _
  have hAeps_gt : Real.exp (-((C / 2) ^ 2)) < A_star - eps := by
    have : eps ≤ (A_star - Real.exp (-((C / 2) ^ 2))) / 2 := min_le_right _ _
    linarith
  have hk_b := optimal_k_bounds
  let P : BlockParams := ⟨Real.sqrt 6 / 4, eps, hk_b.1, hk_b.2, heps_pos, heps_hi⟩
  have hPA : areaFormula P.k - P.eps = A_star - eps := by
    dsimp [P, A_star]; rw [areaFormula_optimal]
  have hC_P : 2 * Real.sqrt (Real.log (1 / (areaFormula P.k - P.eps))) < C := by
    rw [hPA]
    have hAeps_pos : 0 < A_star - eps := lt_trans (Real.exp_pos _) hAeps_gt
    have hinv_lt : 1 / (A_star - eps) < Real.exp ((C / 2) ^ 2) := by
      have h1 := inv_strictAnti₀ (Real.exp_pos _) hAeps_gt
      rwa [← Real.exp_neg, neg_neg, ← one_div] at h1
    have hlog_lt : Real.log (1 / (A_star - eps)) < (C / 2) ^ 2 := by
      have := Real.log_lt_log (div_pos (by norm_num) hAeps_pos) hinv_lt
      rwa [Real.log_exp] at this
    have hsqrt_lt : Real.sqrt (Real.log (1 / (A_star - eps))) < C / 2 := by
      rw [Real.sqrt_lt' (by linarith)]
      exact hlog_lt
    linarith
  exact roth_asymptotic_of_block P C hC_P

/-- Main Theorem 2 (Base-2 Behrend constant `C_4c`):
For every `C > 2 * √(log₂((12 + 2 * √6) / 5)) ≈ 2.6509893444`,
eventually `r_3(N) ≥ N * 2^(-C * √(log₂ N))`. -/
theorem behrend_constant_optimal_2band_base2 (C : ℝ)
    (hC : 2 * Real.sqrt (Real.logb 2 ((12 + 2 * Real.sqrt 6) / 5)) < C) :
    ∃ N0 : ℕ, ∀ N : ℕ, N0 ≤ N →
      (N : ℝ) * (2 : ℝ) ^ (-C * Real.sqrt (Real.logb 2 N)) ≤
        (addRothNumber (Finset.Icc 1 N) : ℝ) := by
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  let C_nat : ℝ := C * Real.sqrt (Real.log 2)
  have hC_nat : 2 * Real.sqrt (Real.log ((12 + 2 * Real.sqrt 6) / 5)) < C_nat := by
    have h1 := mul_lt_mul_of_pos_right hC (Real.sqrt_pos.mpr hlog2_pos)
    have h2 : 2 * Real.sqrt (Real.logb 2 ((12 + 2 * Real.sqrt 6) / 5)) * Real.sqrt (Real.log 2) =
        2 * Real.sqrt (Real.log ((12 + 2 * Real.sqrt 6) / 5)) := by
      rw [mul_assoc, ← Real.sqrt_mul (Real.logb_nonneg (by norm_num) (by
        have : (0 : ℝ) < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num); linarith))]
      rw [Real.logb, div_mul_cancel₀ _ (ne_of_gt hlog2_pos)]
    dsimp [C_nat]; linarith
  obtain ⟨N0, hN0⟩ := behrend_constant_optimal_2band C_nat hC_nat
  refine ⟨max N0 2, fun N hN => ?_⟩
  have hN_ge_N0 : N0 ≤ N := le_trans (le_max_left _ _) hN
  have hN_ge_2 : 2 ≤ N := le_trans (le_max_right _ _) hN
  have hlogN_nn : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg (by exact_mod_cast (by omega : 1 ≤ N))
  have hpow_eq : (2 : ℝ) ^ (-C * Real.sqrt (Real.logb 2 N)) =
      Real.exp (-C_nat * Real.sqrt (Real.log N)) := by
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
    congr 1
    dsimp [C_nat]
    rw [Real.logb, Real.sqrt_div hlogN_nn]
    have hsq : Real.sqrt (Real.log 2) ^ 2 = Real.log 2 := Real.sq_sqrt hlog2_pos.le
    have hsq_ne : Real.sqrt (Real.log 2) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hlog2_pos)
    field_simp
    rw [hsq]; ring
  rw [hpow_eq]
  exact hN0 N hN_ge_N0

/-- Explicit rational witness theorem (`k = 49 / 80`, exact area `6959 / 23520 > 73 / 250`). -/
theorem areaFormula_rational_49_80 :
    areaFormula (49 / 80) = 6959 / 23520 ∧ (73 : ℝ) / 250 < areaFormula (49 / 80) := by
  unfold areaFormula
  constructor <;> norm_num

end MainTheorems

end

end BehrendOptimal

#print axioms BehrendOptimal.behrend_constant_optimal_2band
#print axioms BehrendOptimal.behrend_constant_optimal_2band_base2
#print axioms BehrendOptimal.areaFormula_rational_49_80

