# Sample complexity

**Command**

```powershell
qonvolve run  --config configs/exp-sample-complexity.yaml
qonvolve plot --config configs/exp-sample-complexity.yaml
```

**Configuration:** [`configs/exp-sample-complexity.yaml`](https://github.com/Soapon/Qonvolve/blob/main/configs/exp-sample-complexity.yaml) —
N = 15, h1 approaching the critical point h1 = J along h2 = 0. For each
point: the expectation value of the ET-QCNN output and of the directly
measured string order parameter, ideal and under `evered2023`, converted
to the shots needed for a 95%-confidence phase decision via Cong et al.
Eq. (4): M = 1.96² / (arcsin√p − arcsin√½)², p = (⟨O⟩+1)/2.

![Sample complexity](../figures/exp-sample-complexity.png)

*Shots needed to identify the phase at 95% confidence, approaching the
transition. Solid: ideal; dashed: under the evered2023 preset. Exact
input states; noise acts on the measurement circuit only.*

**Interpretation.** Both methods need more shots as the boundary
approaches (the signal shrinks while projection noise is maximal); the
QCNN curve sits below the string-order curve because its output is a sum
of many string operators measured simultaneously and decays more slowly
toward the boundary. Measured numbers (full run): at h1 = 0.5 the QCNN
needs 11 shots vs 22 for the string order parameter (2.0×); at h1 = 0.95,
62 vs 532 (8.5×). Under the `evered2023` preset both curves shift up
(noise attenuates the signal toward p = 1/2) but the ratio is preserved:
71 vs 680 (9.6×) at h1 = 0.95 — today's noise does not erase the QCNN's
sample-complexity advantage. Caveat: Cong et al.'s advantage is
exponential in *depth*; at d = 1 and N = 15 what we measure is its
finite-size seed, a roughly 10× factor near the boundary.
