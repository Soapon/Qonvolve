# Sample complexity

**Command**

```powershell
qonvolve run  --config configs/exp-sample-complexity.yaml
qonvolve plot --config configs/exp-sample-complexity.yaml
```

**Configuration:** [`configs/exp-sample-complexity.yaml`](https://github.com/Soapon/qonvolve/blob/main/configs/exp-sample-complexity.yaml) —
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
toward the boundary. Noise shifts both curves up — multiplicatively, since
it attenuates the signal p toward 1/2 — and the QCNN's relative advantage
survives. Caveat stated plainly: at d = 1 and N = 15 the separation is
modest (Cong et al.'s exponential-in-depth separation needs deeper
networks and longer chains than exact simulation reaches); the measured
finite-size advantage and its noise-robustness are the honest result.
