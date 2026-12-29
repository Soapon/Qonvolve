# Phase diagram

**Command**

```powershell
qonvolve run  --config configs/exp-phase-diagram.yaml   # add --quick for the reduced grid
qonvolve plot --config configs/exp-phase-diagram.yaml
```

**Configuration:** [`configs/exp-phase-diagram.yaml`](https://github.com/Soapon/qonvolve/blob/main/configs/exp-phase-diagram.yaml) —
N = 9; ideal panels on a 17 × 33 (h1, h2) grid; the three noise presets on
a coarser 9 × 17 grid via the exact density-matrix simulator
(Gauss–Hermite-averaged amplitude miscalibration).

![Phase diagram](../figures/exp-phase-diagram.png)

*The phase diagram as seen by each classifier at N = 9. Top row (ideal):
the trained QCNN, the error-tolerant (ET) QCNN, and the exact string order
parameter. Bottom row: the ET-QCNN under each noise preset. Input ground
states are exact at every point; noise acts on the circuit only.
Regenerate with the command above.*

**Interpretation.** The ET-QCNN and the string order parameter agree on
the SPT lobe: high output around the cluster point, falling off into the
paramagnet (large h1, positive h2) and the antiferromagnet (h2 ≲ −1). The
trained QCNN — trained only on the h2 = 0 line, exactly as in Cong et
al. — separates SPT from paramagnet across the whole plane but stays
*bright over the AFM phase*: nothing in the training line forces the
multiscale-string-order solution, and gradient descent finds a function
that fits the line without rejecting AFM (docs/decisions.md, D10). Under
the noise presets the ET-QCNN keeps the qualitative structure with reduced
contrast; the preset ordering (tsai2025-projected > evered2023 >
graham2022) follows their entangling-gate error rates.
