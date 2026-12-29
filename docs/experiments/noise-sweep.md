# Noise-scale sweep

**Command**

```powershell
qonvolve run  --config configs/exp-noise-sweep.yaml
qonvolve plot --config configs/exp-noise-sweep.yaml
```

**Configuration:** [`configs/exp-noise-sweep.yaml`](https://github.com/Soapon/qonvolve/blob/main/configs/exp-noise-sweep.yaml) —
N = 15; every error rate of the `evered2023` preset multiplied by a scale
factor swept from 0.03 to 30; classification margin y(SPT) − y(para)
between a deep-SPT point (h1 = 0.4) and a paramagnetic point (h1 = 1.6) on
h2 = 0, for the ET-QCNN and the direct string-order measurement under the
same noise and shot budget (Monte Carlo trajectories).

![Noise sweep](../figures/exp-noise-sweep.png)

*Classification margin vs noise scale. Dotted horizontals: ideal values.
Dashed verticals: where each preset's CZ error sits on this axis. The
dash-dotted line maps Zapletal et al.'s input-error threshold
p_th = 0.054 onto the scale axis through the schedule's effective
per-bit flip probability (first-order estimate; see
`effective_bitflip_probability`). Exact input states; noisy circuit.*

**Interpretation.** At today's best published rates (scale 1,
`evered2023`) the margin survives largely intact; it collapses roughly an
order of magnitude above today's rates, bracketing the `graham2022`-class
numbers. At N = 15 with the depth-1 network the ET-QCNN margin tracks the
string-order margin closely — the quantum part is two CZ layers, so both
observables see similar exposure. The QCNN's advantage is not raw margin
but sample complexity near the boundary (see that experiment). The
threshold marker is a scalar mapping of a different quantity (input-state
noise vs circuit noise) and is drawn as orientation, not as a prediction.
