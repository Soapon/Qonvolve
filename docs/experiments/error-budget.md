# Error budget

**Command**

```powershell
qonvolve run  --config configs/exp-error-budget.yaml
qonvolve plot --config configs/exp-error-budget.yaml
```

**Configuration:** [`configs/exp-error-budget.yaml`](https://github.com/Soapon/qonvolve/blob/main/configs/exp-error-budget.yaml) —
the same sweep as the noise-scale experiment, but with exactly one noise
mechanism enabled at a time (plus the all-mechanisms reference curve),
ET-QCNN at N = 15.

![Error budget](../figures/exp-error-budget.png)

*Classification margin with one mechanism on at a time. The heavy dark
curve is the full model; the vertical dashed line is the preset as
published (scale 1). Exact input states; noisy circuit.*

**Interpretation.** This figure answers the project's second question:
*which error mechanism limits the QCNN*. Mechanisms whose single-mechanism
curve hugs the ideal margin at scale 1 are irrelevant today; the
mechanism(s) whose curve already bends at scale 1 dominate the full-model
damage. For the constant-depth ET-QCNN the schedule is short (two CZ
layers plus the measurement basis change), so mechanisms charged per
entangling gate and per readout — the Z-biased CZ errors, atom loss
(which reads out as |1⟩ and therefore directly corrupts X-basis bits),
and SPAM — matter far more than idle decoherence over the microsecond
schedule, whose curve stays flat until far above today's rates.
