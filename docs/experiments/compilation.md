# Compilation choices

**Command**

```powershell
qonvolve run  --config configs/exp-compilation.yaml
qonvolve plot --config configs/exp-compilation.yaml
# native-gate count tables:
qonvolve compile-report --config configs/compile-report-qcnn.yaml
qonvolve compile-report --config configs/compile-report-etqcnn.yaml
```

**Configuration:** [`configs/exp-compilation.yaml`](https://github.com/Soapon/qonvolve/blob/main/configs/exp-compilation.yaml) —
N = 9 noisy comparison (exact density matrix, `evered2023` scaled) of the
ET-QCNN compiled four ways: constant-depth form on the fixed array, and
the unitary (deferred-measurement) form on fixed/CZ-only,
transport/CZ-only, and transport/native-CCZ. Count tables at N = 15 come
from the `compile-report` commands.

![Compilation choices](../figures/exp-compilation.png)

*Left: native entangling-gate counts and schedule durations per option.
Right: noisy classification margin per option vs noise scale. Exact input
states; noisy circuit.*

**Interpretation.** Three findings. (1) **Constant depth wins:** the
constant-depth form keeps the largest margin at every noise scale — the
unitary form implements the identical ideal map with far more exposed
gates. (2) **Native CCZ pays:** for the unitary form, keeping the X-basis
Toffolis as native CCZ cuts the entangling count dramatically versus
CZ-only decomposition (at N = 15: 20 CZ + 6 CCZ vs 155 CZ on the fixed
array) and shortens the schedule several-fold. (3) **Transport trades
gates for time:** it removes SWAP overhead but each rearrangement costs
~200 µs, so for these shallow circuits the fixed array finishes sooner;
the pooling-induced long-range pairs are exactly where the two
connectivity models diverge.
