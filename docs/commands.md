# Command-line reference

All commands are subcommands of `qonvolve` (installed by `pip install -e .`).
Every command reads one YAML configuration from `configs/` and writes under
`results/` (data) or `docs/figures/` (figures). `--quick` applies the
config's `quick:` override block.

## `precompute-grid`

Diagonalizes and caches ground states on an (h1, h2) grid.

```powershell
qonvolve precompute-grid --config configs\grid-n9.yaml
```

Expected output (abridged):

```text
[50/561] N=9 h1=+0.100 h2=-0.100 E=-9.3252 <S>=+0.972
...
[561/561] N=9 h1=+1.600 h2=+1.600 E=-27.5883 <S>=+0.003
cached 561 ground states for N=9
```

## `train-qcnn`

Trains the QCNN on the h2 = 0 line (Cong et al. protocol) and saves the
parameters plus training diagnostics.

```powershell
qonvolve train-qcnn --config configs\train-n9.yaml
```

Expected output:

```text
trained: loss=0.03441 train-accuracy=0.925
saved results\qcnn-trained-n9.npz
```

## `compile-report`

Compiles a circuit under each configured gate-set/connectivity option,
verifies unitary equivalence, prints and saves the table.

```powershell
qonvolve compile-report --config configs\compile-report-etqcnn.yaml
```

Expected output:

```text
option                      cz   ccz  glob    rz  move  depth        us
fixed                      155     0   254   371     0    776   3262.77
transport                   56     0    78   108    42    283   9356.85
transport+ccz               20     6    16    16    11     65   2350.65
saved results/compile-report-etqcnn-n15.npz (verified equivalent)
```

## `run`

Runs the experiment named by the config's `experiment:` key.

```powershell
qonvolve run --config configs\exp-noise-sweep.yaml          # full size
qonvolve run --config configs\exp-noise-sweep.yaml --quick  # reduced
```

Expected output (noise-sweep):

```text
noise-sweep: scale 0.0316 (1/13)
...
noise-sweep: scale 31.6 (13/13)
saved results\exp-noise-sweep.npz
```

## `plot`

Draws the experiment's figure from its saved result — never recomputes.

```powershell
qonvolve plot --config configs\exp-noise-sweep.yaml
```

Expected output:

```text
saved docs\figures\exp-noise-sweep.png
```

## Full reproduction

```powershell
.\scripts\reproduce.ps1          # everything, full size
.\scripts\reproduce.ps1 -Quick   # everything, reduced, < 10 minutes
```
