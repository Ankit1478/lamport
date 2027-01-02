# Apple M6 · one 12-core GPU · resident BF16

The [machine file](../../machines/m6-12-bf16.yaml) describes a single 24 GiB
M6 running MLX on a 14-inch MacBook Pro (`Mac18,1`). The best measured dense
rate was **18.907 TFLOP/s** on `gemm-3072`. A reduction over 512 MiB read
**144.58 GB/s** of logical input, **85.05%** of the
[170 GB/s Apple specifies](https://support.apple.com/en-us/148300) for the 24 GB
configuration. The working set budget is 19,069,665,280 bytes. The three held-out
projection checks are 14.1%, 24.6% and 24.3% optimistic, reported as measured.
The base M4 (#486) saw 20.1%, 63.0% and 41.8%.

The method is the [M4 Pro profile's](../m4_pro_bf16/README.md) (#371), with the
launcher and its gate from the [base M4's](../m4_bf16/README.md) (#486). Read those
for the suite, the statistics, the efficiency definitions and the limits of what an
input-read rate means. The suite, the timed operations, the reduction, the YAML
checks and the sensitivity tests are imported from there, not copied.

What differs here:

- The host asserts are for the M6, and the trust check uses Apple's figure for the
  24 GB model. The 16 GB model is specified at 153 GB/s. The specification only
  enters the comparison, never the machine calculation.
- Apple lists a Neural Accelerator in each M6 GPU core. The capture times whatever
  kernels MLX 0.32.5 selects and doesn't record which hardware ran them. Small
  projections reach a much lower share of the best rate (decode 0.435) than on the
  M4 (0.762), while the decode rate itself is higher.

## Conditions and irregular samples

Captured on 2027-01-01 on AC power with macOS 27.0 (26A8425), no Low Power Mode and
no thermal warning. The 1-minute load was 2.47, 2.34 and 1.56 at the three starts.
The browser was closed. Terminal sessions and background services stayed open.

- **Start 3 began slowly.** Its first two cases, `decode-down` and `prefill-qkv`,
  ran at 3.11 and 11.69 TFLOP/s, against 7.60–7.89 and 16.10–16.23 in the other
  starts. `prefill-qkv` sped up throughout its samples. That would fit a GPU raising
  its clock after the 30 s pause, but no clock was recorded, so the cause is not
  established. All samples are kept. The median of the three starts limits the
  effect: starts 1 and 2 alone give decode efficiencies of 0.437 and 0.439, and the
  file has 0.435.
- **One trial came first.** Three captures on battery, under load, tested the scripts
  before this set. They failed the gate and were not used. This is the first set that
  passed it, and no setting changed in between.

## Verify without Apple hardware

Run from a Lamport checkout with its development environment installed.

```sh
exp=experiments/m6_bf16
uv run --no-sync python "$exp/replay.py"
uv run --no-sync python "$exp/checks.py"
uv run --no-sync lamport check machines/m6-12-bf16.yaml
uv run --no-sync python experiments/hackathon/score.py machine machines/m6-12-bf16.yaml
```

`replay.py` prints every rate per start, the three projection checks and the
comparison with Apple's figure.

## Remeasure into an empty directory

On AC power, with other applications closed.

```sh
exp=experiments/m6_bf16
work="$(mktemp -d)"
uv venv --python 3.12 "$work/env"
uv pip install --python "$work/env/bin/python" mlx==0.32.5
"$work/env/bin/python" "$exp/run.py" -o "$work"
uv run --no-sync python "$exp/replay.py" --raw "$work" --summary-only
```

New runs need not reproduce the exact medians. Performance varies with power,
temperature and other processes. The captures report host elapsed time and do not
measure clock state or hardware counters.
