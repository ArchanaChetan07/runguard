# The residual rules on OLMo: tuned, scored on held-out series, not shipped

`Config.small_run()` has had the residual rules since [detector_v2.md](detector_v2.md), and the
LR-change hold since [detector_lr_hold.md](detector_lr_hold.md). `Config.default()` is the preset
calibrated on OLMo pretraining. Before this change it had neither, because neither was tuned for that
regime. This document records the attempt to tune them for OLMo and why it failed. **`Config.default()`
keeps both off.** Its behaviour is unchanged from the published detector.

## Tuning (OLMo-1B calibration split only)

`examples/tune_default.py` tuned the rules on the split the `olmo1b` tail calibrators were fitted on:
OLMo-1B optimizer steps 10k–250k. It used spikewatch's definition of that split, every stream
position before the series first passes step 250,000, monitored from step 10,000. The detector got
what RunGuard would see: the loss every step, the five optimizer statistics every 10 steps, and the
learning rate. The LR-change hold was on.

OLMo pretraining has real loss spikes, so alarm events within 100 steps before or 200 steps after a
labelled episode were not counted. The episodes are spikewatch's major and minor ones
(`spikewatch.labels.label_tiers`): 8 major and 1 minor here. That left 239,520 counted steps.

- **The e-detector alone** raised 7 alarm events there, with or without the hold.
- **Design target:** 0.05 per 1000 steps allows 11 events.
- **Tuned thresholds:** reaching 11 events with the same order as before (fast path first, then
  CUSUM) gave `fast_sigma` 13.41 and `cusum_h` 27.66. These are close to `small_run()`'s 14.40 and
  28.29.

Source: `results/detector-default/tuning.json`, from a fresh clone of `0223a9e`.

## Held-out scoring (once, thresholds fixed beforehand)

The thresholds were written into `Config.default()` and committed (`e3e1797`) before any held-out
series was read. `examples/eval_default.py` then scored the series once, from a fresh clone of that
commit:
- OLMo-1B after its calibration split, with the detector running over the whole series so its state
  at the split is what training would have;
- OLMo-7B;
- OLMo-1.7-7B.

It scored the e-detector only, because the policy's loss-excursion rule is the rule that labels the
episodes.

| series | counted steps | major spikes | false alarm events, published (per 1000 steps, 95% CI) | false alarm events, with rules + hold | spikes detected, published / with rules |
|---|---|---|---|---|---|
| OLMo-1B (held-out part) | 396,539 | 0 | 18: 0.045 (0.027-0.072) | 54: 0.136 (0.102-0.178) | n/a |
| OLMo-7B | 555,635 | 8 | 27: 0.049 (0.032-0.071) | 361: 0.650 (0.584-0.720) | 6 / 7 |
| OLMo-1.7-7B | 442,607 | 63 | 27: 0.061 (0.040-0.089) | 630: 1.423 (1.314-1.539) | 46 / 62 |

The rules catch more real spikes: 62 of 63 on OLMo-1.7-7B, against 46. But they raise false alarms 3
to 23 times more often than the published detector. On the 7B series that is 13 to 28 times the design
target. Thresholds set on one 1B run's residual extremes do not carry over to larger models, whose
residuals have heavier tails.

## Decision

`Config.default()` keeps the rules and the hold off. No other threshold was tried, because choosing
one after seeing the held-out series would tune on them. These series are now spent for this purpose:
a future attempt needs new held-out data.

`Config.small_run()` is not affected. Its rules were tuned and evaluated on the small-model runs
([detector_v2.md](detector_v2.md)), with the same caveat: they are untested on models larger than
about 1 million parameters. Calibrate and measure on your own runs in shadow mode before relying on
any rate.

Reproduce (with a spikewatch checkout holding `data/processed/OLMo-*.parquet`; the files' SHA-256 are
in the JSON):

```
git checkout 0223a9e && python examples/tune_default.py --spikewatch ../spikewatch
git checkout e3e1797 && python examples/eval_default.py --spikewatch ../spikewatch
```
