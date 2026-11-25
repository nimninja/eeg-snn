# NeuroMorph Experiment 1: research summary

All numbers below are copied from files the pipeline wrote
([`results/exp1/results_table.md`](results/exp1/results_table.md),
[`results.json`](results/exp1/results.json)). Nothing was tuned on the test recordings. One run, one random seed,
one patient.

## Bottom line

* The hybrid **preserved** event-level detection and latency relative to the always-on CNN on the test
  recordings (2/2 seizures, 7.5 s mean latency) and kept window-level sensitivity at 0.949, identical to the CNN.
* It **eliminated 71.3% (SNN-small) and 89.1% (SNN-large) of CNN inference calls on the test recordings**
  with thresholds frozen on validation. The ">90%" research target was **not met** with the pre-registered
  validation-frozen thresholds, although validation itself showed 97.0% and 98.5%.
* The gap between validation and test is a **threshold-transfer failure**, not a sentinel failure to detect seizures:
  the sentinel fires far more often on some test recordings, mostly those with more high-frequency content.
* The hybrid does **not** reduce false alarms below the CNN's. The CNN baseline itself is weak on test
  (2.24 false alarms/hour, window precision 0.19), driven by a handful of artifact-heavy recordings.
* With only 2 test seizures (and 1 validation seizure), event-level sensitivity cannot discriminate between
  systems here. The architectural question is better read from the window-level and cost numbers.

## Main comparison (test recordings: 20 recordings, 18.8 h, 2 seizures, 98 ictal windows)

| Metric | CNN Only | SNN-small Only | Hybrid (SNN-small) | SNN-large Only | Hybrid (SNN-large) |
|---|---|---|---|---|---|
| Seizures detected | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| Event sensitivity | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| False alarms/hour | 2.24 | 9.67 | 2.24 | 10.04 | 2.24 |
| Detection latency (mean) | 7.5 s | 6.5 s | 7.5 s | 6.5 s | 7.5 s |
| AUROC (window) | 0.9907 | 0.9764 | 0.9791 | 0.9861 | 0.9823 |
| CNN inference calls | 33,802 | 0 | 9,718 | 0 | 3,699 |
| CNN computation reduction | 0% | n/a (no CNN) | 71.3% | n/a (no CNN) | 89.1% |
| CNN MACs | 5.27e11 | 0 | 1.52e11 | 0 | 5.77e10 |
| SNN synaptic ops (SOPs) | 0 | 1.57e9 | 1.57e9 | 1.99e10 | 1.99e10 |
| Frozen activation threshold | n/a | n/a | 0.0413 | n/a | 0.1000 |

Extended metrics (window sensitivity, specificity, precision, F1, balanced accuracy, AUPRC, confusion
matrices, validation table) are in `results/exp1/results_table.md`. Window level at each system's operating point:
CNN sensitivity 0.949 / specificity 0.9885 / precision 0.193; both hybrids 0.949 / 0.9885 / 0.193-0.195; SNN-small alone
0.918 / 0.945 / 0.047; SNN-large alone 0.949 / 0.948 / 0.050.

Validation (where the thresholds were chosen): hybrid event sensitivity 1/1, 0 false alarms, CNN calls 3.0% (small)
and 1.5% (large), i.e. 97.0% and 98.5% eliminated.

## Findings

### 1. Why 71-89% on test instead of 97-98%
At a fixed threshold the share of windows that trigger the CNN varies enormously by recording
(`per_record_diagnostics.csv`): SNN-small triggers on 0.5-5% of windows in the validation recordings and in
chb01_21/22/24, but on 49-84% of chb01_32/33/34/38/41/42. Across the 20 test recordings, trigger rate correlates with
high-frequency content of the normalised EEG (mean absolute sample-to-sample change; Spearman rho = 0.69 for
SNN-small, 0.79 for SNN-large). A delta encoder emits more events when there is more fast activity, so recordings with
more fast activity look "busier" to the sentinel. This is a correlational explanation; it has not been tested causally,
and no mitigation (for example per-recording adaptive encoder thresholds) was tried because that would be tuning on test.

A post-hoc description (explicitly **not** a result: it uses test labels): on the test recordings the hybrid with
SNN-small keeps the CNN's full window sensitivity up to 84.5% reduction (at threshold 0.1285) and SNN-large up to
94.1% (threshold 0.435); allowing 5% loss of window sensitivity gives 95.8% and 97.6% (`threshold/sweep_test_display_only_*.csv`,
figures 07-09). So the sentinels can support >90% savings, but a threshold frozen on three validation recordings did not
reach it.

### 2. The larger SNN
SNN-large separates seizures better than SNN-small (validation AUPRC 0.885 vs 0.761; test AUPRC 0.139 vs 0.104; test
AUROC 0.986 vs 0.976) and triggers the CNN 2.6x less (3,699 vs 9,718 calls). It costs 17x the parameters (21,506 vs 1,250),
7.6x the neurons (258 vs 34) and 12.7x the SOPs (294 k vs 23 k per second of EEG). In unweighted operation counts the
hybrid-large total is 7.8e10 against 1.5e11 for hybrid-small and 5.3e11 for the CNN alone, because the CNN dominates; this
sum mixes SOPs and MACs and is not an energy ranking. For an analog front end the larger network may be much harder to
build than its count suggests; that is outside what this experiment can say.

### 3. False alarms and the CNN baseline
The CNN alone raises 42 false alarms in 18.7 interictal hours (2.24/h). 366 of its 388 false-positive decisions come from
five artifact-heavy recordings (chb01_27, 29, 32, 34, 42), whose clipped-sample fraction is up to 1.1% and whose sample-to-sample variation
is 1.8-4.5x that of the validation recordings. Every hybrid configuration inherits the same false alarms (42), because the sentinel also
fires in those recordings; the hybrid did not filter or add any. The standalone SNNs raise about 4x more (181 and 188
false alarms, 9.7-10.0/h; precision 0.05). So the sentinel is a good *gate* for ictal windows but a poor *detector*,
which is the intended role.

### 4. The literal threshold rule is degenerate
The specified rule ("fewest CNN calls while maintaining event sensitivity") is satisfied on a single validation seizure by
thresholds of 0.9998 and 1.0000, keeping 0.02% of CNN calls. Applied to test these give 99.2% and 99.4% fewer
calls and still detect 2/2 seizures, but with 22.5-23.5 s latency (vs 7.5 s), window sensitivity 0.32-0.37 and window AUROC
0.65-0.68. That shows how little event sensitivity constrains the problem with so few events, and why I added a window-level
sensitivity floor (>= 95% of the CNN-only validation value) and a latency cap (<= +4 s) to the validation-only selection rule.
This was a deliberate deviation from the task text, decided after viewing the validation sweep and before any test
evaluation; the literal-rule results are reported in `results_table.md` for transparency.

### 5. Sentinel activity and hardware plausibility
SNN-small is 36-32-2 with 1,216 synapses. On the test replay the delta encoder produced 0.073 events per sample per
electrode-polarity, hidden neurons fired 0.095 spikes per neuron per step, the "ictal" output neuron 0.24 and the
"non-ictal" output neuron 0.44. So the network is **not very sparse**: the non-ictal output neuron is active nearly half the time, even
inside seizures (raster, figure 03). The SOP count does not include output spikes (they have no fan-out), so it
understates dynamic activity there. Sparser coding (a rate penalty, a single-output design) was not explored.
In software the sentinel needs about 23 k SOPs per second of EEG for SNN-small, versus 7.8 M CNN MACs per second for the dense
sliding-window CNN (15.6 M MACs every 2 s).

## Decisions and deviations (all made on train/validation data before test evaluation)

* **Checkpoint selection by validation loss**, not AUROC. The first CNN run kept its epoch-1 checkpoint because validation AUROC
  saturates at 0.999-1.000 on chb01; that model had specificity 0.83 at the 0.5 operating point. All reported models use
  validation loss. The discarded run was never evaluated on test.
* **Threshold rule extended** with window-sensitivity retention and a latency cap (finding 4).
* SNNs run at the full 256 Hz (2048 steps per window) rather than a decimated rate; training is cheap enough.
* Training/eval details not specified in the task: +/-0.5 s start jitter, 10:1 interictal sampling per epoch, class weight 2-3
  on the ictal class, +/-10 sigma clipping, the score `sigmoid(20 (r_ictal - r_nonictal))`, event tolerance 4 s,
  false-alarm merge gap 30 s. All are in the config.
* The test range follows the task (21-42): recordings 43 and 46 exist but are excluded; 28 and 35 do not exist.
* A bug found along the way: the first commits' `.gitignore` excluded the `src/eeg_snn/data/` package; fixed.

## Limitations

* **One patient, seven seizures** (4 train, 1 val, 2 test). Event-level sensitivity and latency have enormous uncertainty
  and cannot support any claim of generalisation. No confidence intervals are reported because the number of independent events is
  too small for them to mean anything.
* The validation set used to freeze the threshold is one seizure and about 2.7 hours; the test set shows the threshold does
  not transfer between recordings with different noise content.
* The CNN baseline is a dense sliding window that re-processes 75% overlapping samples every decision; a streaming or
  strided CNN would be cheaper, so the 71-89% savings is measured against a generous baseline.
* Operation counts are not energy. SOPs and MACs are not equivalent; no energy is claimed. The CNN *invocation fraction* is
  not a hardware duty cycle: wake-up latency, buffering and FPGA configuration are not modelled, and the sentinel's own
  analog power is outside this experiment.
* Software float32 only: no quantisation, analog non-idealities, fixed-point membrane arithmetic, or encoder hardware cost.
* Single run, single seed; training variance (visible in the validation-sensitivity swings between epochs in
  figure 04) was not measured.
* The explanation for the validation-to-test trigger-rate shift is correlational (n = 20 recordings).

## Reproduce

```bash
.venv/bin/python -m eeg_snn.run_experiment --config configs/exp1.yaml
```

Artifacts: checkpoints `results/exp1/{cnn,snn_small,snn_large}/best.pt`, validation threshold sweeps
`results/exp1/threshold/`, per-decision predictions for all systems `results/exp1/predictions_{val,test}.csv`, figures
`results/exp1/figures/{png,svg,pdf}/`, tables `results/exp1/results_table.md`.
