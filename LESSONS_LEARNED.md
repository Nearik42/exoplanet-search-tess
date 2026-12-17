# Lessons learned

Technical lessons from March 2026, recorded as they came up and lightly edited for this
release. Some refer to worker versions after `star_worker_v8.py`, which are not part of this
release.

## Pipeline and algorithms

### TLS threading is a trap (2026-03-18)
- The TLS library has built-in `multiprocessing.Pool` support through the `use_threads`
  parameter.
- On the development server: 4.1 times faster with four threads (local benchmark).
- On cloud VMs: no speed-up, because the pool's inter-process overhead dominates.
- Root cause: `imap_unordered` with the default `chunksize=1`, and Numba JIT caches competing
  between forked workers.
- **Fix:** parallelise across stars (eight separate Python processes). Ten times faster than
  TLS internal threading.

### A high SDE does not mean a planet (2026-03-19)
- TIC 250602194: TLS SDE 60.5, caused by stellar rotation.
- TIC 242189360: TLS SDE 36.6, passed all vetting checks, no visible transit in the phase fold.
- **Lesson:** SDE measures periodicity, not transit shape. Active M dwarfs produce strong
  periodic signals from spots and flares.
- **Fix:** a phase-fold check and a shape test after the SDE detection.

### M-dwarf false positives (2026-03-19)
- 37 candidates from 1,050 stars, none confirmed as a planet.
- Breakdown: rotation and flares (40 %), one-day aliases (20 %), sinusoidal variability (15 %),
  noise (25 %).
- Occurrence rates suggested six to eight detectable planets in the sample, below the
  detection threshold at the time.
- **Fix:** a false-positive filter chain, and injection-recovery to calibrate thresholds.

## Infrastructure

### Cloud burst pattern (2026-03-18)
- Cloud provider API, SSH and rsync give fast on-demand compute.
- An eight-core dedicated-CPU server (Hetzner ccx33) cost about EUR 0.14 per hour and suited
  TLS workloads well.
- Setup took about 15 minutes: create the server, install dependencies, copy the light curves.
- Automatic deletion through `at` plus a monitoring job prevented runaway costs.
- Total cloud cost in March: about EUR 1.50.

### Compare scaling options before each run (2026-03-19)
- Before a test, calculate the cost of one, three and five servers.
- Choose speed when the cost difference is below 20 %.
- Three servers were the sweet spot: 2.5 times the speed for less than 15 % extra cost.

### Out-of-memory prevention (2026-03-19)
- Pipeline v4 with three workers used about 10 GB of RAM.
- Orphaned worker processes from stopped injection tests caused an out-of-memory crash.
- Fix: stop workers by matching the command pattern (`pkill -f`), not by a single PID, which
  misses child processes.
- The survey run itself had finished before the crash.

## Process

### Injection-recovery first, filters second (2026-03-19)
- The reviewer agent advised against building threshold-sensitive filters before the baseline
  sensitivity was known.
- Approach: deploy filters without risk to real planets immediately, calibrate the rest after
  the injection test.
- Filter categories: hard reject (aliases only) and flags (everything else).
- Ultra-short-period planets need an exception, because their periods overlap with stellar
  rotation.

### Design for parallelism from the start (2026-03-19)
- The first injection-recovery run was sequential, with an estimated 35 hours.
- It should have been parallel from the start (`ProcessPoolExecutor`).
- Rule: for any new test or algorithm, plan the parallelisation first.

### Many false positives do not mean the pipeline is broken (2026-03-19)
- 37 candidates without a confirmed planet mean that detection works and classification does not, yet.
- Real planets are more likely to sit at lower SDE values.

### Oversampling factor: 0.5 is the floor (2026-03-21)
- `oversampling_factor` sets the density of the TLS frequency grid.
- 1.0 (default): six of six timeouts on the hard cases.
- 0.5: recovered TOI-122 b (SDE 17.3) and halved the timeouts (six to three).
- 0.5 also found the wrong period for TOI-1468 c (1.88 d instead of 15.53 d): the grid is too
  coarse for long periods.
- Below 0.5: more false periods and missed narrow transits.
- **Rule:** 0.5 is the floor. Going lower trades reliability for speed.

### v13 had no data reduction at all (2026-03-21)
- v3 subsampled uniformly to 20,000 points, which was too aggressive and destroyed signal.
- v13 sent all raw points (270,000 to 1.66 million) to TLS.
- TOI-715 b: 1.66 million points over a 2,721-day baseline, hopeless TLS timeout.
- TOI-1452 b: 1.37 million points, the same.
- More data gave worse results, which is the opposite of a healthy pipeline.
- **Lesson:** both extremes fail. A middle ground is needed.

### A 50,000-point cap is too aggressive (2026-03-22)
- Capping 1.66 million points at 50,000 keeps 2.8 % of the data. Fast, but signal is lost.
- LP 890-9 b: recovered in full mode, flagged as a spike artefact with the cap. A regression.
- TOI-1452 b with the cap: wrong period (1.76 d instead of 11.06 d).
- **Rule:** test hard caps for regressions on known planets before adopting them.
- Next step was a retention ladder (50,000 / 75,000 / 100,000 / 150,000 points).

### Cloud servers behave differently from the development server (2026-03-22)
- TLS uses `multiprocessing.get_context('spawn')` for its subprocess timeout.
- On fresh cloud servers, started with `nohup`, the subprocess behaved differently.
- TOI-7166 b (17,000 points): a six-second "timeout" on the cloud server, which is impossible.
- **Root cause:** TLS prints progress to stdout, which contaminated the JSON output. The runner
  parsed the whole stdout as JSON.
- **Fix:** parse only the last line that starts with `{`.
- **Rule:** test the runner on the target environment before launching a 35-run experiment.

### Unsorted time arrays, the real root cause (2026-03-22)
- Multi-sector TESS light curves stitched with lightkurve are not guaranteed to be in time
  order.
- TOI-122 b: one time reversal (48 days backwards).
- TOI-715 b: 14 reversals, up to 274 days backwards. This created 95 apparent sectors instead
  of about 15.
- It corrupts everything time-dependent: sector splitting, detrending, the BLS pre-screen and
  the TLS search.
- **Fix:** `np.argsort(t_raw)` at the start of `process_star()`, before splitting sectors.
- **Lesson:** always sort time series before any time-dependent step, and assert
  `np.all(np.diff(t) >= 0)` afterwards.
- **Impact:** all earlier retention results were invalid, because they ran on corrupted data.
  This single bug likely explains most failures on the hard cases.

### Too many plans are dangerous (2026-03-22)
- At one point five or more plan documents existed, some contradicting each other. One said
  "no downsampling" while downsampling was being tested.
- **Fix:** one consolidated plan as the single source of truth, everything else archived.
- **Rule:** one active plan. Reference documents are reference, not competing plans.

### Review protocol before scaling compute (2026-03-21)
- Define success criteria before a run.
- Never just run it again, bigger. Each run needs a specific, testable hypothesis.
- A mini-benchmark (10 to 12 stars) before the full benchmark (20): cheaper signal.
- Change one variable at a time.
- Include regression checks on easy cases alongside each new experiment.
