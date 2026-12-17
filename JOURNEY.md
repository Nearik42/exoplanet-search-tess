# Journey: the first weeks

Written in March 2026, while the work happened, and lightly edited for this release. The
outcome of the injection-recovery test, still running when this was written, is added at the
end. Later stages are summarised in the [README](README.md).

## The question

Can AI agents run an exoplanet search on public data, with a human setting direction and
checking the results? The project uses Claude agents to plan and build, a second model family
to review, and rented cloud servers for compute. The target: transiting planets around M-dwarf
stars in TESS light curves.

## Week 1 (March 2026): building the foundation

**Days 1 and 2: research**
- Read more than 15 papers on transit detection (TLS, BLS, ExoMiner, Planet Hunters).
- Collected M-dwarf planet occurrence rates.
- Chose the niche: M dwarfs get less attention in community transit searches.

**Day 3: pipeline**
- Built a BLS + TLS transit search in Python (astropy, transitleastsquares).
- Stored light curves as local pickle files, downloaded from the public TESS archive.
- First run on 13,735 M dwarfs: far too slow, with an estimated 70 hours or more.

**Day 4: bright stars first**
- Cut the sample to the 1,050 brightest M dwarfs (TESS magnitude up to 11.0).
- Brighter stars give a better signal-to-noise ratio.
- Pipeline v4: parallel workers and resume support.

**Day 5: cloud servers**
- The development server was too slow for the full survey.
- Tried rented cloud servers with eight dedicated CPUs.
- Finding: the TLS library's built-in multithreading does not work well on cloud VMs.
  - TLS uses `multiprocessing.Pool` internally, and the inter-process overhead dominates.
  - Fix: parallelise across stars instead. Eight separate processes, one star each.
  - Result: 16 seconds for five stars, against more than 35 minutes with TLS threading.
- Production run: 1,020 stars in 104 minutes of computing, well under one euro.

## Week 1 results

37 candidates on 37 different stars, none confirmed as a planet.

| Source | Stars searched | Candidates | Real planets |
|---|---|---|---|
| Development server (v4) | 41 of 1,050, then the worker pool crashed | 28 | 0 |
| Cloud run (v5) | 1,020, the stars the first run had not reached | 9 | 0 |

The notes of that week said 35 candidates, because the vetting summary counted only 26 of the
28 from the first run.

Why: M-dwarf stars are very active.
- Stellar rotation creates periodic signals that BLS and TLS detect as transits.
- The observing pattern creates one-day aliases.
- Flares create asymmetric scatter.
- The pipeline finds periodicity, not transits.

## The response: false-positive filters

A filter chain, built and checked:
1. **Period alias rejection**: removes one-day artefacts (hard reject).
2. **Flare masking**: clips positive outliers above three sigma before BLS.
3. **Lomb-Scargle rotation check**: flags candidates whose period matches stellar rotation
   (flag only, no reject).

**Injection-recovery test** (running at the time of writing):
- 720 synthetic transits injected into real light curves.
- Spread across three cloud servers.
- Purpose: find out what the pipeline can actually detect.

## Technical architecture

```
TESS archive -> pickle files -> flare mask -> BLS -> TLS -> alias filter -> LS rotation -> candidate
                                                                                         |
                                                                               vetting + phase fold
```

Key decisions:
- Star-level parallelism instead of TLS internal threading (ten times faster on cloud servers).
- `ProcessPoolExecutor` with eight workers per server for cloud runs.
- Flags instead of hard rejects for most filters, to avoid filtering out real planets.
- Injection-recovery before threshold calibration.

## Lessons from the first week

1. **A high SDE does not mean a planet.** TIC 250602194 had TLS SDE 60.5, the strongest signal
   in the survey. It was stellar rotation.
2. **Cloud servers need a different kind of parallelism.** The TLS process pool has too much
   overhead. Parallelising across stars is ten times faster.
3. **M dwarfs are hard.** Their activity mimics transits. Professional surveys face the same
   problem, which is one reason M-dwarf planets are under-represented.
4. **When the cost difference is small, choose speed.** Three servers cost EUR 0.07 more than
   one and ran 2.5 times faster.
5. **Measure before filtering.** Injection-recovery first, then calibrate the filters.

## Outcome of the injection-recovery test

Added for this release. The test recovered 4 of 639 valid injections (0.6 %):

- 58 % of all runs timed out. Stars with many sectors have long light curves, and TLS ran past
  the time limit regardless of the injected planet.
- The alias filter rejected real signals at two days.
- No planet of up to two Earth radii was recovered at any period. The four recoveries were
  three-Earth-radius planets at five days.

The survey above was therefore far less sensitive than assumed, and its 37 unconfirmed candidates say
little about the planets that may be in the data. The next weeks went into fixing the worker
(see `scripts/star_worker_v8.py` and [LESSONS_LEARNED.md](LESSONS_LEARNED.md)). Later the
project moved to a stricter setup with preregistered experiments, described in the
[README](README.md).
