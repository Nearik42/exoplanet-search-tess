# Changelog

Each release is one commit exported from the private development repository.

## v0.1.1 (2026-12-17)

Documentation only; the code is unchanged.

- README: a short paragraph on why the project exists.
- Survey numbers corrected after an independent audit. The two survey runs produced 28 and 9
  candidates on different stars, 37 in total; v0.1 said 35, the count in that week's vetting
  summary. The README now explains how the two runs split the 1,050 stars: the first run
  searched 41 stars before its worker pool crashed, and the cloud run had taken the 1,020 stars
  the first run had not reached.
- Cloud cost restated from the run log: 104 minutes of computing, well under one euro. The
  earlier figure of EUR 0.35 had no record behind it.

## v0.1 (2026-12-17)

First public release.

- Survey pipeline from March 2026: `discovery_pipeline_v6.py` with the single-star workers
  `star_worker_v2.py` and `star_worker_v8.py`, and
  `discovery_pipeline_v3.py` for the light-curve access path.
- Injection-recovery test (`scripts/injection_recovery_v2.py`).
- Vetting checks and phase-fold plots (`scripts/vet_candidate.py`, `scripts/plot_phase_fold.py`).
- Survey target list with TIC catalogue values (1,050 M dwarfs).
- Four figures of survey false positives.
- README with the results to date, including the later stages, and how the agent team works.
- `JOURNEY.md` and `LESSONS_LEARNED.md` from March 2026, edited for publication.
