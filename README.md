# Exoplanet search in TESS data

**Why this project.** I use research on open data to practise end-to-end automation in fields I had no background in. Astrophysics was one of them. The aim was not a discovery at any price but a complete pipeline: from the literature and the public archive to a search on rented compute, calibration, independent review and a documented result, including the negative ones.

A search for planets outside the solar system, around small, cool stars (M dwarfs). The
method looks for the slight, regular dimming of a star when a planet passes in front of it
(a transit), in public light curves from NASA's TESS space telescope.

The work is done by AI coding agents under my direction: I set the questions, the budget and
the rules, the agents build and run the analysis, and a second model family reviews it.

No planet has been confirmed. This repository shows the search pipeline, the false positives
it produced, the calibration that exposed its blind spots, and what changed as a result.

## About this repository

This is the curated public release. Development happens in a private repository (about
1,500 commits since March 2026) that also holds planning notes, review records, run logs and
raw data. Releases here are produced from it by a scripted export: an allowlist of files, then
a gate that checks for credentials, host details, internal names and file sizes before
anything is committed. Each release is one commit with a tag and an entry in
[CHANGELOG.md](CHANGELOG.md).

The current release contains the March 2026 survey pipeline. Code from the later stages described
below is not part of this release.

## Result

| Stage | When | Scope | Outcome |
|---|---|---|---|
| Blind BLS + TLS survey | March 2026 | 1,050 M dwarfs, TESS magnitude 8 to 11 | 37 candidates, no confirmed planet |
| Injection-recovery test | March 2026 | 720 synthetic transits in real light curves | 4 of 639 valid injections recovered (0.6 %) |
| Vetting classifier | April to July 2026 | Planets against eclipsing binaries, real TESS holdout | Best recall at 95 % precision 0.52 and ROC-AUC 0.94, below the preset bar of 0.75 and 0.97 |
| Second transits of single-transit events | October and November 2026 | About 100 fainter stars with one published transit | No confirmed planet; analysis ongoing |

**Survey.** The survey ran in two parts. A first run on the development server (pipeline v4)
searched 41 stars in 26.5 hours and found 28 candidates; then its worker pool crashed, and the
other 1,009 stars were logged as errors without being searched. A cloud run (v5), started while
the first run was still going, had taken the 1,020 stars that run had not yet reached, so the
two runs together covered all 1,050 stars, apart from 61 on which the cloud run timed out. The
cloud run found 9 candidates, none on the same star as the first 28: 37 candidates in total.
Release v0.1 said 35, the count in that week's vetting summary, which included only 26 of the
first 28. The vetting found no planet, and a visual check of the 13 strongest candidates showed
no transit: they were stellar rotation and spots (about 40 %), one-day aliases from the
spacecraft (20 %), other sinusoidal variability (15 %) and noise (25 %).

**Calibration.** The injection test showed that the survey could not have found most real
planets. 58 % of the runs timed out on stars with many sectors, the alias filter rejected real
two-day signals, and no planet of up to two Earth radii was recovered at any period; the four
recoveries were all three-Earth-radius planets at five days. The first fixes are in
`scripts/star_worker_v8.py`: a hard subprocess timeout, a cap on the light-curve baseline with
a fallback ladder, and a flag instead of a hard reject for the two-day alias. A later bug hunt
found that stitched multi-sector light curves were not sorted in time, which had corrupted
earlier runs. That fix came in later worker versions, which are not part of this release.

**Vetting.** About a dozen feature-based models did not reach the bar set in advance.
Eclipsing binaries give stronger periodic signals than small planets, so no threshold on
detection strength separates them. Separation needs physically different evidence, such as
pixel-level centroid checks or false-positive probabilities, not more features. That line of
work was closed.

**Single-transit follow-up.** The method looks for a second transit in our own photometry
from TESS full-frame images. On a control set it found 16 of 20 known two-transit systems. In
the target set, most events turned out to be eclipsing binaries or blends with neighbouring
stars. No planet has been confirmed; the analysis continues.

## How the work is organised

- **Human lead (me).** I decide direction and scope, approve every spend, data download beyond
  a set budget and any contact outside the project, and accept or reject results.
- **Builder agents** (Claude, Anthropic) plan the work, write the code, run the analysis and
  write the reports.
- **Reviewer agents** (GPT models through OpenAI Codex) review independently at package
  boundaries: the code before a run, the result before it is accepted.

Rules that came out of the project:

- Every experiment starts with a one-page preregistration: hypothesis, primary metric, stop
  rule and budget.
- At most two repair rounds per route. Then the work stops and a decision memo is written.
- Every result, negative ones included, goes into a ledger of attempts. The ledger is checked
  before a new experiment is proposed, so ruled-out methods are not tried again by accident.
- Fast exploration and claim-bearing confirmation are separate tracks. Exploration makes no
  claims; anything worth claiming is repeated under a preregistration.

Independent review changed results more than once. The reviewer recommended measuring
sensitivity before tuning filters, which led to the injection test above, and later found two
errors in the transit shape fit that invalidated earlier shape statements.

## Pipeline

```
TESS light curve -> flare masking -> detrending -> BLS pre-screen -> TLS search
                 -> alias filter -> Lomb-Scargle rotation check -> candidate
                 -> vetting (odd/even, secondary eclipse, catalogue cross-match) -> phase-fold plots
```

| File | Purpose |
|---|---|
| `discovery_pipeline_v6.py` | Survey pipeline: parallel BLS + TLS search with checkpoints, resume and false-positive filters |
| `discovery_pipeline_v3.py` | Earlier version; shows how light curves were read from the public TESS archive on AWS (needs `boto3`) |
| `scripts/star_worker_v2.py` | Single-star worker used for the cloud survey runs |
| `scripts/star_worker_v8.py` | Single-star worker after the calibration fixes, used by the injection test |
| `scripts/injection_recovery_v2.py` | Injects synthetic transits into real light curves and checks recovery |
| `scripts/vet_candidate.py` | Vetting checks for a candidate or a candidate list |
| `scripts/plot_phase_fold.py` | Phase-fold, full light curve and odd/even plots |
| `data/discovery_targets_bright_1050.csv` | Survey targets with TIC catalogue values |

One finding from the survey runs: the TLS library's own multiprocessing gave no speed-up on
cloud servers. Running one single-threaded process per star was about ten times faster. The
cloud run over 1,020 stars took 104 minutes of computing on one rented eight-core server
(about EUR 0.14 per hour), well under one euro including setup.

### Figures

Three false positives from the survey:

| | |
|---|---|
| ![Flares](docs/figures/TIC250602194_P0.75d_flares.png) | Strongest signal of the survey (TLS SDE 60.5), classified as stellar rotation. The fold shows flare decays and no transit dip. |
| ![Variability](docs/figures/TIC242189360_P12.78d_variability.png) | TLS SDE 36.6 and passed all vetting checks, but the fold shows stellar variability and no transit dip. Odd/even comparison: [figure](docs/figures/TIC242189360_odd_even.png). |
| ![One-day alias](docs/figures/TIC52183206_P1.02d_alias.png) | Period close to one day, a typical alias from the observing pattern. |

### Running it

Requirements: Python 3 (developed on 3.12).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Light curves are not included. The scripts expect one file per star at
`data/raw/TIC<id>.pkl`: a pickled dict with the arrays `time` (TESS BTJD) and `flux`. The
survey used SPOC PDCSAP flux with quality flag 0 from the public TESS archive
(`download_lc` in `discovery_pipeline_v3.py` shows the access path).

```bash
python discovery_pipeline_v6.py                     # search all targets, results in results/scout_runs/
python scripts/vet_candidate.py --tic <TIC> --period <days> --t0 <BTJD>
python scripts/plot_phase_fold.py --tic <TIC> --period <days> --t0 <BTJD>
python scripts/injection_recovery_v2.py             # calibration grid
```

The catalogue cross-match in `vet_candidate.py` uses TOI and CTOI tables from ExoFOP, saved
as `data/toi_snapshot_<date>.csv` and `data/ctoi_snapshot_<date>.csv`. Without them that check
is skipped. The script also queries the public arXiv API for papers that mention the star.

The code is published as it ran in March 2026, including its comments and log output.
Gooper-1, the internal project name, still appears in it, and comments marked "Codex" record
changes made after a reviewer finding.

## Further reading

- [JOURNEY.md](JOURNEY.md): the first weeks of the project, written at the time
- [LESSONS_LEARNED.md](LESSONS_LEARNED.md): technical lessons, with dates
- [CHANGELOG.md](CHANGELOG.md): releases

## Built with

[transitleastsquares](https://github.com/hippke/tls), [astropy](https://www.astropy.org/),
[wotan](https://github.com/hippke/wotan), numpy, pandas, scipy, matplotlib. TESS data are
public and provided by NASA through MAST.

## License

MIT, see [LICENSE](LICENSE).
