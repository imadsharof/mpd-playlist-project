# Team organisation (6 people)

Rule: **one person = one task = one notebook + one module in `src/mpd/`**.
Everyone writes the report section of their own task. Tasks 3/4/5 communicate only through the
function signatures ("contracts") at the top of each module, so everyone can work in parallel.

| # | Person | Task | Files | Report section |
|---|---|---|---|---|
| P1 | Imad | **Task 1** pipeline (v1 done) + repo, integration, code review, final zip | `ingest.py`, `io.py`, `matrix.py`, `01_*.ipynb` | §1 Big data approach |
| P2 | _name_ | **Task 2** statistics & aggregates | `stats.py`, `02_*.ipynb` | §2 Statistics |
| P3 | _name_ | **Task 3** track similarity | `track_similarity.py`, `03_*.ipynb` | §3 Track similarity |
| P4 | _name_ | **Task 4** playlist similarity | `playlist_similarity.py`, `04_*.ipynb` | §4 Playlist similarity |
| P5 | _name_ | **Task 5** continuation — methods (popularity, item-CF, kNN, cold start) | `continuation.py`, `05_*.ipynb` | §5 Method |
| P6 | _name_ | **Task 5** evaluation (split, metrics, results) + **presentation & demo** + report editing | `evaluation.py`, `05_*.ipynb` (eval part), `06_demo.ipynb`, `presentation/` | §5 Evaluation, intro, conclusion |

Dependency: P3 and P4 deliver a **simple working v1** of their function early (e.g. plain Jaccard)
so P5 can plug it in, then they improve it.

## Planning (deadline Sun 13 Dec)
| When | What |
|---|---|
| Fri 4 – Sat 5 Dec | P1 pushes the repo. Everyone: clone, setup, download 20 slices, run the pipeline, `pytest` OK |
| Sat 5 – Tue 8 Dec | Tasks 2–5 in parallel. **Tue 8: v1 of contracts 3 & 4 merged** |
| Wed 9 – Thu 10 Dec | Final results on 50–100 slices, figures in `report/figures/`. **Thu 10 evening: code freeze** |
| Fri 11 – Sat 12 Dec | Report sections, proofreading, slides + demo rehearsal |
| Sun 13 Dec | P1 builds the zip (`bash scripts/make_submission.sh`) and submits on UV |
| 14–18 Dec | Presentation ≤ 10 min (≈ 1.5 min per task + demo) |

## Git workflow
- Never commit data (`data/raw`, `data/processed` are git-ignored).
- One branch per task: `git switch -c task3-track-similarity`
- Commit often, push, open a Pull Request to `main`; someone else reviews (P1 by default).
- Before working: `git switch main && git pull`, then `git switch <your-branch> && git merge main`.
- **Notebooks**: only edit YOUR notebook, and clear outputs before committing (`Kernel → Restart & Clear Output`)
  to avoid merge conflicts. Shared code goes in `src/mpd/`, never copy-pasted between notebooks.
- Use fixed random seeds (`random_state=42`) so results are reproducible.
