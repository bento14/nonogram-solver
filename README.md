# nonogram-solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/bento14/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/bento14/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver in TypeScript for the make.fun
competition "Build the best nonogram solver, 2 December 2026".

`main.ts` is the whole solver: line solving with propagation, probing
and deterministic backtracking search, budgeted by work (never by the
wall clock), so replays are byte-for-byte identical. It reads each
instance's `puzzle.txt` from `/input/<id>/` and writes its answer as
`/output/<id>/solution.txt`.
