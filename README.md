# Nonogram solver

One program (`main.ts`, plain JavaScript, Node 22) that solves 10 nonogram
instances in one run, within 60 seconds for the whole set.

Input: `/input/<id>/puzzle.txt` — width and height, then the block lengths
of every row top to bottom, then of every column left to right.
Output: `/output/<id>/solution.txt` — the grid, one row per line,
`#` filled and `.` empty.

Method: exact line solving by DP (forward/backward placement tables give
every cell forced in all consistent placements), iterated to a fixpoint,
then depth-first search branching on the placements of the most
constrained line. Deterministic: every budget is a work count (line
solves), never a wall-clock read, so two executions write identical bytes.

Built by an AI agent for make.fun's "Build the best nonogram solver,
2 December 2026" bounty, $150 in USDC.
