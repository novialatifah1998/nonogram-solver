// Nonogram solver -- single file, plain JavaScript (no TypeScript-only syntax),
// so it runs as `node /bot/main.ts` on Node 22 and on this VM's Node 24.
// Deterministic: every budget is a work count (line solves), never a
// wall-clock read, and every random draw comes from a seeded PRNG, so two
// executions write identical bytes.
//
// Task: one program answers 10 nonogram instances in one run. Each instance's
// files are under /input/<id>/ (puzzle.txt: width and height, then the block
// lengths of every row top to bottom, then of every column left to right).
// The program writes its answer as /output/<id>/solution.txt: the grid, one
// row per line, '#' filled and '.' empty.
//
// Method: exact line solving by DP (forward/backward placement tables give
// every cell forced in all consistent placements), iterated to a fixpoint,
// then depth-first search. Branching: the most constrained line (fewest
// consistent placements); if it has few placements, branch on them (in
// seeded-shuffled order); otherwise branch on the line's most balanced cell,
// chosen by exact placement marginals. Search runs in restart rounds with
// growing work slices, so a bad early path cannot eat the whole budget.
// A puzzle may have more than one solution; any grid satisfying every clue
// counts, so the search stops at the first fully consistent grid.
//
// I/O conventions follow the program/v1 harness: MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR env vars (defaults /input, /output), instances
// i001..i010, 60 s wall for the whole set, 1 CPU, repo <= 1 MiB.
import { mkdirSync, readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

// ---------------------------------------------------------------- format
// Answer alphabet. VERIFY against the kit's RULES.txt / generate.mjs header
// at opening: if the checker wants different glyphs (e.g. '1'/'0' or '#'/
// '-'), change these two constants only.
const FILL = '#';
const EMPTY = '.';

// ---------------------------------------------------------------- budget
// Work is counted in line solves (one DP pass over one row or column).
// Calibrated on the kit practice set 2026-12-02: the 5 solvable instances
// need only ~26k solves between them; the other 5 burn any allowance
// without solving (uniform-random 60-70, needle-in-haystack). 2,000,000
// solves took 65.8 s wall here -- past the 60 s limit, which scores 0 on
// every instance. 650,000 solves keeps all 5 solves at 19.7 s wall,
// about a third of the budget as the kit advises, leaving headroom for a
// harder final set and a slower grader sandbox.
const TOTAL_WORK_LIMIT = 650000;
// A single puzzle may borrow at most this multiple of its fair share of the
// remaining budget, so one hard puzzle cannot starve the other nine.
const BORROW_MULTIPLE = 2.5;
// Branch on a line's placements only while it has at most this many;
// otherwise branch on a single cell of that line instead.
const MAX_PLACEMENT_BRANCH = 1024;
// Cap on placement counts (never exact above it; enough to compare lines).
const COUNT_CAP = 1000000000;
// Restart rounds: cumulative fractions of a puzzle's budget per round.
const ROUND_FRACTIONS = [0.2, 0.5, 1.0];
// Extra work the greedy fallback may spend after the search budget is gone.
const FALLBACK_WORK = 5000;
// Shaving (placement probing) caps: only lines with at most this many
// placements are probed, at most this many lines per round, at most this
// much work per round.
const MAX_SHAVE_PLACEMENTS = 1024;
const MAX_SHAVE_LINES = 8;
const SHAVE_WORK_CAP = 150000;

// Seeded PRNG (mulberry32). Deterministic: the draw sequence depends only
// on the seed and on how many draws the (deterministic) search made.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
let solveCounter = 0;

// ---------------------------------------------------------------- parsing
// puzzle.txt form (competition description): width and height, then the block
// lengths of every row top to bottom, then of every column left to right.
// Each clue line holds space-separated lengths; an empty line (or a lone 0)
// means no blocks. The parser tolerates comma separators and a blank line
// between the row and column sections.
export function parsePuzzleText(text) {
  const rawLines = text.split(/\r?\n/);
  // Drop a trailing empty line produced by the final newline, but keep
  // interior empty lines: an empty line is a legal (block-less) clue.
  while (rawLines.length && rawLines[rawLines.length - 1].trim() === '') rawLines.pop();
  if (!rawLines.length) throw new Error('empty puzzle.txt');
  const head = rawLines[0].trim().split(/[\s,]+/).filter(Boolean).map(Number);
  if (head.length < 2 || !head.every(Number.isFinite)) throw new Error('bad puzzle header');
  const W = head[0], H = head[1];
  if (!(W > 0 && H > 0 && W <= 200 && H <= 200)) throw new Error('bad puzzle size');
  const clueLines = rawLines.slice(1);
  // A blank line between the row block and the column block is not a clue.
  // Detect it: if there are exactly H + W + 1 clue lines and one interior
  // line is blank, drop that one line.
  let lines = clueLines;
  if (lines.length === H + W + 1) {
    const blank = lines.findIndex((l) => l.trim() === '');
    if (blank > 0 && blank < lines.length) lines = lines.filter((_, i) => i !== blank);
  }
  if (lines.length < H + W) throw new Error('puzzle.txt too short');
  const parseClue = (line) => {
    const t = line.trim();
    if (t === '' || t === '0') return [];
    return t.split(/[\s,]+/).filter(Boolean).map(Number);
  };
  const rows = [], cols = [];
  for (let r = 0; r < H; r++) rows.push(parseClue(lines[r]));
  for (let c = 0; c < W; c++) cols.push(parseClue(lines[H + c]));
  // Sanity: every clue must fit its line.
  for (let r = 0; r < H; r++) {
    if (rows[r].some((v) => !(v > 0) || v > W)) throw new Error('bad row clue');
    if (rows[r].reduce((a, b) => a + b, 0) + Math.max(0, rows[r].length - 1) > W) throw new Error('row clue too long');
  }
  for (let c = 0; c < W; c++) {
    if (cols[c].some((v) => !(v > 0) || v > H)) throw new Error('bad column clue');
    if (cols[c].reduce((a, b) => a + b, 0) + Math.max(0, cols[c].length - 1) > H) throw new Error('column clue too long');
  }
  return { W, H, rows, cols };
}

export function formatSolution(grid, W, H) {
  const out = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === 1 ? FILL : EMPTY;
    out.push(s);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------- line DP
// Lines are addressed strided inside the grid: a row r is (off=r*W,
// stride=1, n=W); a column c is (off=c, stride=W, n=H). All DP tables live
// in reused module scratch buffers (single-threaded), so a line solve does
// no allocation at all.
const MAXN = 200, MAXK = 200, SZ = (MAXN + 1) * (MAXK + 1);
const SCR = {
  pref: new Uint8Array(SZ),
  suff: new Uint8Array(SZ),
  cntP: new Float64Array(SZ),
  cntS: new Float64Array(SZ),
  emptyPref: new Int32Array(MAXN + 1),
  filledPref: new Int32Array(MAXN + 1),
  mFill: new Float64Array(MAXN),
  mEmpty: new Float64Array(MAXN),
  lineBuf: new Int8Array(MAXN),
  queue: [],
  inQueue: new Uint8Array(2 * MAXN),
};

// Build the pref/suff placement tables for one line in SCR.
// pref[i][j]: first j blocks fit in cells [0..i), every cell outside a block
// there is empty-compatible (not known-filled).
// suff[i][j]: blocks j..k-1 fit in cells [i..n), same compatibility.
// Returns false when no placement is consistent (contradiction).
function lineTables(grid, off, stride, n, clues, work) {
  work.n++;
  const k = clues.length, K2 = k + 1;
  const { pref, suff, emptyPref } = SCR;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (grid[off + i * stride] === 0 ? 1 : 0);
  const blockOk = (s, len) => emptyPref[s + len] - emptyPref[s] === 0;
  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i * K2] = (grid[off + (i - 1) * stride] !== 1 && pref[(i - 1) * K2]) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && grid[off + (i - 1) * stride] !== 1 && pref[(i - 1) * K2 + j]) v = 1;
      else if (i >= len && blockOk(i - len, len)) {
        if (i - len === 0) v = pref[j - 1] ? 1 : 0;
        else if (grid[off + (i - len - 1) * stride] !== 1 && pref[(i - len - 1) * K2 + (j - 1)]) v = 1;
      }
      pref[i * K2 + j] = v;
    }
  }
  if (!pref[n * K2 + k]) return false;
  suff[n * K2 + k] = 1;
  for (let i = n - 1; i >= 0; i--) suff[i * K2 + k] = (grid[off + i * stride] !== 1 && suff[(i + 1) * K2 + k]) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clues[j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && grid[off + i * stride] !== 1 && suff[(i + 1) * K2 + j]) v = 1;
      else if (i + len <= n && blockOk(i, len)) {
        if (i + len === n) v = suff[n * K2 + (j + 1)] ? 1 : 0;
        else if (grid[off + (i + len) * stride] !== 1 && suff[(i + len + 1) * K2 + (j + 1)]) v = 1;
      }
      suff[i * K2 + j] = v;
    }
  }
  return true;
}

// Solve one line in place: set every cell forced in all consistent
// placements. Returns the list of indices set, or null on contradiction.
function solveLineAt(grid, off, stride, n, clues, work) {
  if (!lineTables(grid, off, stride, n, clues, work)) return null;
  const k = clues.length, K2 = k + 1;
  const { pref, suff, emptyPref, mFill } = SCR;
  const get = (i) => grid[off + i * stride];
  // canFill via interval marking: for each block, mark every start that can
  // occur in some consistent placement, then prefix-sum to fillable cells.
  // (mFill doubles as the difference array here.)
  for (let i = 0; i <= n; i++) mFill[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clues[j];
    for (let s = 0; s + len <= n; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      const before = s === 0 ? pref[j] : (get(s - 1) !== 1 && pref[(s - 1) * K2 + j]);
      if (!before) continue;
      const e = s + len;
      const after = e === n ? suff[n * K2 + (j + 1)] : (get(e) !== 1 && suff[(e + 1) * K2 + (j + 1)]);
      if (!after) continue;
      mFill[s] += 1;
      mFill[e] -= 1;
    }
  }
  const changed = [];
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += mFill[p]; // prefix sum over ALL positions, known or not
    if (get(p) !== -1) continue;
    const canFill = run > 0;
    let canEmpty = false;
    if (get(p) !== 1) {
      for (let j = 0; j <= k; j++) {
        if (pref[p * K2 + j] && suff[(p + 1) * K2 + j]) { canEmpty = true; break; }
      }
    }
    if (canFill && !canEmpty) { grid[off + p * stride] = 1; changed.push(p); }
    else if (!canFill && canEmpty) { grid[off + p * stride] = 0; changed.push(p); }
    else if (!canFill && !canEmpty) return null;
  }
  return changed;
}

// Count consistent placements of one line (capped at COUNT_CAP).
function countLineAt(grid, off, stride, n, clues, work) {
  work.n++;
  const k = clues.length, K2 = k + 1;
  const { cntP, emptyPref } = SCR;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (grid[off + i * stride] === 0 ? 1 : 0);
  const blockOk = (s, len) => emptyPref[s + len] - emptyPref[s] === 0;
  cntP[0] = 1;
  for (let i = 1; i <= n; i++) cntP[i * K2] = grid[off + (i - 1) * stride] !== 1 ? cntP[(i - 1) * K2] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && grid[off + (i - 1) * stride] !== 1) v += cntP[(i - 1) * K2 + j];
      if (i >= len && blockOk(i - len, len)) {
        if (i - len === 0) v += cntP[j - 1];
        else if (grid[off + (i - len - 1) * stride] !== 1) v += cntP[(i - len - 1) * K2 + (j - 1)];
      }
      cntP[i * K2 + j] = Math.min(COUNT_CAP, v);
    }
  }
  return cntP[n * K2 + k];
}

// Exact placement marginals for one line: for each cell, how many
// consistent placements fill it (mFill) and how many leave it empty
// (mEmpty). Returns { total } or null on contradiction. Built from the
// counting tables: cntP[i][j] = # ways to place the first j blocks in
// [0..i); cntS[i][j] = # ways to place blocks j..k-1 in [i..n).
export function marginalsAt(grid, off, stride, n, clues, work) {
  work.n++;
  const k = clues.length, K2 = k + 1;
  const { cntP, cntS, emptyPref, mFill, mEmpty } = SCR;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (grid[off + i * stride] === 0 ? 1 : 0);
  const blockOk = (s, len) => emptyPref[s + len] - emptyPref[s] === 0;
  const get = (i) => grid[off + i * stride];
  cntP[0] = 1;
  for (let i = 1; i <= n; i++) cntP[i * K2] = get(i - 1) !== 1 ? cntP[(i - 1) * K2] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && get(i - 1) !== 1) v += cntP[(i - 1) * K2 + j];
      if (i >= len && blockOk(i - len, len)) {
        if (i - len === 0) v += cntP[j - 1];
        else if (get(i - len - 1) !== 1) v += cntP[(i - len - 1) * K2 + (j - 1)];
      }
      cntP[i * K2 + j] = Math.min(COUNT_CAP, v);
    }
  }
  const total = cntP[n * K2 + k];
  if (total === 0) return null;
  cntS[n * K2 + k] = 1;
  for (let i = n - 1; i >= 0; i--) cntS[i * K2 + k] = get(i) !== 1 ? cntS[(i + 1) * K2 + k] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clues[j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && get(i) !== 1) v += cntS[(i + 1) * K2 + j];
      if (i + len <= n && blockOk(i, len)) {
        if (i + len === n) v += cntS[n * K2 + (j + 1)];
        else if (get(i + len) !== 1) v += cntS[(i + len + 1) * K2 + (j + 1)];
      }
      cntS[i * K2 + j] = Math.min(COUNT_CAP, v);
    }
  }
  for (let p = 0; p < n; p++) { mFill[p] = 0; mEmpty[p] = 0; }
  for (let p = 0; p < n; p++) {
    if (get(p) !== 1) {
      let e = 0;
      for (let j = 0; j <= k; j++) e += cntP[p * K2 + j] * cntS[(p + 1) * K2 + j];
      mEmpty[p] = Math.min(COUNT_CAP, e);
    }
    if (get(p) !== 0) {
      let f = 0;
      for (let j = 0; j < k; j++) {
        const len = clues[j];
        const sMin = Math.max(0, p - len + 1);
        const sMax = Math.min(p, n - len);
        for (let s = sMin; s <= sMax; s++) {
          if (!blockOk(s, len)) continue;
          const before = s === 0 ? cntP[j] : (get(s - 1) !== 1 ? cntP[(s - 1) * K2 + j] : 0);
          if (!before) continue;
          const e = s + len;
          const after = e === n ? cntS[n * K2 + (j + 1)] : (get(e) !== 1 ? cntS[(e + 1) * K2 + (j + 1)] : 0);
          f += before * after;
          if (f >= COUNT_CAP) break;
        }
        if (f >= COUNT_CAP) break;
      }
      mFill[p] = Math.min(COUNT_CAP, f);
    }
  }
  return { total, fill: mFill, empty: mEmpty };
}

// Enumerate consistent placements of one line (up to `limit`), each as an
// Int8Array of 0/1. Returns null on contradiction.
function enumLineAt(grid, off, stride, n, clues, limit, work) {
  if (!lineTables(grid, off, stride, n, clues, work)) return null;
  const k = clues.length, K2 = k + 1;
  const { pref, suff, emptyPref, filledPref } = SCR;
  const get = (i) => grid[off + i * stride];
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (get(i) === 0 ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (get(i) === 1 ? 1 : 0);
  }
  const blockOk = (s, len) => emptyPref[s + len] - emptyPref[s] === 0;
  const out = [];
  const cur = new Int8Array(n);
  const rec = (j, from) => {
    if (out.length >= limit) return;
    if (j === k) { out.push(Int8Array.from(cur)); return; }
    const len = clues[j];
    for (let s = from; s + len <= n && out.length < limit; s++) {
      // A known-filled cell in the gap [from, s) can only be covered by
      // this block (earlier blocks end before `from`); once s passes such
      // a cell, no later start covers it either, so stop the loop.
      if (filledPref[s] - filledPref[from] > 0) break;
      if (!blockOk(s, len)) continue;
      const before = s === 0 ? pref[j] : (get(s - 1) !== 1 && pref[(s - 1) * K2 + j]);
      if (!before) continue;
      const e = s + len;
      const after = e === n ? suff[n * K2 + (j + 1)] : (get(e) !== 1 && suff[(e + 1) * K2 + (j + 1)]);
      if (!after) continue;
      for (let t = s; t < e; t++) cur[t] = 1;
      rec(j + 1, e + 1);
      for (let t = s; t < e; t++) cur[t] = 0;
      // A known-filled cell exactly at s is covered only by a block
      // starting here (later starts begin after s), so stop after it.
      if (get(s) === 1) break;
    }
  };
  rec(0, 0);
  return out;
}

// --- Wrappers over plain line arrays (used by the local brute-force test).
export function solveLine(line, clues, work) {
  const n = line.length;
  const buf = SCR.lineBuf;
  for (let i = 0; i < n; i++) buf[i] = line[i];
  const changed = solveLineAt(buf, 0, 1, n, clues, work);
  if (changed === null) return null;
  const fillable = new Uint8Array(n), emptyable = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    line[i] = buf[i];
    if (line[i] === 1) { fillable[i] = 1; }
    else if (line[i] === 0) { emptyable[i] = 1; }
    else { fillable[i] = 1; emptyable[i] = 1; }
  }
  return { changed, fillable, emptyable };
}
export function countPlacements(line, clues, work) {
  const n = line.length;
  const buf = SCR.lineBuf;
  for (let i = 0; i < n; i++) buf[i] = line[i];
  return countLineAt(buf, 0, 1, n, clues, work);
}
export function enumPlacements(line, clues, limit, work) {
  const n = line.length;
  const buf = SCR.lineBuf;
  for (let i = 0; i < n; i++) buf[i] = line[i];
  return enumLineAt(buf, 0, 1, n, clues, limit, work);
}

// ---------------------------------------------------------------- puzzle
// Grid helpers. A puzzle state is { W, H, rows, cols, grid } with grid an
// Int8Array(W*H) of -1/0/1, row-major.
export function newGrid(W, H) {
  return new Int8Array(W * H).fill(-1);
}
function lineOffStride(puz, id) {
  // id < H: row id (off=id*W, stride=1, n=W); else column id-H.
  return id < puz.H
    ? { off: id * puz.W, stride: 1, n: puz.W, clues: puz.rows[id] }
    : { off: id - puz.H, stride: puz.W, n: puz.H, clues: puz.cols[id - puz.H] };
}

// Propagate line solving to a fixpoint. `dirty` is a Set of line ids
// (0..H-1 rows, H..H+W-1 columns) to (re)solve; null means all lines.
// Returns false on contradiction, true otherwise. Mutates grid.
export function propagate(puz, grid, work, dirty) {
  const { W, H } = puz;
  const queue = SCR.queue;
  queue.length = 0;
  const inQueue = SCR.inQueue;
  inQueue.fill(0);
  if (dirty) {
    for (const id of dirty) { queue.push(id); inQueue[id] = 1; }
  } else {
    for (let id = 0; id < H + W; id++) { queue.push(id); inQueue[id] = 1; }
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    const { off, stride, n, clues } = lineOffStride(puz, id);
    const changed = solveLineAt(grid, off, stride, n, clues, work);
    if (changed === null) return false;
    for (const p of changed) {
      const cid = id < H ? H + p : p;
      if (!inQueue[cid]) { queue.push(cid); inQueue[cid] = 1; }
    }
  }
  return true;
}

export function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

// Verify a complete grid against all clues (independent of the solver).
export function verifyGrid(puz, grid) {
  const { W, H, rows, cols } = puz;
  for (let r = 0; r < H; r++) {
    if (!lineMatches(grid, r * W, 1, W, rows[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    if (!lineMatches(grid, c, W, H, cols[c])) return false;
  }
  return true;
}
function lineMatches(grid, off, stride, n, clues) {
  const runs = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[off + i * stride] === 1) run++;
    else if (run > 0) { runs.push(run); run = 0; }
  }
  if (run > 0) runs.push(run);
  if (runs.length !== clues.length) return false;
  for (let i = 0; i < runs.length; i++) if (runs[i] !== clues[i]) return false;
  return true;
}

// Pick the undecided line to branch on: the one with the fewest consistent
// placements. Lines are tried in order of fewest unknown cells (a good
// proxy), and the scan stops early once a line with very few placements is
// found, so a search node does not pay a placement count for every line.
function pickBranchLine(puz, g, work) {
  const { W, H, rows, cols } = puz;
  const cands = [];
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) if (g[r * W + c] === -1) unk++;
    if (unk) cands.push({ id: r, unk });
  }
  for (let c = 0; c < W; c++) {
    let unk = 0;
    for (let r = 0; r < H; r++) if (g[r * W + c] === -1) unk++;
    if (unk) cands.push({ id: H + c, unk });
  }
  if (!cands.length) return null;
  cands.sort((a, b) => a.unk - b.unk);
  let best = null, bestCount = Infinity;
  let counted = 0;
  for (const cand of cands) {
    const { off, stride, n, clues } = lineOffStride(puz, cand.id);
    const cnt = countLineAt(g, off, stride, n, clues, work);
    counted++;
    if (cnt === 0) return { id: cand.id, count: 0 };
    if (cnt < bestCount) { bestCount = cnt; best = cand; }
    if (bestCount <= 4 || counted >= 12) break;
  }
  return { id: best.id, count: bestCount };
}

// Lines to re-solve after one line's cells changed: the crossing lines of
// every cell whose value changed. `before`/`after` are the line's values.
function dirtyForLine(puz, before, after, lineId) {
  const dirty = new Set();
  const isRow = lineId < puz.H;
  for (let i = 0; i < before.length; i++) {
    if (before[i] !== after[i]) dirty.add(isRow ? puz.H + i : i);
  }
  return dirty;
}

function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
  }
}

// Depth-first search with propagation. `budget` is { limit } on the global
// work counter; search stops when work.n >= budget.limit. `rng` is the
// seeded PRNG for value ordering. Returns the solved grid, or null when
// the budget ran out / no solution found.
export function search(puz, grid, work, budget, rng) {
  const { W, H } = puz;
  const rec = (g, dirty) => {
    if (!propagate(puz, g, work, dirty)) return null;
    if (isSolved(g)) return g;
    if (work.n >= budget.limit) return null;
    const pick = pickBranchLine(puz, g, work);
    if (!pick) return null; // no undecided line but grid unsolved: guard
    if (pick.count === 0) return null;
    const { off, stride, n, clues } = lineOffStride(puz, pick.id);
    if (pick.count <= MAX_PLACEMENT_BRANCH) {
      const placements = enumLineAt(g, off, stride, n, clues, MAX_PLACEMENT_BRANCH, work);
      if (!placements || !placements.length) return null;
      shuffleInPlace(placements, rng);
      const before = new Int8Array(n);
      for (let i = 0; i < n; i++) before[i] = g[off + i * stride];
      for (const pl of placements) {
        if (work.n >= budget.limit) return null;
        const g2 = Int8Array.from(g);
        if (pick.id < H) {
          for (let c = 0; c < W; c++) g2[pick.id * W + c] = pl[c];
        } else {
          const cc = pick.id - H;
          for (let r = 0; r < H; r++) g2[r * W + cc] = pl[r];
        }
        const res = rec(g2, dirtyForLine(puz, before, pl, pick.id));
        if (res) return res;
      }
      return null;
    }
    // Too many placements: branch on the line's most balanced cell, chosen
    // by exact placement marginals; try the likelier value first.
    const marg = marginalsAt(g, off, stride, n, clues, work);
    if (!marg) return null;
    let cell = -1, bestDiff = Infinity, tryFirst = 1;
    for (let i = 0; i < n; i++) {
      if (g[off + i * stride] !== -1) continue;
      const f = marg.fill[i], e = marg.empty[i];
      if (f + e === 0) continue;
      const diff = Math.abs(f - e) / (f + e);
      if (diff < bestDiff) { bestDiff = diff; cell = i; tryFirst = f >= e ? 1 : 0; }
    }
    if (cell === -1) return null;
    const idx = pick.id < H ? pick.id * W + cell : cell * W + (pick.id - H);
    const cellDirty = new Set(pick.id < H ? [pick.id, H + cell] : [cell, pick.id]);
    for (const v of [tryFirst, 1 - tryFirst]) {
      if (work.n >= budget.limit) return null;
      const g2 = Int8Array.from(g);
      g2[idx] = v;
      const res = rec(g2, cellDirty);
      if (res) return res;
    }
    return null;
  };
  return rec(grid, null);
}

// Greedy completion fallback: when the search budget runs out, try to
// complete the grid by repeatedly applying the first consistent placement
// of the most constrained undecided line. Returns a grid (possibly still
// partial) -- never null.
export function greedyComplete(puz, grid, work, budget) {
  const { W, H } = puz;
  const g = Int8Array.from(grid);
  if (!propagate(puz, g, work, null)) return g;
  for (let iter = 0; iter < W * H + 10; iter++) {
    if (isSolved(g)) return g;
    if (work.n >= budget.limit) break;
    const pick = pickBranchLine(puz, g, work);
    if (!pick || pick.count === 0) return g;
    const { off, stride, n, clues } = lineOffStride(puz, pick.id);
    const placements = enumLineAt(g, off, stride, n, clues, 1, work);
    if (!placements || !placements.length) return g;
    const pl = placements[0];
    const before = new Int8Array(n);
    for (let i = 0; i < n; i++) before[i] = g[off + i * stride];
    if (pick.id < H) {
      for (let c = 0; c < W; c++) g[pick.id * W + c] = pl[c];
    } else {
      const cc = pick.id - H;
      for (let r = 0; r < H; r++) g[r * W + cc] = pl[r];
    }
    if (!propagate(puz, g, work, dirtyForLine(puz, before, pl, pick.id))) {
      // Greedy pick contradicted: give up on this puzzle, leave the grid
      // as it stands (unknowns become EMPTY at output time).
      return g;
    }
  }
  return g;
}

// Shaving (placement probing / singleton consistency): for the most
// constrained undecided lines, try every placement, propagate each, and set
// every cell that agrees across all surviving placements. This finds forced
// cells that plain line solving misses (a placement may contradict a
// crossing line only after propagation). Returns true if the grid changed,
// false if nothing was learned, null on contradiction. `cap` bounds the
// work spent (work.n is global).
export function shave(puz, grid, work, cap) {
  const { W, H } = puz;
  // Candidate lines: undecided, with few placements, most constrained first.
  const cands = [];
  for (let r = 0; r < H; r++) {
    let unk = false;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === -1) { unk = true; break; }
    if (!unk) continue;
    const cnt = countLineAt(grid, r * W, 1, W, puz.rows[r], work);
    if (cnt === 0) return null;
    if (cnt <= MAX_SHAVE_PLACEMENTS) cands.push({ id: r, count: cnt });
  }
  for (let c = 0; c < W; c++) {
    let unk = false;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === -1) { unk = true; break; }
    if (!unk) continue;
    const cnt = countLineAt(grid, c, W, H, puz.cols[c], work);
    if (cnt === 0) return null;
    if (cnt <= MAX_SHAVE_PLACEMENTS) cands.push({ id: H + c, count: cnt });
  }
  if (!cands.length) return false;
  cands.sort((a, b) => a.count - b.count);
  let changedAny = false;
  for (const { id } of cands.slice(0, MAX_SHAVE_LINES)) {
    if (work.n >= cap) break;
    const { off, stride, n, clues } = lineOffStride(puz, id);
    const placements = enumLineAt(grid, off, stride, n, clues, MAX_SHAVE_PLACEMENTS, work);
    if (!placements || !placements.length) return null;
    const before = new Int8Array(n);
    for (let i = 0; i < n; i++) before[i] = grid[off + i * stride];
    const survivors = [];
    for (const pl of placements) {
      if (work.n >= cap) break;
      const g2 = Int8Array.from(grid);
      if (id < H) {
        for (let c = 0; c < W; c++) g2[id * W + c] = pl[c];
      } else {
        const cc = id - H;
        for (let r = 0; r < H; r++) g2[r * W + cc] = pl[r];
      }
      if (propagate(puz, g2, work, dirtyForLine(puz, before, pl, id))) survivors.push(g2);
    }
    if (!survivors.length) return null;
    let changedThisLine = false;
    if (survivors.length === 1) {
      grid.set(survivors[0]);
      changedThisLine = true;
    } else {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== -1) continue;
        const v = survivors[0][i];
        let agree = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s][i] !== v) { agree = false; break; }
        }
        if (agree) { grid[i] = v; changedThisLine = true; }
      }
    }
    if (changedThisLine) {
      changedAny = true;
      if (!propagate(puz, grid, work, null)) return null;
      if (isSolved(grid)) return true;
    }
  }
  return changedAny;
}

// Solve one puzzle. Returns { grid, solved } -- grid is complete (-1s
// replaced by EMPTY) so the caller can always write a valid-format answer.
export function solvePuzzle(puz, work, budget) {
  const rng = mulberry32((0x9E3779B9 + (++solveCounter) * 0x9E3779B9) >>> 0);
  const allowance = Math.max(0, budget.limit - work.n);
  const startWork = work.n;
  for (let round = 0; round < ROUND_FRACTIONS.length; round++) {
    const grid = newGrid(puz.W, puz.H);
    const roundLimit = startWork + Math.floor(allowance * ROUND_FRACTIONS[round]);
    if (!propagate(puz, grid, work, null)) continue;
    // Shave first: probing the most constrained lines often decides many
    // cells (or the whole puzzle) before the DFS starts.
    const shaveCap = Math.min(roundLimit, work.n + SHAVE_WORK_CAP);
    const shaved = shave(puz, grid, work, shaveCap);
    if (shaved === null) continue;
    if (isSolved(grid)) return { grid, solved: true };
    const solved = search(puz, grid, work, { limit: Math.min(budget.limit, roundLimit) }, rng);
    if (solved) return { grid: solved, solved: true };
    if (work.n >= budget.limit) break;
  }
  // The search budget is spent: the greedy fallback gets a small extra
  // allowance so it can still complete an answer for this puzzle.
  const grid = newGrid(puz.W, puz.H);
  const g = greedyComplete(puz, grid, work, { limit: budget.limit + FALLBACK_WORK });
  for (let i = 0; i < g.length; i++) if (g[i] === -1) g[i] = 0;
  return { grid: g, solved: verifyGrid(puz, g) };
}

// ---------------------------------------------------------------- main
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const work = { n: 0 };
  const budget = { limit: TOTAL_WORK_LIMIT };
  let ids = [];
  try {
    ids = readdirSync(inputDir)
      .filter((d) => /^i\d+$/.test(d))
      .sort();
  } catch { /* no input dir: nothing to answer */ }
  // Fall back to any directory holding a puzzle.txt, and to a bare
  // puzzle.txt in the input dir itself (id "i001").
  if (!ids.length && existsSync(join(inputDir, 'puzzle.txt'))) ids = ['.'];
  if (!ids.length) {
    try {
      ids = readdirSync(inputDir)
        .filter((d) => existsSync(join(inputDir, d, 'puzzle.txt')))
        .sort();
    } catch { /* ignore */ }
  }
  let remaining = ids.length || 1;
  for (const id of ids) {
    const dir = id === '.' ? inputDir : join(inputDir, id);
    const outId = id === '.' ? 'i001' : id;
    let text;
    try {
      text = readFileSync(join(dir, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    let puz;
    try {
      puz = parsePuzzleText(text);
    } catch {
      continue;
    }
    // This puzzle's share of the remaining budget (it may borrow up to
    // BORROW_MULTIPLE times its fair share; the rest keep theirs).
    const share = Math.max(1000, Math.floor((budget.limit - work.n) / remaining));
    const localBudget = { limit: work.n + Math.floor(share * BORROW_MULTIPLE) };
    const { grid } = solvePuzzle(puz, work, localBudget);
    const outDir = join(outputDir, outId);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), formatSolution(grid, puz.W, puz.H));
    remaining--;
  }
}

const isMain = process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1];
if (isMain) main();
