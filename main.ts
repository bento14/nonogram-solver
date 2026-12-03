// Nonogram solver entry for make.fun nonogram-solver-01-run-20261202 (v2).
//
// Approach: exact per-line solving by forward/backward reachability, run to
// a fixed point over rows and columns; then full cell probing (every unknown
// cell tried both ways, keeping what both trials agree on and adopting the
// surviving trial when the other contradicts); then depth-first search that
// branches on the first unknown cell of the most nearly finished line, with
// propagation seeded to the branched cell's lines at every node. Every
// budget is counted in line solves, never the wall clock, so two runs agree
// byte for byte. Node 22 runs this file as-is (erasable TypeScript).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction' | 'over';
type Caps = { prop: number; probe: number; dfs: number };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const parse = (s: string): number[] => (s === '0' ? [] : s.split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(parse),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(parse),
  };
}

/**
 * A work budget counted in line solves. A child budget spends into its
 * parent as well, so a phase's own cap and the run-wide cap both bind.
 */
class Budget {
  work = 0;
  limit: number;
  parent: Budget | null;
  constructor(limit: number, parent: Budget | null = null) {
    this.limit = limit;
    this.parent = parent;
  }
  get over(): boolean {
    return this.work >= this.limit || (this.parent !== null && this.parent.over);
  }
  /** Spend one line solve; false when any budget in the chain is spent. */
  spend(): boolean {
    if (this.over) return false;
    let node: Budget | null = this;
    while (node !== null) {
      node.work++;
      node = node.parent;
    }
    return true;
  }
  child(limit: number): Budget {
    return new Budget(limit, this);
  }
}

/**
 * One puzzle's solver. All scratch arrays are allocated once here and reused
 * by every line solve, so a line solve allocates nothing.
 */
class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  fwd: Uint8Array;
  bwd: Uint8Array;
  prefF: Int32Array;
  prefE: Int32Array;
  mark: Int32Array;
  canE: Uint8Array;
  line: Int8Array;
  out: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;

  constructor(p: Puzzle) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    const L = Math.max(p.width, p.height);
    let K = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > K) K = c.length;
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.prefF = new Int32Array(L + 1);
    this.prefE = new Int32Array(L + 1);
    this.mark = new Int32Array(L + 1);
    this.canE = new Uint8Array(L);
    this.line = new Int8Array(L);
    this.out = new Int8Array(L);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
  }

  /**
   * One line solved exactly. `cells` holds the line's current values; the
   * cells every consistent placement agrees on are written to `out`.
   * Returns false when no placement fits the line at all.
   */
  solveLine(cells: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = cells.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwd, bwd, prefF, prefE, mark, canE } = this;
    // The scratch tables are shared across calls with different line
    // lengths, so clear the region this call uses: the DP reads boundary
    // cells (fwd[j][0], bwd[j][L], bwd[j][L+1]) it never writes.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (cells[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (cells[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && prefE[i] - prefE[s] === 0) {
            if (j === 1) ok = fwd[s] ? 1 : 0;
            else if (s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;
    // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (cells[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && prefE[e] - prefE[i] === 0) {
            if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
            else if (e < L && cells[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    // canE[c]: some consistent placement leaves cell c empty.
    for (let c = 0; c < L; c++) {
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
          e = 1;
          break;
        }
      }
      canE[c] = e;
    }
    // mark[] is a difference array over the cells some placement fills.
    mark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (prefE[s + len] - prefE[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        mark[s]++;
        mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      let f = run > 0;
      let e = canE[c] === 1;
      if (cells[c] === FILLED) e = false;
      if (cells[c] === EMPTY) f = false;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Whether a grid with no unknown cell satisfies every clue. */
  verify(grid: Int8Array): boolean {
    const { width: W, height: H } = this;
    for (let y = 0; y < H; y++) {
      let run = 0;
      let bi = 0;
      for (let x = 0; x <= W; x++) {
        const v = x < W ? grid[y * W + x]! : EMPTY;
        if (v === FILLED) run++;
        else if (run > 0) {
          if (this.rows[y]![bi++] !== run) return false;
          run = 0;
        }
      }
      if (bi !== this.rows[y]!.length) return false;
    }
    for (let x = 0; x < W; x++) {
      let run = 0;
      let bi = 0;
      for (let y = 0; y <= H; y++) {
        const v = y < H ? grid[y * W + x]! : EMPTY;
        if (v === FILLED) run++;
        else if (run > 0) {
          if (this.cols[x]![bi++] !== run) return false;
          run = 0;
        }
      }
      if (bi !== this.cols[x]!.length) return false;
    }
    return true;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). With
   * `seeds` only the seeded lines start dirty; otherwise all of them do.
   */
  propagate(grid: Int8Array, budget: Budget, seeds: { rows: number[]; cols: number[] } | null): Status {
    const { width: W, height: H } = this;
    const { rowDirty, colDirty, line, out } = this;
    rowDirty.fill(0);
    colDirty.fill(0);
    if (seeds === null) {
      rowDirty.fill(1);
      colDirty.fill(1);
    } else {
      for (const y of seeds.rows) rowDirty[y] = 1;
      for (const x of seeds.cols) colDirty[x] = 1;
    }
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          line[x] = grid[y * W + x]!;
          if (line[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!budget.spend()) return 'over';
        if (!this.solveLine(line.subarray(0, W), this.rows[y]!, out)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (out[x] !== line[x]) {
            grid[y * W + x] = out[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          line[y] = grid[y * W + x]!;
          if (line[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!budget.spend()) return 'over';
        if (!this.solveLine(line.subarray(0, H), this.cols[x]!, out)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (out[y] !== line[y]) {
            grid[y * W + x] = out[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  /**
   * Probing on `grid` (changed in place): propagate, then try every unknown
   * cell both ways. A value that contradicts is ruled out; when one side
   * contradicts the other side's whole trial grid is adopted; when both
   * survive, the cells they agree on are kept. Repeats until a full pass
   * moves nothing.
   */
  probe(grid: Int8Array, budget: Budget): Status {
    let r = this.propagate(grid, budget, null);
    if (r !== 'stuck') return r;
    const { width: W } = this;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const y = (cell / W) | 0;
        const x = cell % W;
        const trials: { grid: Int8Array; status: Status }[] = [];
        for (const value of [FILLED, EMPTY]) {
          const trial = grid.slice();
          trial[cell] = value;
          const s = this.propagate(trial, budget, { rows: [y], cols: [x] });
          trials.push({ grid: trial, status: s });
          if (s === 'solved') {
            grid.set(trial);
            return 'solved';
          }
          if (budget.over) return 'over';
        }
        const [a, b] = trials as [{ grid: Int8Array; status: Status }, { grid: Int8Array; status: Status }];
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            r = this.propagate(grid, budget, null);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
        if (budget.over) return 'over';
      }
    }
    return 'stuck';
  }

  /** The first unknown cell of the line with the fewest unknown cells. */
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Depth-first search over single-cell branches. The grid handed in is at
   * a fixed point, so each node propagates only from the branched cell's
   * row and column. Returns the solved grid, or null when the budget runs
   * out or the tree is exhausted without a solution.
   */
  search(grid: Int8Array, budget: Budget, depth: number, seeds: { rows: number[]; cols: number[] } | null): Int8Array | null {
    if (budget.over || depth > 500) return null;
    const status = this.propagate(grid, budget, seeds);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    const y = (cell / this.width) | 0;
    const x = cell % this.width;
    for (const value of [FILLED, EMPTY]) {
      const next = grid.slice();
      next[cell] = value;
      const found = this.search(next, budget, depth + 1, { rows: [y], cols: [x] });
      if (found !== null) return found;
      if (budget.over) return null;
    }
    return null;
  }

  /**
   * Solve one puzzle. Each phase (propagate, probe, search) has its own
   * cap inside the run-wide budget. The grid returned is solved, or a
   * fallback grid (unknown cells empty) that keeps the instance answered.
   */
  solve(caps: Caps, global: Budget): Int8Array {
    const grid = new Int8Array(this.width * this.height);
    const local = new Budget(caps.prop + caps.probe + caps.dfs, global);
    let status = this.propagate(grid, local.child(caps.prop), null);
    if (status === 'solved') return grid;
    if (status === 'stuck') {
      status = this.probe(grid, local.child(caps.probe));
      if (status === 'solved') return grid;
    }
    if (status === 'stuck' || status === 'over') {
      const found = this.search(grid, local.child(caps.dfs), 0, null);
      if (found !== null) return found;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    return grid;
  }
}

/** Work caps for one puzzle, by its size: mid-size puzzles get the probing. */
function capsFor(cells: number): Caps {
  if (cells <= 1200) return { prop: 5000, probe: 30000, dfs: 30000 };
  if (cells <= 2600) return { prop: 5000, probe: 200000, dfs: 100000 };
  return { prop: 3000, probe: 8000, dfs: 4000 };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const global = new Budget(280000);
for (const id of readdirSync(INPUT).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const grid = global.over
    ? new Int8Array(puzzle.width * puzzle.height).fill(EMPTY)
    : solver.solve(capsFor(puzzle.width * puzzle.height), global);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
