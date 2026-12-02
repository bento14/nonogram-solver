// Nonogram solver entry for make.fun nonogram-solver-01-run-20261202.
//
// Strategy: exact line solving by dynamic programming, propagation to a
// fixed point, line probing (enumerate a line's few consistent placements,
// drop the ones propagation refutes, keep what they agree on), and
// depth-first search over the most constrained line. All budgets are
// counted in line solves, never the wall clock, so two runs agree byte
// for byte. Node 22 runs this file as-is (erasable TypeScript only).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Line DP. Scratch buffers are allocated once for the longest line and reused.
// solveLine(line, clue, out): writes into `out` every cell all consistent
// placements agree on (UNKNOWN where they disagree); returns false when no
// placement fits. countPlacements caps the count at `cap`.
// ---------------------------------------------------------------------------
class LineDP {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Float64Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    const W1 = maxLen + 1;
    const W2 = maxLen + 2;
    this.fwd = new Uint8Array((maxBlocks + 1) * W1);
    this.bwd = new Uint8Array((maxBlocks + 1) * W2);
    this.cnt = new Float64Array((maxBlocks + 1) * W1);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
  }

  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwd, bwd, emptyBefore, filledBefore, canEmpty, fillMark } = this;
    // Buffers are reused across calls: cells the loops never write (notably
    // bwd[j][L], which an earlier call may have written as its base row)
    // must start at 0, or stale values corrupt the tables.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]!++;
        fillMark[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of consistent placements, capped at cap (returns cap+1 when more). */
  count(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const { cnt, emptyBefore, filledBefore } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
    const add = (a: number, b: number): number => {
      const s = a + b;
      return s > cap ? cap + 1 : s;
    };
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      for (let i = 0; i <= L; i++) {
        let v = 0;
        if (i > 0 && line[i - 1] !== FILLED) v = add(v, cnt[j * W1 + i - 1]!);
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v = add(v, cnt[s]!);
          else if (s >= 1 && line[s - 1] !== FILLED) v = add(v, cnt[(j - 1) * W1 + s - 1]!);
        }
        cnt[j * W1 + i] = v;
      }
    }
    return cnt[k * W1 + L]!;
  }
}

// ---------------------------------------------------------------------------
// Solver state for one puzzle.
// ---------------------------------------------------------------------------
class Solver {
  p: Puzzle;
  dp: LineDP;
  work: number;
  budget: number;
  nodes: number;
  nodeBudget: number;
  out: boolean;
  searchWork = 0;
  searchNodes = 0;
  searchMs = 0;

  constructor(p: Puzzle, budget: number, nodeBudget: number) {
    this.p = p;
    const maxLen = Math.max(p.width, p.height);
    let maxBlocks = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
    this.dp = new LineDP(maxLen, maxBlocks);
    this.work = 0;
    this.budget = budget;
    this.nodes = 0;
    this.nodeBudget = nodeBudget;
    this.out = false;
  }

  /** Propagate to a fixed point. Returns 'solved' | 'stuck' | 'contradiction'.
   * dirtyRows/dirtyCols (null = all) seed which lines need re-solving: the
   * parent's grid is already at a fixed point, so only lines touching a
   * changed cell can yield new information. */
  propagate(grid: Int8Array, dirtyRows: Uint8Array | null = null, dirtyCols: Uint8Array | null = null): string {
    const { width: W, height: H } = this.p;
    const rowDirty = dirtyRows ? dirtyRows.slice() : new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ? dirtyCols.slice() : new Uint8Array(W).fill(1);
    const rowBuf = new Int8Array(W);
    const rowOut = new Int8Array(W);
    const colBuf = new Int8Array(H);
    const colOut = new Int8Array(H);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x]!;
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.out = true;
          return 'stuck';
        }
        if (!this.dp.solve(rowBuf, this.p.rows[y]!, rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x]!;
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
          colBuf[y] = grid[y * W + x]!;
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.out = true;
          return 'stuck';
        }
        if (!this.dp.solve(colBuf, this.p.cols[x]!, colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  /** Count unknown cells in a row / column. */
  unknownsRow(grid: Int8Array, y: number): number {
    let n = 0;
    const { width: W } = this.p;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    return n;
  }

  unknownsCol(grid: Int8Array, x: number): number {
    let n = 0;
    const { width: W, height: H } = this.p;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    return n;
  }

  /** Enumerate a line's consistent placements as block-start arrays, up to cap. */
  enumPlacements(line: Int8Array, clue: number[], cap: number): number[][] {
    const L = line.length;
    const k = clue.length;
    const out: number[][] = [];
    const starts: number[] = [];
    // Feasibility via the DP tables: recompute fwd/bwd by calling solve on a copy? Instead
    // do a direct recursive search with prefix feasibility checks.
    const emptyBefore = new Int32Array(L + 1);
    const filledBefore = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
    const rec = (j: number, pos: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        // pos can pass L when the last block ends exactly at the line's end;
        // the tail starts at the last block's end (pos-1), not at pos.
        if (noFilled(Math.min(Math.max(0, pos - 1), L), L)) out.push(starts.slice());
        return;
      }
      const len = clue[j]!;
      // latest start so the remaining blocks still fit
      let rem = 0;
      for (let t = j + 1; t < k; t++) rem += clue[t]! + 1;
      const last = L - len - rem;
      for (let s = pos; s <= last; s++) {
        if (out.length >= cap) return;
        if (!noEmpty(s, s + len)) continue;
        // The gap before this block starts at the previous block's end (pos-1),
        // not at pos: a FILLED cell there is uncovered by any block.
        if (!noFilled(Math.max(0, pos - 1), s)) continue;
        // the cell before the block must be empty (or s == 0); if s > 0 and line[s-1] is FILLED it's covered above
        starts.push(s);
        rec(j + 1, s + len + 1);
        starts.pop();
        // if this cell is FILLED it must belong to this block: no later start can cover it
        if (line[s] === FILLED) break;
        if (s < L && line[s] === FILLED) break;
      }
    };
    rec(0, 0);
    return out;
  }

  /** The line (row or column) with the fewest consistent placements in [2, cap].
   * Only lines with at most maxUnknowns unknown cells are counted: counting a
   * wide-open line costs the same but almost never yields a small count. */
  pickLine(grid: Int8Array, cap: number, maxUnknowns = 16): { isRow: boolean; index: number; count: number } | null {
    const { width: W, height: H } = this.p;
    let best: { isRow: boolean; index: number; count: number } | null = null;
    const rowBuf = new Int8Array(W);
    const colBuf = new Int8Array(H);
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0 || unknown > maxUnknowns) continue;
      const c = this.dp.count(rowBuf, this.p.rows[y]!, cap);
      if (c >= 2 && c <= cap && (!best || c < best.count)) best = { isRow: true, index: y, count: c };
      if (best && best.count === 2) return best;
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0 || unknown > maxUnknowns) continue;
      const c = this.dp.count(colBuf, this.p.cols[x]!, cap);
      if (c >= 2 && c <= cap && (!best || c < best.count)) best = { isRow: false, index: x, count: c };
      if (best && best.count === 2) return best;
    }
    return best;
  }

  /** Apply a placement's block starts to a line inside grid.
   * Returns the changed positions along the line, or null on conflict. */
  applyPlacement(grid: Int8Array, isRow: boolean, index: number, starts: number[], clue: number[]): number[] | null {
    const { width: W } = this.p;
    const L = isRow ? W : this.p.height;
    const line = new Int8Array(L);
    for (let i = 0; i < L; i++) line[i] = isRow ? grid[index * W + i]! : grid[i * W + index]!;
    for (let j = 0; j < clue.length; j++) {
      const s = starts[j]!;
      const len = clue[j]!;
      for (let c = s; c < s + len; c++) {
        if (line[c] === EMPTY) return null;
        line[c] = FILLED;
      }
      if (s > 0 && line[s - 1] === FILLED) return null;
      if (s + len < L && line[s + len] === FILLED) return null;
    }
    // every FILLED cell must be inside a block
    const covered = new Uint8Array(L);
    for (let j = 0; j < clue.length; j++) {
      for (let c = starts[j]!; c < starts[j]! + clue[j]!; c++) covered[c] = 1;
    }
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED && !covered[i]) return null;
      if (line[i] === UNKNOWN && !covered[i]) line[i] = EMPTY;
    }
    const changed: number[] = [];
    for (let i = 0; i < L; i++) {
      const before = isRow ? grid[index * W + i]! : grid[i * W + index]!;
      if (line[i] !== before) {
        changed.push(i);
        if (isRow) grid[index * W + i] = line[i]!;
        else grid[i * W + index] = line[i]!;
      }
    }
    return changed;
  }

  /** Line probing: pick the most constrained line, try its placements, keep survivors.
   * At the root it runs up to 16 rounds; inside the DFS a few rounds per node
   * (each probe propagation is incremental, seeded from the placement's changes). */
  lineProbe(grid: Int8Array, maxRounds = 16): string {
    const { width: W, height: H } = this.p;
    for (let round = 0; round < maxRounds; round++) {
      const st = this.propagate(grid);
      if (st !== 'stuck' || this.out) return st;
      const pick = this.pickLine(grid, 8);
      if (!pick) return 'stuck';
      const clue = pick.isRow ? this.p.rows[pick.index]! : this.p.cols[pick.index]!;
      const L = pick.isRow ? W : H;
      const line = new Int8Array(L);
      for (let i = 0; i < L; i++) line[i] = pick.isRow ? grid[pick.index * W + i]! : grid[i * W + pick.index]!;
      const placements = this.enumPlacements(line, clue, 8);
      if (placements.length === 0) return 'contradiction';
      const survivors: number[][] = [];
      for (const pl of placements) {
        const g = grid.slice();
        const changed = this.applyPlacement(g, pick.isRow, pick.index, pl, clue);
        if (changed === null) continue;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (pick.isRow) {
          dr[pick.index] = 1;
          for (const i of changed) dc[i] = 1;
        } else {
          dc[pick.index] = 1;
          for (const i of changed) dr[i] = 1;
        }
        const s = this.propagate(g, dr, dc);
        if (this.out) return 'stuck';
        if (s === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (s === 'stuck') survivors.push(pl);
      }
      if (survivors.length === 0) return 'contradiction';
      if (survivors.length === 1) {
        if (this.applyPlacement(grid, pick.isRow, pick.index, survivors[0]!, clue) === null) return 'contradiction';
        continue;
      }
      // cells every survivor agrees on
      let forced = 0;
      const first = survivors[0]!;
      const covered0 = new Uint8Array(L);
      for (let j = 0; j < clue.length; j++) {
        for (let c = first[j]!; c < first[j]! + clue[j]!; c++) covered0[c] = 1;
      }
      for (let i = 0; i < L; i++) {
        if (line[i] !== UNKNOWN) continue;
        let allFilled = true;
        let allEmpty = true;
        for (const pl of survivors) {
          let cov = false;
          for (let j = 0; j < clue.length; j++) {
            if (i >= pl[j]! && i < pl[j]! + clue[j]!) {
              cov = true;
              break;
            }
          }
          if (cov) allEmpty = false;
          else allFilled = false;
        }
        const cell = pick.isRow ? pick.index * W + i : i * W + pick.index;
        if (allFilled) {
          grid[cell] = FILLED;
          forced++;
        } else if (allEmpty) {
          grid[cell] = EMPTY;
          forced++;
        }
      }
      if (forced === 0) return 'stuck';
    }
    return 'stuck';
  }

  /** Depth-first search; returns a solved grid or null. `depth` 0 is the root.
   * dirtyRows/dirtyCols seed propagation: only lines touching a change since
   * the parent's fixed point can yield new information. */
  dfs(grid: Int8Array, depth: number, dirtyRows: Uint8Array | null = null, dirtyCols: Uint8Array | null = null): Int8Array | null {
    if (this.out || ++this.nodes > this.nodeBudget) {
      this.out = true;
      return null;
    }
    const { width: W, height: H } = this.p;
    let st = this.propagate(grid, dirtyRows, dirtyCols);
    if (this.out) return null;
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    // Probe the most constrained line every node: trying each of its few
    // placements and keeping what all survivors agree on prunes far more
    // than the placements cost. More rounds at the root.
    st = this.lineProbe(grid, depth === 0 ? 16 : 4);
    if (this.out) return null;
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    // Placement branching: a line with few consistent placements decides a
    // whole line at once, far stronger than guessing one cell.
    const pick = this.pickLine(grid, 8);
    if (pick) {
      const clue = pick.isRow ? this.p.rows[pick.index]! : this.p.cols[pick.index]!;
      const L = pick.isRow ? W : H;
      const line = new Int8Array(L);
      for (let i = 0; i < L; i++) line[i] = pick.isRow ? grid[pick.index * W + i]! : grid[i * W + pick.index]!;
      const placements = this.enumPlacements(line, clue, 8);
      for (const pl of placements) {
        const g = grid.slice();
        const changed = this.applyPlacement(g, pick.isRow, pick.index, pl, clue);
        if (changed === null) continue;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (pick.isRow) {
          dr[pick.index] = 1;
          for (const i of changed) dc[i] = 1;
        } else {
          dc[pick.index] = 1;
          for (const i of changed) dr[i] = 1;
        }
        const r = this.dfs(g, depth + 1, dr, dc);
        if (r) return r;
        if (this.out) return null;
      }
      return null;
    }
    // Fallback: branch on one cell whose row + column have the fewest unknowns.
    let cell = -1;
    let bestScore = Infinity;
    for (let y = 0; y < H; y++) {
      const rn = this.unknownsRow(grid, y);
      if (rn === 0) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const score = rn + this.unknownsCol(grid, x);
        if (score < bestScore) {
          bestScore = score;
          cell = y * W + x;
        }
      }
    }
    if (cell < 0) return null;
    // Value order: majority vote of the cell's row placements (one capped
    // enumeration), filled first on a tie.
    let order: number[] = [FILLED, EMPTY];
    const y = (cell / W) | 0;
    const x = cell % W;
    const rowLine = grid.subarray(y * W, (y + 1) * W);
    const placements = this.enumPlacements(rowLine, this.p.rows[y]!, 24);
    if (placements.length >= 2) {
      let f = 0;
      for (const pl of placements) {
        for (let j = 0; j < this.p.rows[y]!.length; j++) {
          if (x >= pl[j]! && x < pl[j]! + this.p.rows[y]![j]!) {
            f++;
            break;
          }
        }
      }
      if (f * 2 < placements.length) order = [EMPTY, FILLED];
    }
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[y] = 1;
    dc[x] = 1;
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g, depth + 1, dr, dc);
      if (r) return r;
      if (this.out) return null;
    }
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.p.width * this.p.height);
    const t0 = Date.now();
    const solved = this.dfs(grid, 0);
    const searchWork = this.work;
    const searchNodes = this.nodes;
    const searchMs = Date.now() - t0;
    this.searchWork = searchWork;
    this.searchNodes = searchNodes;
    this.searchMs = searchMs;
    console.error(`  search: work=${searchWork} nodes=${searchNodes} ms=${searchMs}${solved ? '' : ' (unsolved, fallback)'}`);
    if (solved) return solved;
    // Fallback: best-effort propagated grid (unknowns written empty).
    const g = new Int8Array(this.p.width * this.p.height);
    this.out = false;
    this.work = 0;
    this.propagate(g);
    return g;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
// Budgets are by work (line solves), never the clock: two runs must write
// identical bytes. Calibrated 2026-12-02 after the server's dev-phase grade
// run timed out: locally the old budgets took ~40 s on practice (~55 s on a
// fresh draw) of the 60 s wall, and the server sandbox runs slower, so the
// old run timed out. Small puzzles solve in milliseconds; the 40-50 tier
// solves that solve at all do so within ~35k work (observed max over 4
// drawn sets), so 60k keeps every observed solve with headroom while an
// unsolved one costs ~1.5 s instead of ~13 s; the 60-70 tier never solved
// in testing at 150k, so 12k only pays for propagation plus a little
// probing. Worst case is now ~6 s locally, ~3x headroom for a slower
// server and a harder draw.
ids.forEach((id) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const size = Math.max(puzzle.width, puzzle.height);
  const budget = size <= 30 ? 150_000 : size <= 50 ? 60_000 : 12_000;
  const solver = new Solver(puzzle, budget, 200_000);
  const grid = solver.solve();
  process.stderr.write(`${id}: ${puzzle.width}x${puzzle.height} work=${solver.searchWork} nodes=${solver.searchNodes} ms=${solver.searchMs} out=${solver.out} solved=${verify(puzzle, grid)}\n`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
});
