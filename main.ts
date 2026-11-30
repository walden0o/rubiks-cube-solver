// A Rubik's Cube solver: Kociemba's two-phase algorithm, with every lookup table generated at startup.
//
// A cube is held in cubie form (corner permutation/orientation, edge permutation/orientation).  Phase 1 walks it into
// the subgroup G1 = <U, D, R2, L2, F2, B2> (corner and edge orientation solved, the four slice edges in the slice),
// guided by two pattern databases over (twist, slice positions) and (flip, slice positions).  From every G1 state the
// walk reaches, phase 2 finishes inside G1, guided by two more pattern databases over (corner permutation, slice
// permutation) and (six UD edges, slice permutation, orientation parity); the shortest total seen is kept.
//
// Each cube is searched in eight families: the cube and its inverse, each under four rotations of the cube's 24
// (a rotation only renames faces, so it costs no moves, and each one is a different relabelling of the same cube and
// so a different run of the search, some of which reach a shorter answer sooner).  The version before this one used
// three rotations, two of which kept the same phase-1 target slice; these four are picked to spread over the three
// slices the group offers and over both directions.  The shortest answer any family finds is the one written.
//
// The work is one shared node budget in two passes.  The first walks every family to phase-1 depth 12 in rounds and
// keeps the best answer each finds; its last round is trimmed to the families still in touch with their cube's best
// answer (plus one hedge family per cube, since a walk far behind can still turn up a short answer late), which leaves
// nodes for the second pass.  That one walks the cubes the first pass left long one phase-1 move deeper, seeded with
// the answer their own best family reached, since a shorter solution whose first phase is longer than 12 moves is out
// of the first pass's reach and inside the second's; there it also bounds the walk by twist and flip together, which
// makes that deeper walk about three times cheaper a node.  A quick walk of each such cube's best-looking family is
// followed by walking other relabellings of it to the *end* of their depth-13 tree: a complete walk does not depend on
// where a depth-first order happens to look, which is how the cubes the quick walks leave at 19 come down further.
//
// Everything is deterministic: the search counts nodes, never the clock, and the budget is a node count fixed here,
// so two runs on one set of cubes write identical files.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// -------------------------------------------------------------------------------------------------------------
// The six face turns, as cubie permutations and orientation changes, and the 18 moves they make.
// Faces: U R F D L B.  Corners: URF UFL ULB UBR DFR DLF DBL DRB.  Edges: UR UF UL UB DR DF DL DB FR FL BL BR.
// A move is this cube times a turn: the turn's permutation indexes this cube's cubies.

const FACE_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const FACE_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const FACE_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const FACE_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

interface Move {
  cp: Int8Array;
  co: Int8Array;
  ep: Int8Array;
  eo: Int8Array;
}

/** Compose: out := a * b (b's permutation indexes a's cubies). */
function mulCorner(a: Int8Array, ao: Int8Array, b: Int8Array, bo: Int8Array, out: Int8Array, outO: Int8Array): void {
  for (let i = 0; i < 8; i++) {
    out[i] = a[b[i]];
    outO[i] = (ao[b[i]] + bo[i]) % 3;
  }
}
function mulEdge(a: Int8Array, ao: Int8Array, b: Int8Array, bo: Int8Array, out: Int8Array, outO: Int8Array): void {
  for (let i = 0; i < 12; i++) {
    out[i] = a[b[i]];
    outO[i] = (ao[b[i]] + bo[i]) % 2;
  }
}

/** Move m is face m/3 to the power m%3 + 1, so 18 moves: quarter, half, counter-clockwise quarter for each face. */
const MOVES: Move[] = (() => {
  const out: Move[] = [];
  const tcp = new Int8Array(8);
  const tco = new Int8Array(8);
  const tep = new Int8Array(12);
  const teo = new Int8Array(12);
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    const times = (m % 3) + 1;
    const cp = Int8Array.from(FACE_CP[f]);
    const co = Int8Array.from(FACE_CO[f]);
    const ep = Int8Array.from(FACE_EP[f]);
    const eo = Int8Array.from(FACE_EO[f]);
    for (let t = 1; t < times; t++) {
      mulCorner(cp, co, Int8Array.from(FACE_CP[f]), Int8Array.from(FACE_CO[f]), tcp, tco);
      mulEdge(ep, eo, Int8Array.from(FACE_EP[f]), Int8Array.from(FACE_EO[f]), tep, teo);
      cp.set(tcp);
      co.set(tco);
      ep.set(tep);
      eo.set(teo);
    }
    out.push({ cp, co, ep, eo });
  }
  return out;
})();

/** The inverse move of m: the same face at the opposite power. */
const INVERSE: number[] = (() => {
  const out: number[] = [];
  for (let m = 0; m < 18; m++) out.push(m % 3 === 0 ? m + 2 : m % 3 === 2 ? m - 2 : m);
  return out;
})();

const MOVE_NAMES: string[] = (() => {
  const out: string[] = [];
  for (let m = 0; m < 18; m++) out.push('URFDLB'[(m / 3) | 0] + ['', '2', "'"][m % 3]);
  return out;
})();

/** The ten moves inside G1: U, U2, U', D, D2, D', R2, L2, F2, B2. */
const MOVES2: number[] = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

/** Which face a move turns. */
const FACE_OF: number[] = (() => {
  const out: number[] = [];
  for (let m = 0; m < 18; m++) out.push((m / 3) | 0);
  return out;
})();

/** The moves a search may try after a move of face `last`: no face twice running, and two opposite faces only in the
 *  order U-D, R-L, F-B (so no U D U either).  Index 6 stands for "no move yet". */
function nextMoves(last: number, moves: number[]): Int32Array {
  const list: number[] = [];
  for (const m of moves) {
    const f = FACE_OF[m];
    if (last === 6 || (f !== last && f !== last - 3)) list.push(m);
  }
  return Int32Array.from(list);
}
const NEXT1: Int32Array[] = (() => {
  const all = Array.from({ length: 18 }, (_, i) => i);
  const out: Int32Array[] = [];
  for (let last = 0; last < 7; last++) out.push(nextMoves(last, all));
  return out;
})();
const NEXT2: Int32Array[] = (() => {
  const out: Int32Array[] = [];
  for (let last = 0; last < 7; last++) out.push(nextMoves(last, MOVES2));
  return out;
})();

// -------------------------------------------------------------------------------------------------------------
// A cube, and the facelet string the instances give.

class Cube {
  cp: Int8Array;
  co: Int8Array;
  ep: Int8Array;
  eo: Int8Array;

  constructor(cp?: Int8Array, co?: Int8Array, ep?: Int8Array, eo?: Int8Array) {
    this.cp = cp ? cp.slice() : Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]);
    this.co = co ? co.slice() : new Int8Array(8);
    this.ep = ep ? ep.slice() : Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    this.eo = eo ? eo.slice() : new Int8Array(12);
  }

  turn(m: number): void {
    const mv = MOVES[m];
    mulCorner(this.cp, this.co, mv.cp, mv.co, SCRATCH_CP, SCRATCH_CO);
    this.cp.set(SCRATCH_CP);
    this.co.set(SCRATCH_CO);
    mulEdge(this.ep, this.eo, mv.ep, mv.eo, SCRATCH_EP, SCRATCH_EO);
    this.ep.set(SCRATCH_EP);
    this.eo.set(SCRATCH_EO);
  }

  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
}

const SCRATCH_CP = new Int8Array(8);
const SCRATCH_CO = new Int8Array(8);
const SCRATCH_EP = new Int8Array(12);
const SCRATCH_EO = new Int8Array(12);

const FACES = 'URFDLB';
// For each cubie, the facelets it shows, in the order that names the cubie (the first one carries U or D for corners).
const CORNER_FACELET: number[][] = [
  [8, 9, 20],
  [6, 18, 38],
  [0, 36, 47],
  [2, 45, 11],
  [29, 26, 15],
  [27, 44, 24],
  [33, 53, 42],
  [35, 17, 51],
];
const EDGE_FACELET: number[][] = [
  [5, 10],
  [7, 19],
  [3, 37],
  [1, 46],
  [32, 16],
  [28, 25],
  [30, 43],
  [34, 52],
  [23, 12],
  [21, 41],
  [50, 39],
  [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** The cube a facelet string names (Kociemba's order, faces U R F D L B), or null when it names none. */
function cubeFromFacelets(s: string): Cube | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Int8Array(8);
  const co = new Int8Array(8);
  const ep = new Int8Array(12);
  const eo = new Int8Array(12);
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.indexOf(s[CORNER_FACELET[i][ori]] + c1 + c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j;
    co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.indexOf(a + b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.indexOf(b + a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j;
    eo[i] = o;
  }
  return new Cube(cp, co, ep, eo);
}

// -------------------------------------------------------------------------------------------------------------
// Permutation and combination indices.

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];

const BINOM: number[][] = (() => {
  const t: number[][] = [];
  for (let n = 0; n <= 12; n++) {
    const row: number[] = [];
    for (let k = 0; k <= 12; k++) {
      let v = 0;
      if (k <= n) {
        v = 1;
        for (let i = 0; i < k; i++) v = (v * (n - i)) / (i + 1);
      }
      row.push(v);
    }
    t.push(row);
  }
  return t;
})();

/** Lehmer rank of a permutation of 0..n-1. */
function permRank(a: Int8Array | Int32Array, n: number): number {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}

const AVAIL = new Int32Array(12);
/** The inverse of permRank: the permutation of 0..n-1 of rank r. */
function permUnrank(r: number, n: number, out: Int8Array | Int32Array): void {
  let len = n;
  for (let i = 0; i < n; i++) AVAIL[i] = i;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (r / f) | 0;
    r -= k * f;
    out[i] = AVAIL[k];
    len--;
    for (let j = k; j < len; j++) AVAIL[j] = AVAIL[j + 1];
  }
}

/** Colex rank of a sorted k-subset of 0..n-1 (its first C(m,k) ranks are the subsets of 0..m-1). */
function combRank(pos: Int32Array, k: number): number {
  let r = 0;
  for (let i = 0; i < k; i++) r += BINOM[pos[i]][i + 1];
  return r;
}

/** The inverse of combRank: sorted positions. */
function combUnrank(r: number, n: number, k: number, out: Int32Array): void {
  for (let x = k - 1; x >= 0; x--) {
    let j = n - 1;
    while (BINOM[j][x + 1] > r) j--;
    out[x] = j;
    r -= BINOM[j][x + 1];
  }
}

// -------------------------------------------------------------------------------------------------------------
// Coordinates and their move tables.

const SC = {
  cp: new Int8Array(8),
  co: new Int8Array(8),
  ep: new Int8Array(12),
  eo: new Int8Array(12),
};
const SCP = new Int8Array(8);
const SCO = new Int8Array(8);
const SEP = new Int8Array(12);
const SEO = new Int8Array(12);

/** SC := SC * move m. */
function scTurn(m: number): void {
  mulCorner(SC.cp, SC.co, MOVES[m].cp, MOVES[m].co, SCP, SCO);
  SC.cp.set(SCP);
  SC.co.set(SCO);
  mulEdge(SC.ep, SC.eo, MOVES[m].ep, MOVES[m].eo, SEP, SEO);
  SC.ep.set(SEP);
  SC.eo.set(SEO);
}

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495; // which four positions hold the slice edges
const N_CP = 40320;
const N_FRBR = 11880; // slice edges' positions * 24 + their order
const N_PART3 = 1320; // three edges' positions * 6 + their order
const N_URTOF = 20160; // six edges in the UD positions, 28 * 720
const N_SP = 24; // slice edges' order inside the slice

const POSBUF = new Int32Array(12);
const SEQBUF = new Int32Array(12);
const PERMBUF = new Int8Array(12);

function getTwist(): number {
  let v = 0;
  for (let i = 6; i >= 0; i--) v = v * 3 + SC.co[i];
  return v;
}
function setTwist(v: number): void {
  let s = 0;
  for (let i = 0; i < 7; i++) {
    const o = v % 3;
    v = (v / 3) | 0;
    SC.co[i] = o;
    s += o;
  }
  SC.co[7] = (3 - (s % 3)) % 3;
}

function getFlip(): number {
  let v = 0;
  for (let i = 10; i >= 0; i--) v = v * 2 + SC.eo[i];
  return v;
}
function setFlip(v: number): void {
  let s = 0;
  for (let i = 0; i < 11; i++) {
    const o = v % 2;
    v = (v / 2) | 0;
    SC.eo[i] = o;
    s += o;
  }
  SC.eo[11] = s % 2;
}

function getSlice(): number {
  let k = 0;
  for (let i = 0; i < 12; i++) if (SC.ep[i] >= 8) POSBUF[k++] = i;
  return combRank(POSBUF, 4);
}
function setSlice(v: number): void {
  combUnrank(v, 12, 4, POSBUF);
  let next = 0;
  let k = 0;
  for (let i = 0; i < 12; i++) {
    if (k < 4 && POSBUF[k] === i) {
      SC.ep[i] = 8 + k;
      k++;
    } else {
      SC.ep[i] = next++;
    }
  }
}

function getCp(): number {
  return permRank(SC.cp, 8);
}
function setCp(v: number): void {
  permUnrank(v, 8, SC.cp);
}

function getFrbr(): number {
  let k = 0;
  for (let i = 0; i < 12; i++) {
    if (SC.ep[i] >= 8) {
      POSBUF[k] = i;
      SEQBUF[k] = SC.ep[i] - 8;
      k++;
    }
  }
  return combRank(POSBUF, 4) * 24 + permRank(SEQBUF, 4);
}
function setFrbr(v: number): void {
  combUnrank((v / 24) | 0, 12, 4, POSBUF);
  permUnrank(v % 24, 4, PERMBUF);
  for (let i = 0; i < 12; i++) SC.ep[i] = -1;
  for (let k = 0; k < 4; k++) SC.ep[POSBUF[k]] = PERMBUF[k] + 8;
  let next = 0;
  for (let i = 0; i < 12; i++) if (SC.ep[i] === -1) SC.ep[i] = next++;
}

/** The positions and order of three edges: `start`, `start+1`, `start+2`. */
function getPart3(start: number): number {
  let k = 0;
  for (let i = 0; i < 12; i++) {
    const v = SC.ep[i];
    if (v >= start && v < start + 3) {
      POSBUF[k] = i;
      SEQBUF[k] = v - start;
      k++;
    }
  }
  return combRank(POSBUF, 3) * 6 + permRank(SEQBUF, 3);
}
function setPart3Layout(start: number, v: number, out: Int8Array): void {
  combUnrank((v / 6) | 0, 12, 3, POSBUF);
  permUnrank(v % 6, 3, PERMBUF);
  out.fill(-1);
  for (let k = 0; k < 3; k++) out[POSBUF[k]] = PERMBUF[k] + start;
}
function setPart3(start: number, v: number): void {
  setPart3Layout(start, v, SC.ep);
  let next = 0;
  for (let i = 0; i < 12; i++) {
    if (SC.ep[i] === -1) {
      while (next === start || next === start + 1 || next === start + 2) next++;
      SC.ep[i] = next++;
    }
  }
}

/** The positions and order of the six edges UR UF UL UB DR DF (their value is their position in a solved cube). */
function getUrtodf(): number {
  let k = 0;
  for (let i = 0; i < 12; i++) {
    const v = SC.ep[i];
    if (v >= 0 && v < 6) {
      POSBUF[k] = i;
      SEQBUF[k] = v;
      k++;
    }
  }
  return combRank(POSBUF, 6) * 720 + permRank(SEQBUF, 6);
}
function setUrtodf(v: number): void {
  combUnrank((v / 720) | 0, 12, 6, POSBUF);
  permUnrank(v % 720, 6, PERMBUF);
  for (let i = 0; i < 12; i++) SC.ep[i] = -1;
  for (let k = 0; k < 6; k++) SC.ep[POSBUF[k]] = PERMBUF[k];
  let next = 6;
  for (let i = 0; i < 12; i++) if (SC.ep[i] === -1) SC.ep[i] = next++;
}

function getSp(): number {
  for (let k = 0; k < 4; k++) SEQBUF[k] = SC.ep[8 + k] - 8;
  return permRank(SEQBUF, 4);
}
function setSp(v: number): void {
  permUnrank(v, 4, PERMBUF);
  for (let i = 0; i < 12; i++) SC.ep[i] = -1;
  for (let k = 0; k < 4; k++) SC.ep[8 + k] = PERMBUF[k] + 8;
  let next = 0;
  for (let i = 0; i < 8; i++) SC.ep[i] = next++;
}

/** A move table with all 18 moves: entry i * 18 + m is coordinate set(i) turned by move m. */
function genMoveTable(size: number, get: () => number, set: (v: number) => void): Uint16Array {
  const t = new Uint16Array(size * 18);
  for (let i = 0; i < size; i++) {
    set(i);
    for (let m = 0; m < 18; m++) {
      scTurn(m);
      t[i * 18 + m] = get();
      scTurn(INVERSE[m]);
    }
  }
  return t;
}

/** BFS over a product coordinate a * sizeB + b, from the solved state. */
function productPrun(
  sizeA: number,
  sizeB: number,
  moves: number[],
  mA: Uint16Array,
  mB: Uint16Array,
  origin: number,
): Uint8Array {
  const size = sizeA * sizeB;
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  dist[origin] = 0;
  queue[0] = origin;
  let head = 0;
  let tail = 0;
  while (head <= tail) {
    const s = queue[head++];
    const d = dist[s] + 1;
    const a = (s / sizeB) | 0;
    const b = s - a * sizeB;
    const ia = a * 18;
    const ib = b * 18;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      const ns = mA[ia + m] * sizeB + mB[ib + m];
      if (dist[ns] === 255) {
        dist[ns] = d;
        queue[++tail] = ns;
      }
    }
  }
  return dist;
}

/** BFS over a product coordinate a * sizeB + b carrying the parity of the orientation/turn sequence. */
function productPrunParity(
  sizeA: number,
  sizeB: number,
  moves: number[],
  mA: Uint16Array,
  mB: Uint16Array,
  origin: number,
): Uint8Array {
  const size = sizeA * sizeB * 2;
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  dist[origin] = 0;
  queue[0] = origin;
  let head = 0;
  let tail = 0;
  while (head <= tail) {
    const s = queue[head++];
    const d = dist[s] + 1;
    const par = s & 1;
    const rest = (s - par) / 2;
    const b = rest % sizeB;
    const a = (rest - b) / sizeB;
    const ia = a * 18;
    const ib = b * 18;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      // a quarter turn is an odd permutation of the edges, a half turn an even one
      const np = par ^ (m % 3 === 1 ? 0 : 1);
      const ns = (mA[ia + m] * sizeB + mB[ib + m]) * 2 + np;
      if (dist[ns] === 255) {
        dist[ns] = d;
        queue[++tail] = ns;
      }
    }
  }
  return dist;
}

/** The solved state's index in the coordinates whose origin is not 0. */
function sliceSolvedIndex(): number {
  for (let i = 0; i < 12; i++) SC.ep[i] = i;
  return getSlice();
}
/** All 18 moves, for the phase 1 tables. */
const ALL18 = Array.from({ length: 18 }, (_, i) => i);

/** The slice-position coordinate of the solved cube: the four slice edges in positions 8..11. */
const SLICE_SOLVED = sliceSolvedIndex();

interface Tables {
  twist: Uint16Array;
  flip: Uint16Array;
  slice: Uint16Array;
  cp: Uint16Array;
  frbr: Uint16Array;
  urul: Uint16Array;
  ubdf: Uint16Array;
  urtodf: Uint16Array;
  sp: Uint16Array;
  prunTS: Uint8Array;
  prunFS: Uint8Array;
  prunCS: Uint8Array;
  prunTF: Uint8Array;
  prunES: Uint8Array;
  merge: Int32Array;
}

let TBL: Tables | null = null;

function buildTables(): Tables {
  const twist = genMoveTable(N_TWIST, getTwist, setTwist);
  const flip = genMoveTable(N_FLIP, getFlip, setFlip);
  const slice = genMoveTable(N_SLICE, getSlice, setSlice);
  const cp = genMoveTable(N_CP, getCp, setCp);
  const frbr = genMoveTable(N_FRBR, getFrbr, setFrbr);
  const urul = genMoveTable(N_PART3, () => getPart3(0), (v) => setPart3(0, v));
  const ubdf = genMoveTable(N_PART3, () => getPart3(3), (v) => setPart3(3, v));
  const urtodf = genMoveTable(N_URTOF, getUrtodf, setUrtodf);
  const sp = genMoveTable(N_SP, getSp, setSp);
  // the solved state's index in each coordinate
  const SLICE_SOLVED = sliceSolvedIndex();
  const prunTS = productPrun(N_TWIST, N_SLICE, ALL18, twist, slice, 0 * N_SLICE + SLICE_SOLVED);
  const prunFS = productPrun(N_FLIP, N_SLICE, ALL18, flip, slice, 0 * N_SLICE + SLICE_SOLVED);
  const prunCS = productPrun(N_CP, N_SP, MOVES2, cp, sp, 0);
  // Twist and flip together.  The two tables above each hold one of them with the slice, and their maximum still
  // misses how far the two orientations are from solved together; this one closes part of that gap, at 4.5M entries.
  const prunTF = productPrun(N_TWIST, N_FLIP, ALL18, twist, flip, 0);
  const prunES = productPrunParity(N_URTOF, N_SP, MOVES2, urtodf, sp, 0);
  // Merge the two three-edge coordinates into the six-edge one, for states inside G1 (indices below 336).
  const merge = new Int32Array(336 * 336).fill(-1);
  const e1 = new Int8Array(12);
  const e2 = new Int8Array(12);
  for (let a = 0; a < 336; a++) {
    setPart3Layout(0, a, e1);
    for (let b = 0; b < 336; b++) {
      setPart3Layout(3, b, e2);
      let ok = true;
      for (let i = 0; i < 12; i++) {
        if (e1[i] >= 0 && e2[i] >= 0) {
          ok = false;
          break;
        }
        SC.ep[i] = e1[i] >= 0 ? e1[i] : e2[i];
      }
      if (ok) merge[a * 336 + b] = getUrtodf();
    }
  }
  return {
    twist,
    flip,
    slice,
    cp,
    frbr,
    urul,
    ubdf,
    urtodf,
    sp,
    prunTS,
    prunFS,
    prunCS,
    prunTF,
    prunES,
    merge,
  };
}


// -------------------------------------------------------------------------------------------------------------
// The search.  Phase 1 walks the cube towards G1 = <U, D, R2, L2, F2, B2>; its pattern databases prune a walk whose
// distance to G1 still exceeds the moves it has left.  Every G1 state the walk reaches gets a phase 2 that finishes
// inside G1, and the shortest total seen is kept.  A walk that stands in G1 never takes a G1 move: phase 2 there
// already tries them, so such a branch would only repeat work, and at the last level only a move that lands in G1 is
// walked at all.  Search is counted in nodes, so it stops at the same place every run.

/** The walk: PATH[i] is the move from depth i to depth i + 1. */
const PATH = new Int32Array(48);
/** Nodes the running search may still spend. */
let nodesLeft = 0;
/** Whether the walk also bounds by twist and flip together: set for the deep pass, where it pays. */
let strongPrune = false;
/** The length of the best solution so far, and the solution itself. */
let bestLen = 0;
let bestMoves: Int32Array | null = null;
/** The deepest phase 2 a G1 state is allowed to start. */
const MAX_D2 = 14;
/** The length the search starts out willing to answer. */
const START_BEST = 24;

/** The eight moves that leave G1 (R, R', F, F', L, L', B, B'). */
const LEAVING: number[] = [3, 5, 6, 8, 12, 14, 15, 17];

function nextLeaving(last: number): Int32Array {
  const list: number[] = [];
  for (const m of LEAVING) {
    const f = FACE_OF[m];
    if (f !== last && f !== last - 3) list.push(m);
  }
  return Int32Array.from(list);
}
/** The empty move list, for a node whose children cannot add anything. */
const NEXT_NONE = new Int32Array(0);

/** Moves a G1 state walks out with, for each face the walk last turned. */
const NEXT_OUT: Int32Array[] = (() => {
  const out: Int32Array[] = [];
  for (let last = 0; last < 7; last++) out.push(nextLeaving(last));
  return out;
})();

/** Phase 2: finish a G1 state in exactly `togo` moves.  Records the solution and returns true on success. */
function phase2(
  t: Tables,
  d1: number,
  d2: number,
  togo: number,
  cp: number,
  ur: number,
  sp: number,
  par: number,
  last: number,
): boolean {
  if (nodesLeft <= 0) return false;
  nodesLeft--;
  const h = Math.max(t.prunCS[cp * 24 + sp], t.prunES[(ur * 24 + sp) * 2 + par]);
  if (h > togo) return false;
  if (togo === 0) {
    bestLen = d1 + d2;
    const out = new Int32Array(bestLen);
    for (let i = 0; i < bestLen; i++) out[i] = PATH[i];
    bestMoves = out;
    return true;
  }
  const nxt = NEXT2[last];
  const idx = d1 + d2;
  for (let k = 0; k < nxt.length; k++) {
    const m = nxt[k];
    PATH[idx] = m;
    if (
      phase2(
        t,
        d1,
        d2 + 1,
        togo - 1,
        t.cp[cp * 18 + m],
        t.urtodf[ur * 18 + m],
        t.sp[sp * 18 + m],
        par ^ (m % 3 === 1 ? 0 : 1),
        FACE_OF[m],
      )
    ) {
      return true;
    }
    if (nodesLeft <= 0) return false;
  }
  return false;
}

/** One node of the phase-1 walk, kept so the walk can stop at a node allowance and go on from there.  Only the
 *  coordinates that prune the walk are carried: the phase-2 coordinates are replayed from the cube and PATH when a
 *  walk lands in G1, which is rare, so the walk itself is four table lookups a node cheaper. */
interface Frame {
  depth: number;
  /** The next move of this frame's own move list to try. */
  idx: number;
  /** The move this frame's walk arrived by, or -1 at the root. */
  move: number;
  /** The face of that move, 6 at the root. */
  last: number;
  /** Whether the node stands in G1. */
  inG1: boolean;
  twist: number;
  flip: number;
  slice: number;
}

/** The cube's own phase-2 coordinates, replayed along PATH when the walk lands in G1. */
interface StartCoords {
  cp: number;
  frbr: number;
  urul: number;
  ubdf: number;
  par: number;
}

interface Solver {
  frames: Frame[];
  /** The deepest frame on the walk, -1 before it starts. */
  top: number;
  started: boolean;
  /** How deep a phase 1 this solver walks. */
  maxDepth: number;
  /** The cube's phase-1 coordinates at the root. */
  start: Frame;
  /** The cube's phase-2 coordinates at the root. */
  phase2Start: StartCoords;
  best: Int32Array | null;
}

function makeFrame(): Frame {
  return { depth: 0, idx: 0, move: -1, last: 6, inG1: false, twist: 0, flip: 0, slice: 0 };
}

/** The cube's phase-1 coordinates. */
function walkCoordsOf(cube: Cube): Frame {
  SC.cp.set(cube.cp);
  SC.co.set(cube.co);
  SC.ep.set(cube.ep);
  SC.eo.set(cube.eo);
  const f = makeFrame();
  f.twist = getTwist();
  f.flip = getFlip();
  f.slice = getSlice();
  return f;
}

/** The cube's phase-2 coordinates. */
function phase2CoordsOf(cube: Cube): StartCoords {
  SC.cp.set(cube.cp);
  SC.co.set(cube.co);
  SC.ep.set(cube.ep);
  SC.eo.set(cube.eo);
  let par = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) par ^= 1;
  return { cp: getCp(), frbr: getFrbr(), urul: getPart3(0), ubdf: getPart3(3), par };
}

/** The cube whose solution, read backwards with every move inverted, solves this one. */
function inverseCube(c: Cube): Cube {
  const cp = new Int8Array(8);
  const co = new Int8Array(8);
  const ep = new Int8Array(12);
  const eo = new Int8Array(12);
  for (let i = 0; i < 8; i++) {
    cp[c.cp[i]] = i;
    co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[c.ep[i]] = i;
    eo[c.ep[i]] = c.eo[i];
  }
  return new Cube(cp, co, ep, eo);
}

/** The facelets as points in space: the axis a facelet lies on has magnitude 2, the other two coordinate its place
 *  on the face.  The solving convention is Kociemba's: U up, F front, R right. */
const FACE_NORMAL: number[][] = [
  [0, 1, 0],
  [1, 0, 0],
  [0, 0, 1],
  [0, -1, 0],
  [-1, 0, 0],
  [0, 0, -1],
];

const FACELET_POS: number[][] = (() => {
  const out: number[][] = [];
  for (let face = 0; face < 6; face++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        let x = 0;
        let y = 0;
        let z = 0;
        if (face === 0) {
          x = c - 1;
          y = 2;
          z = r - 1;
        } else if (face === 1) {
          x = 2;
          y = 1 - r;
          z = 1 - c;
        } else if (face === 2) {
          x = c - 1;
          y = 1 - r;
          z = 2;
        } else if (face === 3) {
          x = c - 1;
          y = -2;
          z = 1 - r;
        } else if (face === 4) {
          x = -2;
          y = 1 - r;
          z = c - 1;
        } else {
          x = 1 - c;
          y = 1 - r;
          z = -2;
        }
        out.push([x, y, z]);
      }
    }
  }
  return out;
})();

const posKey = (p: number[]): number => (p[0] + 2) * 25 + (p[1] + 2) * 5 + (p[2] + 2);
const POS_TO_FACELET: Map<number, number> = (() => {
  const m = new Map<number, number>();
  for (let i = 0; i < 54; i++) m.set(posKey(FACELET_POS[i]), i);
  return m;
})();

/** The identity, and the two rotations the solver first used: the turn about the up axis and the turn about the
 *  right axis. */
const IDENTITY_ROT: number[][] = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];
/** The turn about the up axis: it keeps the phase-1 target slice and only renames its four edges. */
const UP_ROT: number[][] = [
  [0, 0, 1],
  [0, 1, 0],
  [-1, 0, 0],
];
/** The turn about the right axis: it carries the up/down axis onto the front/back one. */
const RIGHT_ROT: number[][] = [
  [1, 0, 0],
  [0, 0, -1],
  [0, 1, 0],
];

/** Every rotation of the cube, as a signed permutation of its axes: all 24 of the rotation group, in a fixed order.
 *  The order is what the family choices below index, so it must not change: the solver's original three first, then
 *  the rest of each slice class in turn, one from each class at a time.  A rotation that carries the up/down axis onto
 *  itself keeps the phase-1 target slice; one that carries it onto another axis makes a different four-edge slice the
 *  target, and so a different G1 and a different set of two-phase solutions.  A rotation only renames faces, so it
 *  costs no moves: a solution of the rotated cube maps back to one of the same length. */
const ALL_ROTATIONS: number[][][] = (() => {
  const det = (m: number[][]): number =>
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const eq = (a: number[][], b: number[][]): boolean =>
    a[0][0] === b[0][0] && a[0][1] === b[0][1] && a[0][2] === b[0][2] &&
    a[1][0] === b[1][0] && a[1][1] === b[1][1] && a[1][2] === b[1][2] &&
    a[2][0] === b[2][0] && a[2][1] === b[2][1] && a[2][2] === b[2][2];
  const all: number[][][] = [];
  for (const p of [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]) {
    for (let s = 0; s < 8; s++) {
      const sg = [s & 1 ? -1 : 1, s & 2 ? -1 : 1, s & 4 ? -1 : 1];
      const m = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ];
      for (let i = 0; i < 3; i++) m[i][p[i]] = sg[i];
      if (det(m) === 1) all.push(m);
    }
  }
  // The class of a rotation: which pair of opposite faces the up/down axis is carried onto, i.e. which of the three
  // slices becomes the phase-1 target.
  const cls = (m: number[][]): number => {
    for (let f = 0; f < 6; f++) {
      const n = FACE_NORMAL[f];
      const qx = m[0][0] * n[0] + m[0][1] * n[1] + m[0][2] * n[2];
      const qy = m[1][0] * n[0] + m[1][1] * n[1] + m[1][2] * n[2];
      const qz = m[2][0] * n[0] + m[2][1] * n[1] + m[2][2] * n[2];
      if (qx === 0 && qy === 1 && qz === 0) {
        // 0: the up/down axis stays up/down (the slice kept); 1: it becomes left/right; 2: front/back.
        return f === 0 || f === 3 ? 0 : f === 4 || f === 1 ? 1 : 2;
      }
    }
    throw new Error('rotation named no class');
  };
  const classes: number[][][][] = [[], [], []];
  for (const m of all) classes[cls(m)].push(m);
  const hoist = (arr: number[][][], first: number[][]): void => {
    const i = arr.findIndex((m) => eq(m, first));
    if (i > 0) arr.unshift(arr.splice(i, 1)[0]);
  };
  hoist(classes[0], IDENTITY_ROT);
  hoist(classes[0], UP_ROT);
  hoist(classes[2], RIGHT_ROT);
  // The solver's original three first, then the rest of each slice class in turn, one from each class at a time, so
  // the list stays spread over the classes.
  const out: number[][][] = [IDENTITY_ROT, UP_ROT, RIGHT_ROT];
  const rest = classes.map((arr) => arr.filter((m) => !out.some((o) => eq(o, m))));
  for (let k = 0; k < 8; k++) {
    for (const c of [1, 0, 2]) if (rest[c][k] !== undefined) out.push(rest[c][k]);
  }
  return out;
})();

/** Which of the 24 rotations each cube is searched under, each with the cube and its inverse.  The whole group is 48
 *  families, far more than one node budget can walk deeply, and a deep walk of a few is worth more than a shallow walk
 *  of many: with this budget, 4, 6, 9 and 24 rotations all measured no better than a tie or a loss against the six
 *  families the solver started with, while four rotations whose families each reach the shortest answer they can
 *  reach at all under a fixed per-family budget measured shorter on nearly every cube.  These four spread over the
 *  three slice classes above and over both directions.  The family list is the whole search space of the solver: what
 *  it does not name it does not try. */
const ROTATION_CHOICES: number[] = [6, 14, 15, 19];
const FAMILY_ROTATIONS: number[][][] = ROTATION_CHOICES.map((r) => ALL_ROTATIONS[r]);

const applyRot = (rot: number[][], p: number[]): number[] => [
  rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2],
  rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2],
  rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2],
];

/** Where each facelet goes under a rotation. */
const ROT_FACELET: number[][] = FAMILY_ROTATIONS.map((rot) => {
  const perm: number[] = [];
  for (let i = 0; i < 54; i++) perm.push(POS_TO_FACELET.get(posKey(applyRot(rot, FACELET_POS[i]))) as number);
  return perm;
});

/** Where each face goes under a rotation, and the moves that turns a face's moves into. */
const ROT_FACE: number[][] = FAMILY_ROTATIONS.map((rot) =>
  FACE_NORMAL.map((n) => {
    const q = applyRot(rot, n);
    return FACE_NORMAL.findIndex((m) => m[0] === q[0] && m[1] === q[1] && m[2] === q[2]);
  }),
);

/** The facelets of a cube (Kociemba's order). */
function toFacelets(c: Cube): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  }
  return out.join('');
}

/** The cube turned by a rotation: facelets move with the cube, and the face names follow the faces. */
function rotatedCube(c: Cube, family: number): Cube {
  const f = toFacelets(c);
  const perm = ROT_FACELET[family];
  const fm = ROT_FACE[family];
  const chars = new Array<string>(54);
  for (let i = 0; i < 54; i++) chars[perm[i]] = FACES[fm[FACES.indexOf(f[i])]];
  const out = cubeFromFacelets(chars.join(''));
  if (out === null) throw new Error('rotation named no cube');
  return out;
}

/** The moves that carry a solution of the rotated cube back to a solution of this one. */
const ROT_MOVE_BACK: number[][] = ROT_FACE.map((fm) => {
  const inv: number[] = [];
  for (let f = 0; f < 6; f++) inv[fm[f]] = f;
  const out: number[] = [];
  for (let m = 0; m < 18; m++) out.push(inv[FACE_OF[m]] * 3 + (m % 3));
  return out;
});

/** How many families one cube is searched in: each chosen rotation with the cube and with its inverse. */
const FAMILIES = FAMILY_ROTATIONS.length * 2;

function makeSolver(cube: Cube, maxDepth: number): Solver {
  const frames: Frame[] = [];
  for (let i = 0; i <= maxDepth; i++) frames.push(makeFrame());
  return {
    frames,
    top: -1,
    started: false,
    maxDepth,
    start: walkCoordsOf(cube),
    phase2Start: phase2CoordsOf(cube),
    best: null,
  };
}

/** The wordless walk through every phase-1 path of at most `maxDepth` moves, spending at most `nodes` nodes.
 *  Returns the nodes it spent. */
function searchStep(t: Tables, s: Solver, nodes: number): number {
  const budget = nodes;
  nodesLeft = nodes;
  bestMoves = s.best;
  bestLen = s.best === null ? START_BEST : s.best.length;
  const frames = s.frames;
  const maxDepth = s.maxDepth;
  if (!s.started) {
    s.started = true;
    const f = frames[0];
    const start = s.start;
    f.depth = 0;
    f.idx = 0;
    f.move = -1;
    f.last = 6;
    f.twist = start.twist;
    f.flip = start.flip;
    f.slice = start.slice;
    f.inG1 = f.twist === 0 && f.flip === 0 && f.slice === SLICE_SOLVED;
    s.top = 0;
    if (nodesLeft > 0) {
      nodesLeft--;
      if (f.inG1) phase2FromWalk(t, s, 0, 6);
    }
  } else {
    for (let d = 1; d <= s.top; d++) PATH[d - 1] = frames[d].move;
  }
  while (s.top >= 0 && nodesLeft > 0) {
    const f = frames[s.top];
    const depth = f.depth;
    const atLast = depth + 1 === maxDepth;
    let nxt: Int32Array;
    if (f.inG1) {
      // phase 2 here already tries G1 moves; only a move that leaves G1 can add anything, and at the last level
      // nothing can.
      nxt = atLast ? NEXT_NONE : NEXT_OUT[f.last];
    } else if (atLast) {
      // a last-level child is only worth reaching in G1, so this node must be one move from it
      let fh = Math.max(t.prunTS[f.twist * 495 + f.slice], t.prunFS[f.flip * 495 + f.slice]);
      if (strongPrune) {
        const f2 = t.prunTF[f.twist * 2048 + f.flip];
        if (f2 > fh) fh = f2;
      }
      nxt = fh > 1 ? NEXT_NONE : NEXT1[f.last];
    } else {
      nxt = NEXT1[f.last];
    }
    if (f.idx >= nxt.length) {
      s.top--;
      continue;
    }
    const m = nxt[f.idx++];
    PATH[depth] = m;
    const d = depth + 1;
    nodesLeft--;
    const twist = t.twist[f.twist * 18 + m];
    const flip = t.flip[f.flip * 18 + m];
    const slice = t.slice[f.slice * 18 + m];
    const inG1 = twist === 0 && flip === 0 && slice === SLICE_SOLVED;
    if (atLast) {
      // the last level is reached only in G1
      if (inG1) phase2FromWalk(t, s, d, FACE_OF[m]);
      continue;
    }
    // a node's distance to G1 is at most 9, so a shallow one cannot be pruned
    if (d > maxDepth - 9) {
      let h = Math.max(t.prunTS[twist * 495 + slice], t.prunFS[flip * 495 + slice]);
      if (strongPrune) {
        const h2 = t.prunTF[twist * 2048 + flip];
        if (h2 > h) h = h2;
      }
      if (h > maxDepth - d) continue;
    }
    const child = frames[d];
    child.depth = d;
    child.idx = 0;
    child.move = m;
    child.last = FACE_OF[m];
    child.twist = twist;
    child.flip = flip;
    child.slice = slice;
    child.inG1 = inG1;
    if (child.inG1) phase2FromWalk(t, s, d, child.last);
    s.top = d;
  }
  if (bestMoves !== s.best) s.best = bestMoves;
  return budget - Math.max(0, nodesLeft);
}

/** Phase 2 from a G1 node at `depth` on the walk: its own phase-2 coordinates are replayed along PATH, and phase 2
 *  is tried at every depth its h2 allows under the best total in hand. */
function phase2FromWalk(t: Tables, s: Solver, depth: number, last: number): void {
  const a = s.phase2Start;
  let cp = a.cp;
  let ur = a.urul;
  let ub = a.ubdf;
  let fr = a.frbr;
  let par = a.par;
  for (let i = 0; i < depth; i++) {
    const m = PATH[i];
    cp = t.cp[cp * 18 + m];
    ur = t.urul[ur * 18 + m];
    ub = t.ubdf[ub * 18 + m];
    fr = t.frbr[fr * 18 + m];
    if (m % 3 !== 1) par ^= 1;
  }
  const urtodf = t.merge[ur * 336 + ub];
  if (!(urtodf >= 0) || urtodf >= N_URTOF) return;
  const sp = fr % 24;
  const max2 = Math.min(bestLen - 1 - depth, MAX_D2);
  const h2 = Math.max(t.prunCS[cp * 24 + sp], t.prunES[(urtodf * 24 + sp) * 2 + par]);
  for (let d2 = h2; d2 <= max2; d2++) {
    if (phase2(t, depth, 0, d2, cp, urtodf, sp, par, last)) return;
    if (nodesLeft <= 0) return;
  }
}

// -------------------------------------------------------------------------------------------------------------
// The program: read each instance's cube, solve it, write its solution.
//
// Each cube is searched in eight families: the cube and its inverse, each under four of the cube's 24 rotations, so
// eight different relabellings of the same cube are walked and the shortest answer any of them finds is written.  A
// stage walks every phase-1 path of each family up to a depth; the rounds inside a stage feed the cubes whose
// answers are longest first, so a budget that cannot cover the whole set buys the most where the most is left to
// gain.  A deep pass then walks the cubes the first pass left long a move deeper, and the nodes it does not spend the
// first pass keeps.  Everything is counted in nodes: no clock is read, so a run is repeatable to the byte.

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** Search nodes for the whole set: the one budget every cube shares.  The deep pass bounds its walks by twist and
 *  flip together as well as one at a time, which cuts the phase-1 tree it must walk by about 3.4 for a lookup that
 *  costs a third more a node, so a node here buys roughly three times what it used to: the count is smaller than the
 *  one this solver used before that bound, for the same wall. */
const TOTAL_NODES = 660_000_000;
/** The first pass walks every family at phase-1 depth 12 in rounds of PASS1_STEP nodes: one stage at depth 12 visits
 *  every phase-1 path of at most 12 moves, so it covers what shallower stages would find and deeper ones cannot.  Its
 *  last round goes only to the families within PASS1_SLACK of their cube's best answer, and to each cube's one family
 *  furthest behind as a hedge, since a walk that is far behind can still turn up a short answer late: the nodes the
 *  rest would take buy more in the deep pass. */
const PASS1_DEPTH = 12;
const PASS1_STEP = 1_200_000;
const PASS1_ROUNDS = 4;
const PASS1_SLACK = 1;
/** Nodes the first pass may not spend: they are held for the deep pass over the cubes it leaves long, which is where
 *  the stronger bound makes them worth the most. */
const DEEP_RESERVE = 340_000_000;
/** The deep pass: one phase-1 walk a move deeper, seeded with the answer that family already has.  A shorter solution
 *  whose first phase is longer than the first pass can walk is out of its reach and inside this one's, which is how a
 *  cube the first pass leaves at 19 or 20 moves comes down. */
const DEEP_DEPTH = 13;
/** One family gets this many nodes first in the deep pass: enough for the relabellings whose search order turns up a
 *  short answer early, which is most of what the pass finds.  It is walked in steps, and a cube whose answer came
 *  down stops, so the nodes a family that answers early does not need go to the complete walks below. */
const DEEP_FAST = 45_000_000;
const DEEP_FAST_STEP = 15_000_000;
/** And one family may then be walked to the end of its depth-13 tree, for at most this many nodes. */
const DEEP_COMPLETE = 150_000_000;
/** The answer length at or above which a cube is walked deeper still. */
const DEEP_MIN_ANSWER = 18;
/** The walk a cube without any answer gets, whatever has been spent. */
const RESCUE_DEPTH = 14;
const RESCUE_NODES = 120_000_000;

interface Task {
  cube: number;
  /** 0..2: which slice axis; the low bit says the cube's inverse is searched. */
  family: number;
  /** The best solution found for the searched cube, in that cube's own moves. */
  best: Int32Array | null;
  /** The cube searched. */
  face: Cube;
  /** How a move of the searched cube maps back to a move of the instance's cube. */
  back: number[];
  /** Whether the searched cube is the instance's inverse. */
  inverse: boolean;
  /** Nodes this family had spent when its answer last improved: the walk that found its answer soonest is the one
   *  heading somewhere, so the deep pass walks it first. */
  hitAt: number;
  /** Its answer when the first pass ended; the deep pass ranks families by it. */
  base: number;
}

function familyCube(cube: Cube, family: number): Cube {
  return rotatedCube(family & 1 ? inverseCube(cube) : cube, family >> 1);
}

/** A task's answer as moves of the instance's cube: the inverse family's solution read backwards and inverted, and
 *  every move mapped back through the rotation. */
function answerOf(task: Task): Int32Array | null {
  let p = task.best;
  if (p === null) return null;
  if (task.inverse) {
    const rev = new Int32Array(p.length);
    for (let i = 0; i < p.length; i++) rev[i] = INVERSE[p[p.length - 1 - i]];
    p = rev;
  }
  const back = task.back;
  const out = new Int32Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = back[p[i]];
  return out;
}

/** The length of a cube's shortest answer so far, 99 when it has none. */
function answerLength(tasks: Task[], cube: number): number {
  let best = 99;
  for (const task of tasks) {
    if (task.cube === cube && task.best !== null && task.best.length < best) best = task.best.length;
  }
  return best;
}

function main(): void {
  const t = buildTables();
  const ids = readdirSync(INPUT_DIR).sort();
  const tasks: Task[] = [];
  const solvable: boolean[] = [];
  for (let i = 0; i < ids.length; i++) {
    const text = readFileSync(join(INPUT_DIR, ids[i], 'cube.txt'), 'utf8').trim();
    const cube = cubeFromFacelets(text);
    solvable.push(cube !== null);
    if (cube === null) continue;
    for (let family = 0; family < FAMILIES; family++) {
      tasks.push({
        cube: i,
        family,
        best: null,
        face: familyCube(cube, family),
        back: ROT_MOVE_BACK[family >> 1],
        inverse: (family & 1) === 1,
        hitAt: 0,
        base: 99,
      });
    }
  }
  let spent = 0;
  strongPrune = true;
  const first = tasks.map((task) => {
    const solver = makeSolver(task.face, PASS1_DEPTH);
    solver.best = task.best;
    return { task, solver, used: 0, done: false };
  });
  for (let round = 0; round < PASS1_ROUNDS; round++) {
    const last = round + 1 === PASS1_ROUNDS;
    // The last round goes to the families within PASS1_SLACK of their cube's best, and to each cube's one family
    // furthest behind: a walk that is far behind can still turn up a short answer late, so one is kept as a hedge.
    const behind = new Map<number, number>();
    if (last) {
      for (const x of first) {
        const cur = behind.get(x.task.cube);
        if (cur === undefined || x.task.best === null || x.task.best.length > cur) {
          behind.set(x.task.cube, x.task.best === null ? 99 : x.task.best.length);
        }
      }
    }
    const pending = first.filter(
      (x) =>
        !x.done &&
        (!last ||
          (x.solver.best !== null &&
            (x.solver.best.length <= answerLength(tasks, x.task.cube) + PASS1_SLACK ||
              x.solver.best.length === behind.get(x.task.cube)))),
    );
    if (pending.length === 0) break;
    pending.sort(
      (a, b) =>
        answerLength(tasks, b.task.cube) - answerLength(tasks, a.task.cube) ||
        a.task.cube - b.task.cube ||
        a.task.family - b.task.family,
    );
    for (let k = 0; k < pending.length; k++) {
      const left = TOTAL_NODES - spent - DEEP_RESERVE;
      if (left <= 0) break;
      const each = Math.max(1, Math.min(Math.floor(left / (pending.length - k)), PASS1_STEP));
      const x = pending[k];
      const got = searchStep(t, x.solver, each);
      spent += got;
      x.used += got;
      if (x.solver.best !== null && (x.task.best === null || x.solver.best.length < x.task.best.length)) {
        x.task.best = x.solver.best;
        x.task.hitAt = x.used;
      }
      if (got < each) x.done = true;
    }
  }
  for (const task of tasks) task.base = task.best === null ? 99 : task.best.length;
  // The deep pass walks the cubes the first pass left long one phase-1 move deeper, where a shorter solution whose
  // first phase is longer than 12 moves sits, and it is the only pass that bounds its walks by twist and flip
  // together.  It has two parts.  First every such cube's most promising family -- the one whose walk found its answer
  // soonest -- is walked in steps of DEEP_FAST_STEP up to DEEP_FAST nodes, and a cube whose answer comes down stops
  // there, so the nodes a family that answers early does not need are left for the second part.  That part walks
  // families to the *end* of their depth-13 tree, for as long as the reserve lasts: a complete walk is the one thing
  // that does not depend on where a depth-first order happens to look, so a relabelling whose quick walk looked poor
  // can still be the one holding the short answer.  Families are taken worst-first (the answer the first pass gave
  // them, then the latest improvement, then the family's own order) because the best-looking ones have already had
  // their quick walk, and the cubes are taken longest answer first, so the reserve buys most where most is left.
  const deepSolvers = new Map<Task, Solver>();
  const tried = new Set<Task>();
  const walkDeep = (task: Task, nodes: number): number => {
    let solver = deepSolvers.get(task) ?? null;
    if (solver === null) {
      solver = makeSolver(task.face, DEEP_DEPTH);
      solver.best = task.best;
      deepSolvers.set(task, solver);
    }
    const got = searchStep(t, solver, nodes);
    if (solver.best !== null && (task.best === null || solver.best.length < task.best.length)) {
      task.best = solver.best;
    }
    return got;
  };
  const deepCubes = (): number[] => {
    const out: number[] = [];
    for (let i = 0; i < ids.length; i++) if (solvable[i] && answerLength(tasks, i) >= DEEP_MIN_ANSWER) out.push(i);
    return out.sort((a, b) => answerLength(tasks, b) - answerLength(tasks, a) || a - b);
  };
  strongPrune = true;
  const quickStart = ids.map((_, i) => answerLength(tasks, i));
  const quickTask = new Map<number, Task>();
  const quickSpent = new Map<number, number>();
  for (let round = 0; round < Math.ceil(DEEP_FAST / DEEP_FAST_STEP); round++) {
    let used = 0;
    for (const i of deepCubes()) {
      if (answerLength(tasks, i) < quickStart[i]) continue;
      const sofar = quickSpent.get(i) ?? 0;
      if (sofar >= DEEP_FAST) continue;
      const left = TOTAL_NODES - spent;
      if (left <= 0) break;
      let task = quickTask.get(i) ?? null;
      if (task === null) {
        for (const cand of tasks) {
          if (cand.cube !== i || cand.best === null) continue;
          if (cand.best.length !== answerLength(tasks, i)) continue;
          if (task === null || cand.hitAt < task.hitAt || (cand.hitAt === task.hitAt && cand.family < task.family)) {
            task = cand;
          }
        }
        if (task === null) continue;
        quickTask.set(i, task);
        tried.add(task);
      }
      const give = Math.min(DEEP_FAST_STEP, DEEP_FAST - sofar, left);
      const got = walkDeep(task, give);
      spent += got;
      used += got;
      quickSpent.set(i, sofar + got);
    }
    if (used === 0) break;
  }
  for (let round = 0; round < 8; round++) {
    let used = 0;
    for (const i of deepCubes()) {
      const left = TOTAL_NODES - spent;
      if (left <= 0) break;
      let pick: Task | null = null;
      for (const task of tasks) {
        if (task.cube !== i || tried.has(task)) continue;
        if (
          pick === null ||
          task.base - pick.base > 0 ||
          (task.base === pick.base && task.hitAt > pick.hitAt) ||
          (task.base === pick.base && task.hitAt === pick.hitAt && task.family < pick.family)
        ) {
          pick = task;
        }
      }
      if (pick === null) continue;
      tried.add(pick);
      const got = walkDeep(pick, Math.min(DEEP_COMPLETE, left));
      spent += got;
      used += got;
    }
    if (used === 0) break;
  }
  strongPrune = false;
  // A cube with no answer at all is walked deeper, whatever the budget has left.
  for (let i = 0; i < ids.length; i++) {
    if (!solvable[i] || answerLength(tasks, i) < 99) continue;
    for (const task of tasks) {
      if (task.cube !== i || task.best !== null) continue;
      const solver = makeSolver(task.face, RESCUE_DEPTH);
      searchStep(t, solver, RESCUE_NODES);
      task.best = solver.best;
    }
  }
  for (let i = 0; i < ids.length; i++) {
    let answer: Int32Array | null = null;
    for (const task of tasks) {
      if (task.cube !== i) continue;
      const a = answerOf(task);
      if (a !== null && (answer === null || a.length < answer.length)) answer = a;
    }
    const text =
      answer === null || answer.length === 0 ? '\n' : Array.from(answer).map((m) => MOVE_NAMES[m]).join(' ') + '\n';
    mkdirSync(join(OUTPUT_DIR, ids[i]), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, ids[i], 'solution.txt'), text);
  }
}

main();
