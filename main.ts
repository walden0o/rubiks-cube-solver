// A Rubik's Cube solver: Kociemba's two-phase algorithm, with every lookup table generated at startup.
//
// A cube is held in cubie form (corner permutation/orientation, edge permutation/orientation).  Phase 1 walks it into
// the subgroup G1 = <U, D, R2, L2, F2, B2> (corner and edge orientation solved, the four slice edges in the slice),
// guided by two pattern databases over (twist, slice positions) and (flip, slice positions).  From every G1 state the
// search reaches, phase 2 finishes inside G1, guided by two more pattern databases over (corner permutation, slice
// permutation) and (six UD edges, slice permutation, orientation parity).  Total length is the target: targets are
// tried in decreasing order, each with a fixed allowance of search nodes, and the shortest solution any target search
// finds is answered.
//
// Everything is deterministic: the search counts nodes, never the clock, and each cube's node allowance is fixed, so
// two runs on one set of cubes write identical files.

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
function part3SolvedIndex(start: number): number {
  for (let i = 0; i < 12; i++) SC.ep[i] = i;
  return getPart3(start);
}

/** All 18 moves, for the phase 1 tables. */
const ALL18 = Array.from({ length: 18 }, (_, i) => i);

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
  const PART3_SOLVED = part3SolvedIndex(3);
  const prunTS = productPrun(N_TWIST, N_SLICE, ALL18, twist, slice, 0 * N_SLICE + SLICE_SOLVED);
  const prunFS = productPrun(N_FLIP, N_SLICE, ALL18, flip, slice, 0 * N_SLICE + SLICE_SOLVED);
  const prunCS = productPrun(N_CP, N_SP, MOVES2, cp, sp, 0);
  const prunES = productPrunParity(N_URTOF, N_SP, MOVES2, urtodf, sp, 0);
  void PART3_SOLVED;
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
    prunES,
    merge,
  };
}


// -------------------------------------------------------------------------------------------------------------
// The search.  Phase 1 walks the cube towards G1 = <U, D, R2, L2, F2, B2>; its pattern databases prune a walk whose
// distance to G1 still exceeds the moves it has left.  Every G1 state the walk reaches gets a phase 2 that finishes
// inside G1, and the shortest total seen is kept.  A walk that stands in G1 never takes a G1 move: phase 2 there
// already tries them, so such a branch would only repeat work.
//
// A cube is searched in two families: itself, and its inverse.  A solution of the inverse, read backwards with each
// move inverted, solves the cube, and the two families' two-phase solutions are different sets; the shorter of the
// two is answered.  Search is counted in nodes, so it stops at the same place every run.

/** The walk: PATH[i] is the move from depth i to depth i + 1. */
const PATH = new Int32Array(48);
/** Nodes the running search may still spend. */
let nodesLeft = 0;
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

/** One node of the phase-1 walk, kept so the walk can stop at a node allowance and go on from there. */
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
  start: Frame;
  best: Int32Array | null;
}

function makeFrame(): Frame {
  return {
    depth: 0,
    idx: 0,
    move: -1,
    last: 6,
    inG1: false,
    twist: 0,
    flip: 0,
    slice: 0,
    cp: 0,
    frbr: 0,
    urul: 0,
    ubdf: 0,
    par: 0,
  };
}

/** The cube's coordinates, and its inverse's, for the two search families. */
function coordsOf(cube: Cube): Frame {
  SC.cp.set(cube.cp);
  SC.co.set(cube.co);
  SC.ep.set(cube.ep);
  SC.eo.set(cube.eo);
  let par = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) par ^= 1;
  const f = makeFrame();
  f.twist = getTwist();
  f.flip = getFlip();
  f.slice = getSlice();
  f.cp = getCp();
  f.frbr = getFrbr();
  f.urul = getPart3(0);
  f.ubdf = getPart3(3);
  f.par = par;
  return f;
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

function makeSolver(cube: Cube, maxDepth: number): Solver {
  const frames: Frame[] = [];
  for (let i = 0; i <= maxDepth; i++) frames.push(makeFrame());
  return {
    frames,
    top: -1,
    started: false,
    maxDepth,
    start: coordsOf(cube),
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
  const start = s.start;
  if (!s.started) {
    s.started = true;
    const f = frames[0];
    f.depth = 0;
    f.idx = 0;
    f.move = -1;
    f.last = 6;
    f.twist = start.twist;
    f.flip = start.flip;
    f.slice = start.slice;
    f.cp = start.cp;
    f.frbr = start.frbr;
    f.urul = start.urul;
    f.ubdf = start.ubdf;
    f.par = start.par;
    f.inG1 =
      t.prunTS[f.twist * 495 + f.slice] === 0 && t.prunFS[f.flip * 495 + f.slice] === 0;
    s.top = 0;
    if (nodesLeft > 0) {
      nodesLeft--;
      attemptPhase2(t, f);
    }
  } else {
    for (let d = 1; d <= s.top; d++) PATH[d - 1] = frames[d].move;
  }
  while (s.top >= 0 && nodesLeft > 0) {
    const f = frames[s.top];
    const nxt = f.inG1 ? NEXT_OUT[f.last] : NEXT1[f.last];
    if (f.idx >= nxt.length) {
      s.top--;
      continue;
    }
    const m = nxt[f.idx++];
    PATH[f.depth] = m;
    const d = f.depth + 1;
    nodesLeft--;
    const twist = t.twist[f.twist * 18 + m];
    const flip = t.flip[f.flip * 18 + m];
    const slice = t.slice[f.slice * 18 + m];
    const h = Math.max(t.prunTS[twist * 495 + slice], t.prunFS[flip * 495 + slice]);
    if (h > maxDepth - d) continue;
    const child = frames[d];
    child.depth = d;
    child.idx = 0;
    child.move = m;
    child.last = FACE_OF[m];
    child.twist = twist;
    child.flip = flip;
    child.slice = slice;
    child.cp = t.cp[f.cp * 18 + m];
    child.frbr = t.frbr[f.frbr * 18 + m];
    child.urul = t.urul[f.urul * 18 + m];
    child.ubdf = t.ubdf[f.ubdf * 18 + m];
    child.par = f.par ^ (m % 3 === 1 ? 0 : 1);
    child.inG1 = h === 0;
    if (child.inG1) attemptPhase2(t, child);
    if (d < maxDepth) s.top = d;
  }
  if (bestMoves !== s.best) s.best = bestMoves;
  return budget - Math.max(0, nodesLeft);
}

/** Phase 2 from a G1 node of the walk, at every depth its h2 allows under the best total in hand. */
function attemptPhase2(t: Tables, f: Frame): void {
  if (!f.inG1) return;
  const depth = f.depth;
  const ur = t.merge[f.urul * 336 + f.ubdf];
  if (!(ur >= 0) || ur >= N_URTOF) return;
  const sp = f.frbr % 24;
  const max2 = Math.min(bestLen - 1 - depth, MAX_D2);
  const h2 = Math.max(t.prunCS[f.cp * 24 + sp], t.prunES[(ur * 24 + sp) * 2 + f.par]);
  for (let d2 = h2; d2 <= max2; d2++) {
    if (phase2(t, depth, 0, d2, f.cp, ur, sp, f.par, f.last)) return;
    if (nodesLeft <= 0) return;
  }
}

// -------------------------------------------------------------------------------------------------------------
// The program: read each instance's cube, solve it, write its solution.
//
// A cube gets a node allowance; a stage walks every phase-1 path up to a depth, and later stages walk deeper.  The
// rounds inside a stage feed the cubes whose answers are longest first, so a budget that cannot cover the whole set
// buys the most it can where the most is left to gain.  Everything is counted in nodes: no clock is read, so a run
// is repeatable to the byte.

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** Search nodes for the whole set: the one budget every cube shares. */
const TOTAL_NODES = 320_000_000;
/** A stage's phase-1 depth, and the most nodes one round of it gives one family. */
const STAGES: [number, number][] = [
  [10, 1_500_000],
  [12, 8_000_000],
  [13, 12_000_000],
];
/** The walk a cube without any answer gets, whatever has been spent. */
const RESCUE_DEPTH = 14;
const RESCUE_NODES = 120_000_000;

interface Task {
  cube: number;
  /** 0 for the cube, 1 for its inverse. */
  family: number;
  /** The best solution found for the cube or its inverse, in that cube's own moves. */
  best: Int32Array | null;
  face: Cube;
}

/** A task's answer as moves of the instance's cube: the inverse family's solution, read backwards and inverted. */
function answerOf(task: Task): Int32Array | null {
  const p = task.best;
  if (p === null) return null;
  if (task.family === 0) return p;
  const out = new Int32Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = INVERSE[p[p.length - 1 - i]];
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
    tasks.push({ cube: i, family: 0, best: null, face: cube });
    tasks.push({ cube: i, family: 1, best: null, face: inverseCube(cube) });
  }
  let spent = 0;
  for (const [depth, per] of STAGES) {
    if (spent >= TOTAL_NODES) break;
    const stage = tasks.map((task) => {
      const solver = makeSolver(task.face, depth);
      solver.best = task.best;
      return { task, solver, done: false };
    });
    let left = TOTAL_NODES - spent;
    while (left > 0) {
      const pending = stage.filter((x) => !x.done);
      if (pending.length === 0) break;
      pending.sort(
        (a, b) =>
          answerLength(tasks, b.task.cube) - answerLength(tasks, a.task.cube) ||
          a.task.cube - b.task.cube ||
          a.task.family - b.task.family,
      );
      const each = Math.max(1, Math.min(Math.floor(left / pending.length), per));
      let used = 0;
      for (const x of pending) {
        if (each > left - used) break;
        const got = searchStep(t, x.solver, each);
        used += got;
        if (got < each) x.done = true;
      }
      if (used === 0) break;
      spent += used;
      left -= used;
    }
    for (const x of stage) {
      if (x.solver.best !== null && (x.task.best === null || x.solver.best.length < x.task.best.length)) {
        x.task.best = x.solver.best;
      }
    }
  }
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
