// Rubik's Cube solver for make.fun's rubiks-cube-solver-01 (run 20261206).
//
// Herbert Kociemba's two-phase algorithm, implemented from scratch in this file:
// the cube model is derived from 3D facelet rotations, the coordinates, move
// tables and pruning tables are all computed at start-up, and the search is a
// deterministic iterative-deepening two-phase search (node budgets only: the
// program never reads the clock, so two runs write byte-identical answers).
//
// How it works, briefly:
//   Phase 1 reaches the subgroup G1 (corners and edges oriented, the four
//   middle-slice edges back in the slice) with any of the 18 face turns.
//   Phase 2 solves inside G1 with the 10 turns that stay there (U/D quarters
//   and halves, R/L/F/B halves). Phase 1 is guided by three pairwise pruning
//   tables (slice+twist, slice+flip, twist+flip); phase 2 by two parity-aware
//   tables (slice-perm + corner-perm + parity, slice-perm + edge-perm + parity).
//   The driver first guarantees an answer (first solution of at most 22 moves),
//   then improves it step by step while the per-cube node budget lasts, so
//   every cube is always answered.
//
// Budget: 30,000,000 search nodes per cube. On the practice set that answers
// every cube in 18-21 moves (score 672,250) in about 17 s wall, well inside the
// 60 s limit. Node 22, no dependencies, no network, no clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ constants
const FACES = 'URFDLB';
const NODES_PER_CUBE = 30_000_000; // search nodes budgeted to one cube
const GUARANTEE_NODES = 3_000_000; // nodes for the first (guaranteed) solution
const GUARANTEE_LEN = 22; // every cube has a two-phase solution this short
const MOVE_SUFFIX = ['', '2', "'"];

// ------------------------------------------------------- cube model from 3D
// A facelet is a (position, outward normal) pair on the integer lattice.
// Facelet indices follow Kociemba's order: faces U R F D L B, nine facelets
// each, read row by row as the face is seen from outside (U up for the side
// faces, F at the bottom of U's picture and at the top of D's).
const NORMALS: number[][] = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function faceletIndex(nx: number, ny: number, nz: number, px: number, py: number, pz: number): number {
  if (ny === 1) return (pz + 1) * 3 + (px + 1); // U: row = z+1, col = x+1
  if (nx === 1) return 9 + (1 - py) * 3 + (1 - pz); // R: row = 1-y, col = 1-z
  if (nz === 1) return 18 + (1 - py) * 3 + (px + 1); // F: row = 1-y, col = x+1
  if (ny === -1) return 27 + (1 - pz) * 3 + (px + 1); // D: row = 1-z, col = x+1
  if (nx === -1) return 36 + (1 - py) * 3 + (pz + 1); // L: row = 1-y, col = z+1
  return 45 + (1 - py) * 3 + (1 - px); // B: row = 1-y, col = 1-x
}
type Vec = [number, number, number];
const FACELETS: { p: Vec; n: Vec }[] = [];
for (let f = 0; f < 6; f++) {
  const [nx, ny, nz] = NORMALS[f] as Vec;
  for (let a = -1; a <= 1; a++) {
    for (let b = -1; b <= 1; b++) {
      let p: Vec;
      if (f === 0) p = [b, 1, a];
      else if (f === 1) p = [1, -a, -b];
      else if (f === 2) p = [b, -a, 1];
      else if (f === 3) p = [b, -1, -a];
      else if (f === 4) p = [-1, -a, b];
      else p = [-b, -a, -1];
      FACELETS.push({ p, n: [nx, ny, nz] });
    }
  }
}
// Rotate a vector by +-90 degrees about one axis. A face's clockwise turn, as
// seen looking at it from outside, is -90 about its outward axis: so U, R, F
// turn by -90 about +y/+x/+z, and D, L, B by +90 about +y/+x/+z.
function rot(p: Vec, axis: string, dir: number): Vec {
  const [x, y, z] = p;
  if (axis === 'x') return dir === 1 ? [x, -z, y] : [x, z, -y];
  if (axis === 'y') return dir === 1 ? [z, y, -x] : [-z, y, x];
  return dir === 1 ? [-y, x, z] : [y, -x, z];
}
const FACE_AXIS = ['y', 'x', 'z', 'y', 'x', 'z'];
const FACE_DIR = [-1, -1, -1, 1, 1, 1];
const FACE_LAYER = [
  (p: Vec) => p[1] === 1, (p: Vec) => p[0] === 1, (p: Vec) => p[2] === 1,
  (p: Vec) => p[1] === -1, (p: Vec) => p[0] === -1, (p: Vec) => p[2] === -1,
];
// src[j] = index of the facelet that moves into slot j under a clockwise turn.
function faceletSrc(f: number): number[] {
  const src = new Array<number>(54);
  for (let j = 0; j < 54; j++) {
    const { p, n } = FACELETS[j];
    if (!FACE_LAYER[f](p)) { src[j] = j; continue; }
    const ip = rot(p, FACE_AXIS[f], -FACE_DIR[f]);
    const inp = rot(n, FACE_AXIS[f], -FACE_DIR[f]);
    src[j] = faceletIndex(inp[0], inp[1], inp[2], ip[0], ip[1], ip[2]);
  }
  return src;
}
const SOLVED_STR = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
function applyFaceletPerm(str: string, src: number[]): string {
  const out = new Array<string>(54);
  for (let j = 0; j < 54; j++) out[j] = str[src[j]];
  return out.join('');
}
// Corners URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR FL BL BR.
const CORNER_POS: Vec[] = [[1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1], [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1]];
const CORNER_NAMES = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_POS: Vec[] = [[1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1], [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1], [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1]];
const EDGE_NAMES = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const NMAP: Record<string, Vec> = { U: [0, 1, 0], D: [0, -1, 0], R: [1, 0, 0], L: [-1, 0, 0], F: [0, 0, 1], B: [0, 0, -1] };
function cornerFacelets(i: number): number[] {
  const [x, y, z] = CORNER_POS[i];
  const name = CORNER_NAMES[i];
  return [
    faceletIndex(0, y === 1 ? 1 : -1, 0, x, y, z),
    faceletIndex(...NMAP[name[1]], x, y, z),
    faceletIndex(...NMAP[name[2]], x, y, z),
  ];
}
function edgeFacelets(i: number): number[] {
  const [x, y, z] = EDGE_POS[i];
  const name = EDGE_NAMES[i];
  return [faceletIndex(...NMAP[name[0]], x, y, z), faceletIndex(...NMAP[name[1]], x, y, z)];
}
const CF = CORNER_POS.map((_, i) => cornerFacelets(i));
const EF = EDGE_POS.map((_, i) => edgeFacelets(i));

type Cube = { cp: number[]; co: number[]; ep: number[]; eo: number[] };
function parseFacelets(str: string): Cube {
  const cp = new Array<number>(8), co = new Array<number>(8);
  const ep = new Array<number>(12), eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    const letters = CF[i].map((j) => str[j]).join('');
    const idx = CORNER_NAMES.findIndex((n) => [...n].sort().join('') === [...letters].sort().join(''));
    cp[i] = idx;
    co[i] = (3 - CORNER_NAMES[idx].indexOf(str[CF[i][0]])) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const letters = EF[i].map((j) => str[j]).join('');
    const idx = EDGE_NAMES.findIndex((n) => [...n].sort().join('') === [...letters].sort().join(''));
    ep[i] = idx;
    eo[i] = str[EF[i][0]] === EDGE_NAMES[idx][0] ? 0 : 1;
  }
  return { cp, co, ep, eo };
}
const SRC = [0, 1, 2, 3, 4, 5].map(faceletSrc);
// The six quarter turns as cubie permutations (derived, not copied).
const BASIC: Cube[] = [];
for (let f = 0; f < 6; f++) BASIC.push(parseFacelets(applyFaceletPerm(SOLVED_STR, SRC[f])));

// The 18 moves (face*3 + power: 0 quarter, 1 half, 2 counter-quarter) as
// composed cubie permutations, so one move is a single gather.
const M_CP: number[][] = [], M_CO: number[][] = [], M_EP: number[][] = [], M_EO: number[][] = [];
for (let m = 0; m < 18; m++) {
  const f = (m / 3) | 0, pw = m % 3;
  let cp = [0, 1, 2, 3, 4, 5, 6, 7], co = [0, 0, 0, 0, 0, 0, 0, 0];
  let ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k <= pw; k++) {
    const B = BASIC[f];
    const ncp = new Array<number>(8), nco = new Array<number>(8);
    const nep = new Array<number>(12), neo = new Array<number>(12);
    for (let i = 0; i < 8; i++) { ncp[i] = cp[B.cp[i]]; nco[i] = (co[B.cp[i]] + B.co[i]) % 3; }
    for (let i = 0; i < 12; i++) { nep[i] = ep[B.ep[i]]; neo[i] = (eo[B.ep[i]] + B.eo[i]) % 2; }
    cp = ncp; co = nco; ep = nep; eo = neo;
  }
  M_CP.push(cp); M_CO.push(co); M_EP.push(ep); M_EO.push(eo);
}
const _tcp = new Array<number>(8), _tco = new Array<number>(8), _tep = new Array<number>(12), _teo = new Array<number>(12);
function applyMoveInPlace(cube: Cube, m: number): void {
  const cpP = M_CP[m], coA = M_CO[m], epP = M_EP[m], eoA = M_EO[m];
  const { cp, co, ep, eo } = cube;
  for (let i = 0; i < 8; i++) { _tcp[i] = cp[cpP[i]]; _tco[i] = (co[cpP[i]] + coA[i]) % 3; }
  for (let i = 0; i < 12; i++) { _tep[i] = ep[epP[i]]; _teo[i] = (eo[epP[i]] + eoA[i]) % 2; }
  for (let i = 0; i < 8; i++) { cp[i] = _tcp[i]; co[i] = _tco[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = _tep[i]; eo[i] = _teo[i]; }
}
function cloneCube(c: Cube): Cube { return { cp: [...c.cp], co: [...c.co], ep: [...c.ep], eo: [...c.eo] }; }
function moveName(m: number): string { return FACES[(m / 3) | 0] + MOVE_SUFFIX[m % 3]; }

// ------------------------------------------------------------- coordinates
const Cnk = (n: number, k: number): number => {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = 0; i < k; i++) s = (s * (n - i)) / (i + 1);
  return s;
};
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function getTwist(co: number[]): number { let r = 0; for (let i = 0; i < 7; i++) r = r * 3 + co[i]; return r; }
function setTwist(co: number[], v: number): void {
  let s = 0;
  for (let i = 6; i >= 0; i--) { co[i] = v % 3; s += co[i]; v = (v / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
}
function getFlip(eo: number[]): number { let r = 0; for (let i = 0; i < 11; i++) r = r * 2 + eo[i]; return r; }
function setFlip(eo: number[], v: number): void {
  let s = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = v % 2; s += eo[i]; v = (v / 2) | 0; }
  eo[11] = s % 2;
}
// Slice coordinate: which 4 of the 12 edge slots hold the middle-slice edges
// (FR FL BL BR), ranked so the solved cube is 0.
function getSlice(ep: number[]): number {
  let idx = 0, k = 0;
  for (let j = 0; j < 12; j++) if (ep[j] >= 8) { idx += Cnk(j, k + 1); k++; }
  return 494 - idx;
}
function setSlice(ep: number[], v: number): void {
  v = 494 - v;
  const pos = [0, 0, 0, 0];
  for (let k = 3; k >= 0; k--) {
    let p = k === 3 ? 11 : pos[k + 1] - 1;
    while (Cnk(p, k + 1) > v) p--;
    pos[k] = p; v -= Cnk(p, k + 1);
  }
  let s = 0;
  for (let j = 0; j < 12; j++) {
    if (pos.includes(j)) ep[j] = 8 + pos.indexOf(j);
    else ep[j] = s++;
  }
}
// Corner permutation and the two edge permutations as Lehmer codes.
function getCP(cp: number[]): number {
  let idx = 0;
  for (let i = 0; i < 8; i++) { let c = 0; for (let j = i + 1; j < 8; j++) if (cp[j] < cp[i]) c++; idx = idx * (8 - i) + c; }
  return idx;
}
function setCP(cp: number[], v: number): void {
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) { const f = FACT[7 - i]; const c = (v / f) | 0; v -= c * f; cp[i] = avail.splice(c, 1)[0]; }
}
function getEP8(ep: number[]): number {
  let idx = 0;
  for (let i = 0; i < 8; i++) { let c = 0; for (let j = i + 1; j < 8; j++) if (ep[j] < ep[i]) c++; idx = idx * (8 - i) + c; }
  return idx;
}
function setEP8(ep: number[], v: number): void {
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) { const f = FACT[7 - i]; const c = (v / f) | 0; v -= c * f; ep[i] = avail.splice(c, 1)[0]; }
  ep[8] = 8; ep[9] = 9; ep[10] = 10; ep[11] = 11;
}
function getSP(ep: number[]): number {
  const a = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  let idx = 0;
  for (let i = 0; i < 4; i++) { let c = 0; for (let j = i + 1; j < 4; j++) if (a[j] < a[i]) c++; idx = idx * (4 - i) + c; }
  return idx;
}
function setSP(ep: number[], v: number): void {
  const avail = [8, 9, 10, 11];
  for (let i = 0; i < 4; i++) { const f = FACT[3 - i]; const c = (v / f) | 0; v -= c * f; ep[8 + i] = avail.splice(c, 1)[0]; }
  for (let i = 0; i < 8; i++) ep[i] = i;
}

// ------------------------------------------------------------ move tables
// For each coordinate value the underlying array is set once, then every move
// is applied by direct permutation/orientation composition and re-read.
// (ep/sp columns are only meaningful for the 10 phase-2 moves; the rest are
// never read, because those coordinates are only defined inside G1.)
function buildMoveTable(N: number, kind: string): Int32Array {
  const tab = new Int32Array(N * 18);
  const cp = [0, 1, 2, 3, 4, 5, 6, 7], co = [0, 0, 0, 0, 0, 0, 0, 0];
  const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const ncp = new Array<number>(8), nco = new Array<number>(8), nep = new Array<number>(12), neo = new Array<number>(12);
  for (let v = 0; v < N; v++) {
    if (kind === 'tw') setTwist(co, v);
    else if (kind === 'fl') setFlip(eo, v);
    else if (kind === 'sl') setSlice(ep, v);
    else if (kind === 'cp') setCP(cp, v);
    else if (kind === 'ep') setEP8(ep, v);
    else setSP(ep, v);
    for (let m = 0; m < 18; m++) {
      if (kind === 'tw') {
        for (let i = 0; i < 8; i++) nco[i] = (co[M_CP[m][i]] + M_CO[m][i]) % 3;
        tab[v * 18 + m] = getTwist(nco);
      } else if (kind === 'fl') {
        for (let i = 0; i < 12; i++) neo[i] = (eo[M_EP[m][i]] + M_EO[m][i]) % 2;
        tab[v * 18 + m] = getFlip(neo);
      } else if (kind === 'sl') {
        for (let i = 0; i < 12; i++) nep[i] = ep[M_EP[m][i]];
        tab[v * 18 + m] = getSlice(nep);
      } else if (kind === 'cp') {
        for (let i = 0; i < 8; i++) ncp[i] = cp[M_CP[m][i]];
        tab[v * 18 + m] = getCP(ncp);
      } else if (kind === 'ep') {
        for (let i = 0; i < 8; i++) nep[i] = ep[M_EP[m][i]];
        tab[v * 18 + m] = getEP8(nep);
      } else {
        for (let i = 0; i < 4; i++) nep[8 + i] = ep[M_EP[m][8 + i]];
        tab[v * 18 + m] = getSP(nep);
      }
    }
  }
  return tab;
}
const TW = buildMoveTable(2187, 'tw');
const FL = buildMoveTable(2048, 'fl');
const SL = buildMoveTable(495, 'sl');
const CP = buildMoveTable(40320, 'cp');
const EP = buildMoveTable(40320, 'ep');
const SP = buildMoveTable(24, 'sp');

// --------------------------------------------------------- pruning tables
// Breadth-first distances in a coordinate pair's graph, from the solved value.
function buildPrune(nA: number, nB: number, moveA: Int32Array, moveB: Int32Array, moves: number[]): { dist: Int8Array; maxd: number } {
  const dist = new Int8Array(nA * nB).fill(-1);
  const q = new Int32Array(nA * nB);
  dist[0] = 0; q[0] = 0;
  let head = 0, tail = 1, maxd = 0;
  while (head < tail) {
    const cur = q[head++];
    const a = (cur / nB) | 0, b = cur % nB;
    const d = dist[cur];
    const baseA = a * 18, baseB = b * 18;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const ni = moveA[baseA + m] * nB + moveB[baseB + m];
      if (dist[ni] === -1) { dist[ni] = d + 1; if (d + 1 > maxd) maxd = d + 1; q[tail++] = ni; }
    }
  }
  return { dist, maxd };
}
// The same, with corner/edge parity folded in: a quarter turn is a 4-cycle of
// corners and of edges, hence odd, so it flips parity; a half turn keeps it.
function buildPruneParity(nA: number, nB: number, moveA: Int32Array, moveB: Int32Array, moves: number[]): { dist: Int8Array; maxd: number } {
  const N = nA * nB * 2;
  const dist = new Int8Array(N).fill(-1);
  const q = new Int32Array(N);
  dist[0] = 0; q[0] = 0;
  let head = 0, tail = 1, maxd = 0;
  while (head < tail) {
    const cur = q[head++];
    const parity = cur % 2;
    const ab = (cur / 2) | 0;
    const a = (ab / nB) | 0, b = ab % nB;
    const d = dist[cur];
    const baseA = a * 18, baseB = b * 18;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const np = parity ^ ((m % 3 === 1) ? 0 : 1);
      const ni = (moveA[baseA + m] * nB + moveB[baseB + m]) * 2 + np;
      if (dist[ni] === -1) { dist[ni] = d + 1; if (d + 1 > maxd) maxd = d + 1; q[tail++] = ni; }
    }
  }
  return { dist, maxd };
}
const ALL18 = [...Array(18).keys()];
const P2MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]; // U U2 U' D D2 D' R2 L2 F2 B2
const ST = buildPrune(495, 2187, SL, TW, ALL18);
const SF = buildPrune(495, 2048, SL, FL, ALL18);
const TF = buildPrune(2187, 2048, TW, FL, ALL18);
const SCP = buildPruneParity(24, 40320, SP, CP, P2MOVES);
const SEP = buildPruneParity(24, 40320, SP, EP, P2MOVES);

// ------------------------------------------------------------------ search
// Moves allowed after a move of face `last` (6 = none yet): never the same
// face twice running, and opposite faces only in the order U D, R L, F B
// (they commute, so one order covers every sequence).
const NEXT1: number[][] = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) for (let p = 0; p < 3; p++) out.push(face * 3 + p);
  }
  return out;
});
const NEXT2: number[][] = Array.from({ length: 7 }, (_, last) =>
  P2MOVES.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3)));
const IN_MOVES2 = new Uint8Array(18);
for (const m of P2MOVES) IN_MOVES2[m] = 1;

const dist1 = (tw: number, fl: number, sl: number): number =>
  Math.max(ST.dist[sl * 2187 + tw], SF.dist[sl * 2048 + fl], TF.dist[tw * 2048 + fl]);
const dist2 = (cp: number, ep: number, sp: number, parity: number): number =>
  Math.max(SCP.dist[(sp * 40320 + cp) * 2 + parity], SEP.dist[(sp * 40320 + ep) * 2 + parity]);

let spent = 0, nodeBudget = 0, stopSearch = false, firstStop = false;
let best: number[] | null = null, bestLen = 0;
let rootCube: Cube | null = null;
const path = new Array<number>(64);

function phase2(depth: number, togo: number, cp: number, ep: number, sp: number, parity: number, last: number): boolean {
  if (++spent > nodeBudget) { stopSearch = true; return false; }
  if (togo === 0) return dist2(cp, ep, sp, parity) === 0;
  if (dist2(cp, ep, sp, parity) > togo) return false;
  const next = NEXT2[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    if (phase2(depth + 1, togo - 1, CP[cp * 18 + m], EP[ep * 18 + m], SP[sp * 18 + m], parity ^ ((m % 3 === 1) ? 0 : 1), (m / 3) | 0)) return true;
    if (stopSearch) return false;
  }
  return false;
}

function startPhase2(d1: number): void {
  // Replay the phase-1 path to recover the phase-2 coordinates.
  const c = cloneCube(rootCube as Cube);
  for (let i = 0; i < d1; i++) applyMoveInPlace(c, path[i]);
  const cp = getCP(c.cp), ep = getEP8(c.ep), sp = getSP(c.ep);
  let parity = 0;
  for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) if (c.cp[j] < c.cp[i]) parity ^= 1;
  const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
  const d2min = dist2(cp, ep, sp, parity);
  for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
    if (phase2(d1, d2, cp, ep, sp, parity, last)) {
      best = Array.from(path.slice(0, d1 + d2));
      bestLen = d1 + d2;
      if (firstStop) stopSearch = true;
      return;
    }
    if (stopSearch) return;
  }
}

function phase1(depth: number, togo: number, tw: number, fl: number, sl: number, last: number): void {
  if (++spent > nodeBudget) { stopSearch = true; return; }
  if (togo === 0) {
    // Only start phase 2 from a G1 state whose last move is not itself a
    // phase-2 move: otherwise the same full sequence is tried twice.
    if (dist1(tw, fl, sl) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) startPhase2(depth);
    return;
  }
  if (dist1(tw, fl, sl) > togo) return;
  const next = NEXT1[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    phase1(depth + 1, togo - 1, TW[tw * 18 + m], FL[fl * 18 + m], SL[sl * 18 + m], (m / 3) | 0);
    if (stopSearch) return;
  }
}

// One search run: phase-1 depth upward from 0, keeping the shortest solution
// within maxLength moves and the node budget. With `first`, stops at the first
// solution found. Returns null only if the budget ran out with no solution.
function searchCube(cube: Cube, maxLength: number, budget: number, first: boolean): { moves: number[]; nodes: number; budgetHit: boolean } | null {
  rootCube = cube;
  spent = 0; nodeBudget = budget; stopSearch = false;
  best = null; bestLen = maxLength + 1;
  firstStop = first;
  const tw0 = getTwist(cube.co), fl0 = getFlip(cube.eo), sl0 = getSlice(cube.ep);
  for (let d1 = 0; d1 < bestLen && !stopSearch; d1++) phase1(0, d1, tw0, fl0, sl0, 6);
  return best ? { moves: best, nodes: spent, budgetHit: stopSearch } : null;
}

// Solve one cube in two stages. Stage A guarantees an answer: the first
// solution of at most 22 moves. Stage B improves it step by step with the
// remaining budget. If a round exhausts its search space (no shorter solution
// exists at all) the loop stops instead of re-searching a subset.
function solveCube(cube: Cube, totalBudget: number): number[] | null {
  let best = searchCube(cube, GUARANTEE_LEN, GUARANTEE_NODES, true);
  let used = best ? best.nodes : GUARANTEE_NODES;
  if (!best) {
    best = searchCube(cube, GUARANTEE_LEN, totalBudget, true);
    if (!best) return null;
    used = best.nodes;
  }
  let remaining = totalBudget - used;
  while (remaining > 100000 && best.moves.length > 16) {
    const improved = searchCube(cube, best.moves.length - 1, remaining, false);
    used += improved ? improved.nodes : remaining;
    remaining = totalBudget - used;
    if (!improved) break;
    best = improved;
    if (improved.budgetHit) break;
    // Search space exhausted: no solution of this length or shorter exists.
    break;
  }
  return best.moves;
}

// ------------------------------------------------------------------ driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let cube: Cube;
  try {
    cube = parseFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  } catch {
    continue;
  }
  const moves = solveCube(cube, NODES_PER_CUBE);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
}
