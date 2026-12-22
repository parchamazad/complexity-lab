// Run the web app's own model functions (web/index.html) in Node on fixed inputs, and dump
// what the Python side needs to repeat the same computations: final states, the graph the
// app generated, and the exact sequences of random numbers it drew.
//
//   node tools/web_app_models.js OUT.json [section,section,...] [sirTrials]
//
// tools/check_web_app.py runs this and does the comparison.
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const html = fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8");
const start = html.indexOf("/* =========================================================== 1 · LIFE */");
const end = html.indexOf("/* =================================================== 12 · BLACK HOLE (GLSL) */");
if (start < 0 || end < 0) throw new Error("model section markers not found in web/index.html");
const code = html.slice(start, end);

const SIMS = {};                                 // the model code assigns SIMS.life, SIMS.boids, ...
const mouse = { x: 0, y: 0, inside: false, down: false };

// A seeded generator stands in for Math.random so a run can be repeated; with `recording`
// on, every draw is kept so Python can replay the same random numbers.
let seed = 20261130;
function nextRandom() {
  seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
let recording = false;
const draws = [];
Math.random = () => { const v = nextRandom(); if (recording) draws.push(v); return v; };

eval(code);                                      // defines the model objects and functions

const noop = () => {};
const ctx = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });
const renderer = { put: noop, draw: noop };
const outFile = process.argv[2];
const ONLY = process.argv[3] ? process.argv[3].split(",") : null;
const SIR_TRIALS = process.argv[4] ? +process.argv[4] : 400;
const out = {};
const section = (name, fn) => { if (!ONLY || ONLY.includes(name)) fn(); };

// A deterministic run of each model on fixed inputs
section("life", () => {                          // Game of Life, 40x40 torus, 60 steps
  const L = SIMS.life; L.N = 40; L.grid = new Uint8Array(1600); L.next = new Uint8Array(1600);
  for (let i = 0; i < 1600; i++) L.grid[i] = Math.random() < 0.3 ? 1 : 0;
  const initial = Array.from(L.grid);
  for (let i = 0; i < 60; i++) lifeStep();
  out.life = { n: 40, initial, final: Array.from(L.grid) };
});

section("ant", () => {                           // Langton's ant, empty 61x61 torus, 3000 steps
  const A = SIMS.ant; A.N = 61; A.grid = new Uint8Array(61 * 61); A.px = new Uint8ClampedArray(61 * 61 * 4);
  A.r = renderer; A.ctx = ctx; antCenter(); A.speed = 3000; A.frame();
  out.ant = { n: 61, steps: A.steps, x: A.x, y: A.y, dir: A.dir, grid: Array.from(A.grid) };
});

section("sand", () => {                          // sandpile, 48x48, 1500 centre drops then 200 given drops
  const S = SIMS.sand; S.N = 48; S.grid = new Uint8Array(48 * 48); S.flash = new Float32Array(48 * 48); S.total = 0;
  for (let i = 0; i < 1500; i++) sandDrop(24, 24);
  const randomDrops = [];
  for (let k = 0; k < 200; k++) { const x = (Math.random() * 48) | 0, y = (Math.random() * 48) | 0; randomDrops.push([x, y]); sandDrop(x, y); }
  out.sand = { n: 48, centreDrops: 1500, randomDrops, final: Array.from(S.grid) };
  // The tab's load-time pour (stack toppling) against the same grains poured with sandDrop.
  S.grid = new Uint8Array(48 * 48); sandPreDrive(1500); out.sand.preDrive = Array.from(S.grid);
  S.N = 96; S.grid = new Uint8Array(96 * 96); S.total = 0;
  const t0 = Date.now(); sandPreDrive(40000);
  let h = 0; for (const v of S.grid) h += v;
  out.sand.tab = { ms: Date.now() - t0, meanHeight: h / (96 * 96) };
});

section("grayScott", () => {                     // one step and 201 steps from a random state
  const T = SIMS.turing; const W = 48, H = 48; T.W = W; T.H = H; T.f = 0.037; T.k = 0.06;
  T.A = new Float32Array(W * H); T.B = new Float32Array(W * H); T.Abuf = null; T.Bbuf = null;
  for (let i = 0; i < W * H; i++) { T.A[i] = 0.5 + (Math.random() - 0.5) * 0.2; T.B[i] = Math.random() * 0.1; }
  const initial = { A: Array.from(T.A), B: Array.from(T.B) };
  turingStep(T);
  const one = { A: Array.from(T.A), B: Array.from(T.B) };
  for (let i = 0; i < 200; i++) turingStep(T);
  out.grayScott = { w: W, h: H, f: 0.037, k: 0.06, dA: 1.0, dB: 0.5, initial, one, after201: { A: Array.from(T.A), B: Array.from(T.B) } };
});

section("arms", () => {                          // Richardson's equations by RK4 from (20, 12)
  const presets = [[1.0, 2.2, 0.3], [2.5, 1.0, 0.2], [1.0, 2.0, -1.0], [0.2, 0.2, 0.3],
                   [1.0, 1.0, 0.0], [1.0, 1.0, -0.3], [1.05, 1.0, -1.0]];   // marginal, and a run that goes down
  out.arms = presets.map(([a, b, g]) => {
    const R = SIMS.arms; R.a = a; R.b = b; R.g = g; armsSolve();
    return { a, b, g, stable: R.stable, fp: R.fp, outlook: R.outlook, traj: R.traj.filter((_, i) => i % 20 === 0) };
  });
});

section("wealth", () => {                        // the Wealth tab and one round of the Central bank tab
  const We = SIMS.wealth; We.N = 300; We.money = new Float64Array(300).fill(100); We.pool = 0; We.round = 0;
  We.adv = 0.6; We.tax = 0.2;
  draws.length = 0; recording = true;
  for (let r = 0; r < 40; r++) wealthStep(1000);
  recording = false;
  out.wealth = { n: 300, rounds: 40, trades: 1000, adv: 0.6, tax: 0.2, draws: Array.from(draws), final: Array.from(We.money), stats: wealthStats() };
  const eco = bankEconomy(400, 100);
  draws.length = 0; recording = true;
  bankRound(eco, 0.15, 0.5);
  recording = false;
  out.bank = { n: 400, trades: 1200, draws: Array.from(draws), final: Array.from(eco.m), gini: eco.gini, growth: 1 + 0.0009 * (1 - eco.gini) };
});

section("fire", () => {                          // forest fire, 64x64, 60 steps with the draws kept
  const F = SIMS.fire; const n = 64; F.N = n; F.g = new Uint8Array(n * n); F.px = new Uint8ClampedArray(n * n * 4);
  F.r = renderer; F.ctx = ctx; F.p = 0.02; F.f = 0.0003;
  for (let i = 0; i < n * n; i++) F.g[i] = Math.random() < 0.45 ? 1 : 0;
  const initial = Array.from(F.g), steps = [];
  for (let t = 0; t < 60; t++) { draws.length = 0; recording = true; F.frame(); recording = false; steps.push(Array.from(draws)); }
  out.fire = { n, p: 0.02, f: 0.0003, initial, steps, final: Array.from(F.g) };
});

section("network", () => {                       // the Vaccines tab's Barabási-Albert generator, draw by draw
  draws.length = 0; recording = true;
  const edges = baNetwork(120, 2);
  recording = false;
  const degreeProfiles = [];                      // and 300 more networks, to compare the two generators as distributions
  for (let k = 0; k < 300; k++) {
    const deg = new Array(120).fill(0);
    for (const [a, b] of baNetwork(120, 2)) { deg[a]++; deg[b]++; }
    degreeProfiles.push(deg.sort((x, y) => y - x));
  }
  out.network = { n: 120, m: 2, edges, draws: Array.from(draws), degreeProfiles };
});

section("sir", () => {                           // the Vaccines tab: final sizes on the app's own graph
  const E = SIMS.epidemic; E.canvas = { width: 600, height: 400, addEventListener: noop }; E.ctx = ctx;
  epidemicReset();
  const edges = E.edges.map(([a, b]) => [a, b]);
  const deg = new Array(120).fill(0);
  for (const [a, b] of edges) { deg[a]++; deg[b]++; }
  const targeted = deg.map((d, i) => [d, i]).sort((x, y) => y[0] - x[0]).slice(0, 15).map(([, i]) => i);
  const picked = new Set(); while (picked.size < 15) picked.add((Math.random() * 120) | 0);
  const random = [...picked].sort((a, b) => a - b);
  const trials = (vax) => {
    let s = 0, s2 = 0;
    for (let k = 0; k < SIR_TRIALS; k++) { const v = simulateFinal(new Set(vax)); s += v; s2 += v * v; }
    const mean = s / SIR_TRIALS;
    return { mean, sd: Math.sqrt(Math.max(s2 / SIR_TRIALS - mean * mean, 0)), count: SIR_TRIALS };
  };
  out.sir = { n: 120, edges, beta: 0.25, gamma: 0.08, targeted, random, none: trials([]), targetedResult: trials(targeted), randomResult: trials(random) };
});

section("boids", () => {
  // (a) the same input in both implementations: 80 boids on a 100 x 100 torus with the
  //     library's constants, no hawk, one time unit per frame
  const B = SIMS.boids; B.w = 100; B.h = 100; B.ctx = ctx; B.hawk = false; mouse.inside = false;
  B.px = new Float32Array(600); B.py = new Float32Array(600); B.vx = new Float32Array(600); B.vy = new Float32Array(600);
  B.n = 0; boidsResize(80);
  B.wSep = 1.5; B.wAli = 1; B.wCoh = 1;
  B.scale = 1; B.perception = 12; B.separation = 4; B.maxSpeed = 3; B.maxForce = 0.15; B.dt = 1;
  const state = () => ({ px: Array.from(B.px.slice(0, 80)), py: Array.from(B.py.slice(0, 80)), vx: Array.from(B.vx.slice(0, 80)), vy: Array.from(B.vy.slice(0, 80)) });
  const initial = state();
  B.frame(1 / 60);
  const one = state();
  for (let t = 0; t < 29; t++) B.frame(1 / 60);
  const thirty = state();
  // (a') the same input magnified 3x, as the tab draws it on a big canvas: every length and
  //      speed times 3. One step must be the library's step, times 3.
  const k = 3;
  B.w = 100 * k; B.h = 100 * k; B.scale = k;
  B.perception = 12 * k; B.separation = 4 * k; B.maxSpeed = 3 * k; B.maxForce = 0.15 * k;
  for (let i = 0; i < 80; i++) { B.px[i] = initial.px[i] * k; B.py[i] = initial.py[i] * k; B.vx[i] = initial.vx[i] * k; B.vy[i] = initial.vy[i] * k; }
  B.frame(1 / 60);
  const magnified = { k, ...state() };
  // (b) the tab's own defaults on a large canvas: does it flock? (900 frames = 15 s at 60 fps)
  B.w = 900; B.h = 560; B.n = 0; B.perceptionFactor = 1; boidsResize(320);
  const order = () => { let vx = 0, vy = 0; for (let i = 0; i < B.n; i++) { const v = Math.hypot(B.vx[i], B.vy[i]) || 1; vx += B.vx[i] / v; vy += B.vy[i] / v; } return Math.hypot(vx, vy) / B.n; };
  const orderStart = order();
  for (let t = 0; t < 900; t++) B.frame(1 / 60);
  const orderAfter900 = order();
  for (let t = 0; t < 1350; t++) B.frame(1 / 60);              // 2,250 frames in all
  let nn = 0;                                                    // mean nearest-neighbour distance, in model units
  for (let i = 0; i < B.n; i++) {
    let best = Infinity;
    for (let j = 0; j < B.n; j++) {
      if (i === j) continue;
      let dx = B.px[j] - B.px[i], dy = B.py[j] - B.py[i];
      dx -= B.w * Math.round(dx / B.w); dy -= B.h * Math.round(dy / B.h);
      best = Math.min(best, Math.hypot(dx, dy));
    }
    nn += best;
  }
  out.boids = { sameInput: { n: 80, box: 100, initial, one, thirty, magnified },
                defaults: { n: 320, box: [900, 560], scale: B.scale, orderStart, orderAfter900, spacing2250: nn / B.n / B.scale } };
});

function physRun(name, extra, W, H, N, steps) {   // the Physarum tab on a small box, every random number kept
  const P = SIMS.physarum;
  P.W = W; P.H = H; P.field = new Float32Array(W * H); P.buf = new Float32Array(W * H);
  physSettings(P);
  Object.assign(P, extra);
  P.N = N;
  physResize(P, Math.max(N, P.maxN));
  P.food = extra.food;
  physFood(P);
  draws.length = 0; recording = true;
  physScatter();
  for (let t = 0; t < steps; t++) physStep(P);
  recording = false;
  out[name] = { w: W, h: H, agents: N, steps, food: P.food, agents_left: P.n,
                settings: { sensor_angle: P.sa, rotation_angle: P.ra, sensor_dist: P.so, step_size: P.step,
                            deposit: P.deposit, decay: P.decay, diffuse: P.diffuse, food_release: P.foodRelease,
                            food_radius: P.foodRadius, torus: P.torus, population: P.population, divide_rate: P.divideRate,
                            die_rate: P.dieRate, rich: P.rich, sparse: P.sparse, max_agents: P.maxN },
                draws: Array.from(draws), final: Array.from(P.field) };
}

section("physarum", () => {                          // 540 agents on 120 x 90 (one in twenty cells), 400 steps, four variants
  const food = [[30, 84], [70, 24], [45, 60], [76, 96], [12, 30], [0, 108]];   // the last one on the top wall: its disc stops there
  physRun("physarum", { food }, 120, 90, 540, 400); // the tab's own rules
  physRun("physarum_adapt", { food, population: "adapt", divideRate: 0.2, dieRate: 0.01, rich: 0.2, sparse: 0.1, maxN: 900 },
          120, 90, 540, 400);                       // agents dividing on rich trail and dying on sparse trail
  physRun("physarum_torus_adapt", { food, torus: true, population: "adapt", divideRate: 0.2, dieRate: 0.01, rich: 0.2, sparse: 0.1, maxN: 900 },
          120, 90, 540, 400);                       // the same with no walls, where a child may be born across the seam
  physRun("physarum_torus", { food, torus: true, population: "apoptosis", dieRate: 0.004 }, 120, 90, 540, 400);
});

fs.writeFileSync(outFile, JSON.stringify(out));
console.log("wrote", outFile, "sections:", Object.keys(out).join(" "));
