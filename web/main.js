const $ = (name) => document.getElementById(name);
const params = new URLSearchParams(location.search);

// ---- Drawing: the workers' strips, plus bloom, a vignette and tone mapping ----

const canvas = $('view');
const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });

const VERTEX = `#version 300 es
out vec2 uv;   // from the top left
void main() {
  vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.;
  uv = vec2(p.x, 1. - p.y);
  gl_Position = vec4(p * 2. - 1., 0, 1);
}`;
const HEADER = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
uniform sampler2D scene, glow;
uniform vec2 size;
vec3 decode(vec3 s) { return s * s * 8.; }
vec3 encode(vec3 c) { return sqrt(clamp(c / 8., 0., 1.)); }
`;
// The scene's texture is on its side, as Julia stores pictures by column.
const BRIGHT = HEADER + `
void main() {
  vec3 sum = vec3(0);
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
    vec2 p = uv + (vec2(i, j) - 1.5) / size;
    vec3 c = decode(texture(scene, p.yx).rgb);
    float l = dot(c, vec3(.3, .59, .11));
    sum += c * max(0., l - 1.) / max(l, 1e-4);
  }
  color = vec4(encode(sum / 16.), 1);
}`;
const BLUR = HEADER + `
uniform vec2 step_;
void main() {
  vec3 sum = vec3(0); float total = 0.;
  vec2 p = vec2(uv.x, 1. - uv.y);
  for (int i = -9; i <= 9; i++) {
    float w = exp(-float(i * i) / 24.);
    sum += w * decode(texture(glow, p + float(i) * step_).rgb); total += w;
  }
  color = vec4(encode(sum / total), 1);
}`;
const FINAL = HEADER + `
float tone(float x) { return x < .8 ? x : .8 + .2 * (1. - exp((.8 - x) * 5.)); }
void main() {
  vec3 c = decode(texture(scene, uv.yx).rgb) + 1.4 * decode(texture(glow, vec2(uv.x, 1. - uv.y)).rgb);
  vec2 q = uv * 2. - 1.;
  float d2 = .8 * q.x * q.x + q.y * q.y;
  c *= 1. - .32 * d2 * (1. + .25 * d2);
  float noise = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5;   // against banding
  color = vec4(vec3(tone(c.r), tone(c.g), tone(c.b)) + noise / 255., 1);
}`;

function program(fragment) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source); gl.compileShader(s); gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  gl.useProgram(p);
  gl.uniform1i(gl.getUniformLocation(p, 'scene'), 0);
  gl.uniform1i(gl.getUniformLocation(p, 'glow'), 1);
  return { p, size: gl.getUniformLocation(p, 'size'), step: gl.getUniformLocation(p, 'step_') };
}

function texture(w, h) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGB10_A2, w, h);
  for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR);
  return t;
}

let bright, blur, final, buffers;

function makeBuffers(W, H) {
  if (buffers) {
    gl.deleteTexture(buffers.scene);
    for (const g of buffers.glow) { gl.deleteTexture(g.t); gl.deleteFramebuffer(g.f); }
  }
  gl.activeTexture(gl.TEXTURE0);
  const bw = W >> 2, bh = H >> 2;
  const glow = [0, 1].map(() => {
    const t = texture(bw, bh), f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { t, f };
  });
  buffers = { W, H, bw, bh, scene: texture(H, W), glow };
}

function show(strips) {
  const { W, H, bw, bh, scene, glow } = buffers;
  const pass = (to, w, h, { p, size, step }, dx, dy) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, to);
    gl.viewport(0, 0, w, h);
    gl.useProgram(p);
    if (size) gl.uniform2f(size, W, H);
    if (step) gl.uniform2f(step, dx, dy);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  const use = (unit, t) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); };
  use(1, null);
  use(0, scene);
  for (const { x0, w, pixels } of strips)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, x0, H, w, gl.RGBA, gl.UNSIGNED_INT_2_10_10_10_REV, pixels);
  pass(glow[0].f, bw, bh, bright);
  use(1, glow[0].t); pass(glow[1].f, bw, bh, blur, 1 / bw, 0);
  use(1, glow[1].t); pass(glow[0].f, bw, bh, blur, 0, 1 / bh);
  use(1, glow[0].t); pass(null, canvas.width, canvas.height, final);
}

// ---- Workers ----

const touch = matchMedia('(pointer: coarse)').matches;
const N = +params.get('workers') || Math.max(1, Math.min(touch ? 4 : 10, (navigator.hardwareConcurrency || 4) - 1));
let workers = [], strips = [], costs = Array(N).fill(1);
let id = 0, waiting = 0, finished = null;   // of the frame being drawn
let quality = +params.get('quality') || (touch ? 0.35 : 0.8);   // pixels, as a share of 1280 by 720
const MAX_QUALITY = touch ? 0.6 : 2.25;
let slowest = [];

function layout() {
  const ratio = devicePixelRatio || 1;
  const vw = Math.max(1, innerWidth), vh = Math.max(1, innerHeight);
  canvas.width = Math.round(vw * ratio); canvas.height = Math.round(vh * ratio);
  const scale = Math.min(ratio, Math.sqrt(quality * 1280 * 720 / (vw * vh)));
  const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  const W = Math.min(limit, Math.max(16 * N, Math.round(vw * scale / 4) * 4)) & ~3;
  const H = Math.min(limit, Math.max(64, Math.round(vh * scale / 4) * 4)) & ~3;
  // Share out the columns so that each worker takes as long, going by how long their strips took.
  const old = strips.length ? strips.map((s) => [s.x0 / s.W, s.w / s.W]) : costs.map((_, i) => [i / N, 1 / N]);
  const total = costs.reduce((a, b) => a + b);
  const edges = [0];
  for (let k = 1, i = 0, sum = 0; k < N; k++) {
    const goal = total * k / N;
    while (i < N - 1 && sum + costs[i] < goal) sum += costs[i++];
    const at = old[i][0] + old[i][1] * (goal - sum) / costs[i];
    edges.push(Math.min(W - 8 * (N - k), Math.max(edges[k - 1] + 8, Math.round(at * W / 4) * 4)));
  }
  edges.push(W);
  strips = workers.map((_, i) => ({ W, x0: edges[i], w: edges[i + 1] - edges[i], pixels: null }));
  id++;
  waiting = 0; finished = null; slowest = [];
  makeBuffers(W, H);
  workers.forEach((w, i) => w.postMessage({ id, layout: { W, H, x0: strips[i].x0, w: strips[i].w } }));
}

function received(i, m) {
  if (m.id !== id) return;
  strips[i].pixels = m.pixels; strips[i].ms = m.ms;
  costs[i] += 0.1 * (m.ms - costs[i]);
  if (--waiting === 0) { finished = strips.map((s) => ({ ...s })); slowest.push(Math.max(...strips.map((s) => s.ms))); start(); }
}

// Every so often, changes the resolution to suit the computer, or shares out the work again.
function adapt() {
  if (slowest.length < 45) return;
  const ms = slowest.sort((a, b) => a - b)[slowest.length >> 1];
  slowest = [];
  const uneven = Math.max(...costs) > 1.25 * costs.reduce((a, b) => a + b) / N;
  const before = quality;
  if (!params.has('quality')) {
    if (ms > 24) quality = Math.max(0.2, quality * Math.max(0.6, 20 / ms));
    else if (ms < 13) quality = Math.min(MAX_QUALITY, quality * Math.min(1.3, 15 / ms));
  }
  if (uneven || Math.abs(quality / before - 1) > 0.05) layout();
}

globalThis.stats = () => ({ W: buffers.W, H: buffers.H, quality, strips: strips.map((s) => [s.x0, s.w, Math.round(s.ms)]), costs: costs.map(Math.round) });

// ---- The journey ----

let speed = 7, v = 7, dist = +params.get('start') || 0, time = 0, last = 0, resized = false;

function tick() {
  requestAnimationFrame(tick);
  if (finished) {
    show(finished);
    finished = null;
    document.body.classList.add('ready');
    adapt();
  }
  if (resized) { resized = false; layout(); }
  start();
}

// Starts on the next frame, while the last one may still be waiting to be shown.
function start() {
  if (waiting || finished && performance.now() - last < 12 || resized || document.hidden) return;
  const now = performance.now();
  const dt = Math.min(0.1, (now - last) / 1000);   // after a pause, carry on from where it stopped
  last = now;
  v += (speed - v) * (1 - Math.exp(-3 * dt));
  dist += v * dt; time += dt;
  waiting = N;
  for (const w of workers) w.postMessage({ dist, time, dt, moving: 1 });
}

let hiding;
function hint(text, seconds) {
  $('hint').textContent = text;
  $('hint').classList.add('show');
  clearTimeout(hiding);
  hiding = setTimeout(() => $('hint').classList.remove('show'), seconds * 1000);
}
function change(by) {
  speed = Math.max(-40, Math.min(40, speed + by));
  hint(`Speed ${speed}`, 1.5);
}
addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { change(e.key === 'ArrowUp' ? 1 : -1); e.preventDefault(); }
  if (e.key === 'f') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.();
});
for (const [name, by] of [['faster', 1], ['slower', -1]]) {
  let timer;
  $(name).addEventListener('pointerdown', () => { change(by); timer = setInterval(change, 120, by); });
  for (const e of ['pointerup', 'pointercancel', 'pointerleave']) $(name).addEventListener(e, () => clearInterval(timer));
}
addEventListener('resize', () => { resized = true; });

// ---- Starting ----

async function unzip(response) {
  if (!response.ok) throw new Error(`${response.url}: ${response.status}`);
  const bytes = await response.arrayBuffer();
  const [a, b] = new Uint8Array(bytes);
  if (a !== 0x1f || b !== 0x8b) return bytes;   // the server unzipped it
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

try {
  if (!gl) throw new Error('WebGL 2 is not available');
  [bright, blur, final] = [BRIGHT, BLUR, FINAL].map(program);
  gl.bindVertexArray(gl.createVertexArray());
  const [module, world] = await Promise.all([
    fetch('snow.wasm').then((r) => r.arrayBuffer()).then((b) => WebAssembly.compile(b)),
    fetch('world.bin.gz').then(unzip),
  ]);
  workers = await Promise.all(Array.from({ length: N }, (_, i) => new Promise((resolve, reject) => {
    const w = new Worker('worker.js');
    w.onerror = (e) => reject(new Error(e.message));
    w.onmessage = ({ data }) => data.loaded ? resolve(w) : received(i, data);
    w.postMessage({ module, world });
  })));
  layout();
  last = performance.now();
  requestAnimationFrame(tick);
  hint(touch ? 'Use the arrows to change speed' : '↑↓ change speed · F for full screen', 6);
} catch (e) {
  console.error(e);
  $('message').textContent = `This page couldn't start. It needs a recent browser: Chrome 130, Firefox 134 or Safari 26.2, or later. (${e.message})`;
}
