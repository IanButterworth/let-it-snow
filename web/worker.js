// Runs its own copy of the Julia program, and draws one strip of each frame.
const TERRAIN = 64 + 24 * 1024 * 1024;   // where the terrain ends; the world file goes after it
let wasm, scene, renderer, size, id;

onmessage = async ({ data: m }) => {
  if (m.module) {
    const { exports } = await WebAssembly.instantiate(m.module, {});
    wasm = exports;
    wasm.reserve(TERRAIN + m.world.byteLength + 64);
    new Uint8Array(wasm.memory.buffer).set(new Uint8Array(m.world), TERRAIN);
    scene = wasm.load_scene(TERRAIN);
    postMessage({ loaded: true });
  } else if (m.layout) {
    const { W, H, x0, w } = m.layout;
    const old = renderer;
    renderer = wasm.make_renderer(scene, W, H, x0, w);
    if (old) wasm['resume!'](renderer, old);
    size = w * H; id = m.id;
  } else {
    const start = performance.now();
    const at = wasm['frame!'](renderer, m.dist, m.time, m.dt, m.moving);
    const pixels = new Uint32Array(wasm.memory.buffer, at, size).slice();
    postMessage({ id, pixels, ms: performance.now() - start }, [pixels.buffer]);
  }
};
