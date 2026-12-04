// Inference worker: preprocess (resize + normalise) and run the RF-DETR keypoint ONNX model.
// WebGPU uses a build with a larger dispatch batch (maxDispatchNumber 16 -> 2048): every queue.submit costs
// milliseconds of round-trip latency, and the stock build submits ~40 times per inference.
// messages that arrive while the runtime is still being imported are queued, not lost
const early = []; self.onmessage = (e) => early.push(e);
const EP = new URL(self.location.href).searchParams.get('ep') || 'wasm';
// The threaded runtime reserves its whole maximum heap as shared memory up front (stock: 4 GB).  iOS reclaims such
// reservations lazily, so a few reloads exhaust the address space ("RangeError: Out of memory").  1 GB is ample here.
globalThis.ORT_WASM_MAX_PAGES = Math.round(+(new URL(self.location.href).searchParams.get('mem') || 1024) * 16);
const ort = await import(EP === 'webgpu' ? './vendor/ort/ort.all.batch.mjs' : './vendor/ort/ort.all.min.mjs');
// model_gpu.onnx returns one concatenated tensor [1,Q,94] (a single GPU read-back); split it back into named outputs
const SPLIT = { dets: [0, 4, [4]], labels: [4, 6, [2]], keypoints: [6, 70, [8, 8]], sym: [70, 94, [24]] };
function splitOut(t) {
  const d = t.data, Q = t.dims[1], C = t.dims[2], o = {};
  for (const [k, [a, b, tail]] of Object.entries(SPLIT)) {
    const v = new Float32Array(Q * (b - a)); for (let i = 0; i < Q; i++) v.set(d.subarray(i * C + a, i * C + b), i * (b - a));
    o[k] = { data: v, dims: [1, Q, ...tail] };
  }
  return o;
}

// Dense model (model_fast): the graph returns one flat tensor, the coarse map [C,G,G] (centre heat + everything regressed
// from the centre cell) followed by the fine map [4,2G,2G] (corner heat, sub-cell offset, log precision).  Pick the
// centre peaks, snap each corner to the strongest corner evidence nearby, and lay the rows out like the RF-DETR outputs
// (mirrors fastdet.decode / snap).
let dense = null;
function denseOut(t) {
  const d = t.data, G = dense.grid, C = dense.channels, N = G * G, Q = dense.q, U = dense.unit, Gf = 2 * G, Nf = Gf * Gf, F0 = C * N, cand = [];
  const thr = dense.snapThr ?? 0.3, hthr = Math.log(thr / (1 - thr));
  for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
    const i = y * G + x, h = d[i]; if (h < -4.6) continue;
    let pk = true;
    for (let dy = -1; dy <= 1 && pk; dy++) for (let dx = -1; dx <= 1; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && yy >= 0 && xx < G && yy < G && d[yy * G + xx] > h) { pk = false; break; } }
    if (pk) cand.push(i);
  }
  cand.sort((a, b) => d[b] - d[a]);
  // detected corners: peaks of the fine heat-map with their sub-cell offsets
  const px = [], py = [], ps = [];
  for (let y = 0; y < Gf; y++) for (let x = 0; x < Gf; x++) {
    const i = y * Gf + x, h = d[F0 + i]; if (!(h > hthr)) continue;
    let pk = true;
    for (let dy = -1; dy <= 1 && pk; dy++) for (let dx = -1; dx <= 1; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && yy >= 0 && xx < Gf && yy < Gf && d[F0 + yy * Gf + xx] > h) { pk = false; break; } }
    if (pk) { px.push((x + 0.5 + d[F0 + Nf + i]) / Gf); py.push((y + 0.5 + d[F0 + 2 * Nf + i]) / Gf); ps.push(Math.min(Math.max(d[F0 + 3 * Nf + i], -3), 3)); }
  }
  const dets = new Float32Array(Q * 4), labels = new Float32Array(Q * 2).fill(-20), kps = new Float32Array(Q * 64), sym = new Float32Array(Q * 24);
  const clampExp = (v) => Math.exp(Math.min(Math.max(v, -6), 3)) * U, used = new Uint8Array(px.length);
  for (let q = 0; q < Math.min(Q, cand.length); q++) {
    const i = cand[q], ccx = (i % G + 0.5) / G, ccy = (Math.floor(i / G) + 0.5) / G, v = (c) => d[c * N + i];
    labels[q * 2] = v(0);
    const w = clampExp(v(3)), h = clampExp(v(4)), lArea = Math.log(Gf) + 0.5 * Math.log(Math.max(w * h, 1e-8)), rad = Math.max(0.25 * (w + h) / 2 / 1.6, 1.5 / Gf);
    dets.set([ccx + v(1) / G, ccy + v(2) / G, w, h], q * 4);
    for (let k = 0; k < 8; k++) {
      const o = (q * 8 + k) * 8;
      kps[o] = ccx + v(5 + k * 2) * U; kps[o + 1] = ccy + v(6 + k * 2) * U;
      kps[o + 2] = v(21 + k * 2); kps[o + 3] = v(22 + k * 2); kps[o + 4] = v(37 + k * 3); kps[o + 5] = v(38 + k * 3); kps[o + 6] = v(39 + k * 3);
    }
    // snap corners onto detected corners: greedy one-to-one, closest pair first, within a quarter of the die edge
    const near = []; for (let p = 0; p < px.length; p++) if (Math.abs(px[p] - dets[q * 4]) < w && Math.abs(py[p] - dets[q * 4 + 1]) < h) near.push(p);
    const cx0 = [], cy0 = []; for (let k = 0; k < 8; k++) { cx0.push(kps[(q * 8 + k) * 8]); cy0.push(kps[(q * 8 + k) * 8 + 1]); }
    const doneK = new Uint8Array(8); used.fill(0);
    for (let it = 0; it < 8; it++) {
      let bd = rad, bk = -1, bp = -1;
      for (let k = 0; k < 8; k++) { if (doneK[k]) continue; for (const p of near) { if (used[p]) continue; const dd = Math.hypot(cx0[k] - px[p], cy0[k] - py[p]); if (dd <= bd) { bd = dd; bk = k; bp = p; } } }
      if (bk < 0) break;
      doneK[bk] = 1; used[bp] = 1;
      const o = (q * 8 + bk) * 8, ll = ps[bp] + lArea;
      kps[o] = px[bp]; kps[o + 1] = py[bp]; kps[o + 4] = ll; kps[o + 5] = 0; kps[o + 6] = ll; kps[o + 7] = 1;
    }
    for (let k = 0; k < 24; k++) sym[q * 24 + k] = v(61 + k);
  }
  return { dets: { data: dets, dims: [1, Q, 4] }, labels: { data: labels, dims: [1, Q, 2] }, keypoints: { data: kps, dims: [1, Q, 8, 8] }, sym: { data: sym, dims: [1, Q, 24] } };
}

ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.proxy = false;
let MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
let session = null, R = 384, input = null, modelBytes = null, lut = null;

// half-pixel-centre bilinear resize without antialiasing (== torchvision resize(antialias=False),
// RF-DETR's predict()/export convention), fused with /255 and ImageNet normalisation.
function preprocess(rgba, W, H, flipY) {
  if (!lut) { lut = [0, 1, 2].map(c => Float32Array.from({ length: 256 }, (_, v) => (v / 255 - MEAN[c]) / STD[c])); }
  const N = R * R, sx = W / R, sy = H / R;
  if (!input || input.length !== 3 * N) input = new Float32Array(3 * N);
  const x0 = new Int32Array(R), x1 = new Int32Array(R), wx = new Float32Array(R);
  for (let j = 0; j < R; j++) {
    const fx = Math.min(Math.max((j + 0.5) * sx - 0.5, 0), W - 1), i0 = Math.floor(fx);
    x0[j] = i0 * 4; x1[j] = Math.min(i0 + 1, W - 1) * 4; wx[j] = fx - i0;
  }
  for (let i = 0; i < R; i++) {
    const fy = Math.min(Math.max((i + 0.5) * sy - 0.5, 0), H - 1), r0 = Math.floor(fy), r1 = Math.min(r0 + 1, H - 1), wy = fy - r0;
    const o0 = (flipY ? H - 1 - r0 : r0) * W * 4, o1 = (flipY ? H - 1 - r1 : r1) * W * 4;
    for (let j = 0; j < R; j++) {
      const a = o0 + x0[j], b = o0 + x1[j], c = o1 + x0[j], d = o1 + x1[j], u = wx[j];
      for (let ch = 0; ch < 3; ch++) {
        // interpolate normalised values (linear map commutes with the affine normalisation)
        const l = lut[ch];
        const top = l[rgba[a + ch]] * (1 - u) + l[rgba[b + ch]] * u, bot = l[rgba[c + ch]] * (1 - u) + l[rgba[d + ch]] * u;
        input[ch * N + i * R + j] = top * (1 - wy) + bot * wy;
      }
    }
  }
  return input;
}

// ---- per-die tracker (dienet): perspective crops around each tracked die + a recurrent state per track slot
let trk = null;   // { session, N, S, FILL, HID, crops, fv, h }
function virtualCamera(c, edge) {   // minimal rotation taking the ray to the die onto the optical axis; returns [Rm (real-from-virtual, row-major), f_v]
  const d = Math.hypot(c[0], c[1], c[2]), z = [c[0] / d, c[1] / d, c[2] / d], vx = -z[1], vy = z[0], k = 1 / Math.max(1 + z[2], 1e-3);
  // Rm = I + [v]x + [v]x^2 / (1 + c),  v = e_z x z
  const Rm = [1 - k * vy * vy, k * vx * vy, vy, k * vx * vy, 1 - k * vx * vx, -vx, -vy, vx, 1 - k * (vx * vx + vy * vy)];
  return [Rm, trk.FILL * trk.S * d / (Math.sqrt(3) * edge)];
}
function cutCrop(slot, rgba, W, H, flipY, K, Rm, f) {
  if (!lut) { lut = [0, 1, 2].map(c => Float32Array.from({ length: 256 }, (_, v) => (v / 255 - MEAN[c]) / STD[c])); }
  const S = trk.S, N2 = S * S, base = slot * 3 * N2, out = trk.crops, z0 = [lut[0][0], lut[1][0], lut[2][0]];
  const [fx, fy, cx, cy] = K;
  for (let i = 0; i < S; i++) {
    const ry = (i - S / 2) / f;
    for (let j = 0; j < S; j++) {
      const rx = (j - S / 2) / f;
      const X = Rm[0] * rx + Rm[1] * ry + Rm[2], Y = Rm[3] * rx + Rm[4] * ry + Rm[5], Z = Rm[6] * rx + Rm[7] * ry + Rm[8];
      const x = fx * X / Z + cx, y = fy * Y / Z + cy, o = i * S + j;
      const x0 = Math.floor(x), y0 = Math.floor(y);
      if (!(Z > 1e-6) || x0 < -1 || y0 < -1 || x0 >= W || y0 >= H) { for (let ch = 0; ch < 3; ch++) out[base + ch * N2 + o] = z0[ch]; continue; }
      const u = x - x0, v = y - y0;
      for (let ch = 0; ch < 3; ch++) {
        const l = lut[ch]; let acc = 0;
        for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
          const xx = x0 + dx, yy = y0 + dy, w = (dx ? u : 1 - u) * (dy ? v : 1 - v);
          acc += w * ((xx < 0 || yy < 0 || xx >= W || yy >= H) ? l[0] : l[rgba[((flipY ? H - 1 - yy : yy) * W + xx) * 4 + ch]]);   // black outside the frame
        }
        out[base + ch * N2 + o] = acc;
      }
    }
  }
}
async function runTracker(t, rgba, W, H, flipY) {
  const { N, S, HID } = trk, used = [];
  trk.fv.fill(500);
  for (let i = 0; i < N; i++) trk.rp.set([1, 0, 0, 0, 1, 0, 0, 0, 1], i * 9);
  for (const s of t.slots) {
    if (s.reset) trk.h.fill(0, s.slot * HID, (s.slot + 1) * HID);
    const [Rm, f] = virtualCamera(s.prior, t.edge);
    cutCrop(s.slot, rgba, W, H, flipY, t.K, Rm, f); trk.fv[s.slot] = f;
    // previous rotation seen from the crop's virtual camera: Rm^T * priorR (it carries the corner labelling)
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) trk.rp[s.slot * 9 + a * 3 + b] = Rm[a] * s.priorR[b] + Rm[3 + a] * s.priorR[3 + b] + Rm[6 + a] * s.priorR[6 + b];
    used.push({ slot: s.slot, id: s.id, Rm, f });
  }
  const d = await trackerForward(trk.crops, trk.fv, trk.h, trk.rp), C = 50 + HID;
  for (const u of used) { trk.h.set(d.subarray(u.slot * C + 50, (u.slot + 1) * C), u.slot * HID); u.out = Array.from(d.subarray(u.slot * C, u.slot * C + 50)); }
  return used;
}
// One tracker forward pass.  On WebGPU the session is graph-captured with fixed GPU buffers for every input and the
// output: a plain session next to the captured detector session leaks its per-run GPU buffers (~15 MB/s).
async function trackerForward(crops, fv, h, rp) {
  const { N, S, HID, session, gpu } = trk;
  let res;
  if (gpu) {
    gpuDev.queue.writeBuffer(gpu.crops, 0, crops); gpuDev.queue.writeBuffer(gpu.fv, 0, fv); gpuDev.queue.writeBuffer(gpu.h, 0, h); gpuDev.queue.writeBuffer(gpu.rp, 0, rp);
    res = await session.run({ crops: ort.Tensor.fromGpuBuffer(gpu.crops, { dataType: 'float32', dims: [N, 3, S, S] }), f_v: ort.Tensor.fromGpuBuffer(gpu.fv, { dataType: 'float32', dims: [N] }),
                              h: ort.Tensor.fromGpuBuffer(gpu.h, { dataType: 'float32', dims: [N, HID] }), rp: ort.Tensor.fromGpuBuffer(gpu.rp, { dataType: 'float32', dims: [N, 9] }) });
  } else res = await session.run({ crops: new ort.Tensor('float32', crops, [N, 3, S, S]), f_v: new ort.Tensor('float32', fv, [N]), h: new ort.Tensor('float32', h, [N, HID]), rp: new ort.Tensor('float32', rp, [N, 9]) });
  const o = res.out; return o.getData ? await o.getData() : o.data;
}
async function loadTracker(msg) {
  trk = null; if (!msg.tracker) return null;
  const m = msg.tracker, bytes = new Uint8Array(await (await fetch(new URL(m.url, import.meta.url))).arrayBuffer());
  let session = null, gpu = null;
  if (msg.ep === 'webgpu' && gpuDev) {
    try {
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all', enableGraphCapture: true, preferredOutputLocation: 'gpu-buffer' });
      const mk = (n) => gpuDev.createBuffer({ size: Math.ceil(n * 4 / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      gpu = { crops: mk(m.slots * 3 * m.crop * m.crop), fv: mk(m.slots), h: mk(m.slots * m.hidden), rp: mk(m.slots * 9) };
    } catch (e) { session = null; gpu = null; console.warn('tracker: graph capture unavailable', e); }
  }
  if (!session) session = await ort.InferenceSession.create(bytes, { executionProviders: [msg.ep], graphOptimizationLevel: 'all' });
  trk = { session, gpu, N: m.slots, S: m.crop, FILL: m.fill, HID: m.hidden, crops: new Float32Array(m.slots * 3 * m.crop * m.crop), fv: new Float32Array(m.slots).fill(500), h: new Float32Array(m.slots * m.hidden), rp: new Float32Array(m.slots * 9) };
  // self-test against the reference output exported with the model
  let parity = null;
  try {
    const get = async (n) => new Float32Array(await (await fetch(new URL(m.test + n + '.bin', import.meta.url))).arrayBuffer());
    const [c, f, h, rp, ref] = await Promise.all(['crops', 'fv', 'h', 'rp', 'ref'].map(get));
    await trackerForward(c, f, h, rp);                       // first run records the graph
    const d = await trackerForward(c, f, h, rp); parity = 0; for (let i = 0; i < ref.length; i++) parity = Math.max(parity, Math.abs(d[i] - ref[i]));
  } catch (e) { parity = String(e); }
  return parity;
}

let gpuIn = null, gpuDev = null;
async function runModel(data) {
  if (gpuIn) {
    gpuDev.queue.writeBuffer(gpuIn, 0, data);
    const res = await session.run({ [session.inputNames[0]]: ort.Tensor.fromGpuBuffer(gpuIn, { dataType: 'float32', dims: [1, 3, R, R] }) });
    const t = res[session.outputNames[0]], d = await t.getData();   // the single GPU read-back
    return { out: { data: d, dims: t.dims } };
  }
  return session.run({ [session.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, R, R]) });
}

async function load(msg) {
  if (session) { try { await session.release(); } catch (e) { } session = null; }
  dense = msg.dense || null;
  R = msg.resolution; if (msg.mean) MEAN = msg.mean; if (msg.std) STD = msg.std; lut = null;
  // fetched per load and released after session creation: phones run out of memory holding extra copies of a 50 MB model
  modelBytes = new Uint8Array(await (await fetch(new URL(msg.url, import.meta.url))).arrayBuffer());
  ort.env.wasm.numThreads = msg.threads;
  const t0 = performance.now();
  gpuIn = null; let capture = false;
  if (msg.ep === 'webgpu') {
    // Graph capture: record the GPU command list once and replay it each frame (no per-operator JS/WASM work).
    // It needs every node on the GPU (model_gpu.onnx) and GPU-buffer input/output.
    try {
      session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all', enableGraphCapture: true, preferredOutputLocation: 'gpu-buffer' });
      gpuDev = await ort.env.webgpu.device;
      gpuIn = gpuDev.createBuffer({ size: 3 * R * R * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      capture = true;
    } catch (e) { session = null; gpuIn = null; console.warn('graph capture unavailable, using plain WebGPU:', e); }
  }
  if (!session) session = await ort.InferenceSession.create(modelBytes, { executionProviders: [msg.ep], graphOptimizationLevel: 'all' });
  modelBytes = null;
  await runModel(new Float32Array(3 * R * R));   // warm-up
  let trackerParity = null, trackerError = null;
  try { trackerParity = await loadTracker(msg); } catch (e) { trk = null; trackerError = String(e && e.message || e); }
  return { type: 'ready', tracker: !!trk, trackerCapture: !!(trk && trk.gpu), trackerParity, trackerError, ep: msg.ep + (capture ? ' + graph capture' : ''), threads: ort.env.wasm.numThreads, loadMs: performance.now() - t0, inputs: session.inputNames, outputs: session.outputNames,
           isolated: self.crossOriginIsolated };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'dispose') {   // release everything this worker holds, then stop: the page is about to reload or start a new worker
      try { if (trk && trk.session) await trk.session.release(); } catch (e) { }
      try { if (session) await session.release(); } catch (e) { }
      try { if (trk && trk.gpu) for (const k in trk.gpu) trk.gpu[k] && trk.gpu[k].destroy && trk.gpu[k].destroy(); if (gpuIn) gpuIn.destroy(); } catch (e) { }
      try { if (gpuDev) gpuDev.destroy(); } catch (e) { }
      session = null; trk = null; gpuIn = null; gpuDev = null; modelBytes = null;
      self.postMessage({ type: 'disposed' }); self.close(); return;
    }
    if (msg.type === 'load') { self.postMessage(await load(msg)); return; }
    if (msg.type === 'run') {
      const t0 = performance.now();
      const data = preprocess(msg.rgba, msg.W, msg.H, msg.flipY);
      const t1 = performance.now();
      const out = await runModel(data);
      const t2 = performance.now();
      let tracker = null;
      if (trk && msg.trk && msg.trk.slots.length) tracker = await runTracker(msg.trk, msg.rgba, msg.W, msg.H, msg.flipY);
      const t3 = performance.now();
      // every output tensor is returned by name: {data: Float32Array, dims}
      const outputs = {}, transfer = [msg.rgba.buffer];
      if (out.out) { Object.assign(outputs, dense ? denseOut(out.out) : splitOut(out.out)); for (const k in outputs) transfer.push(outputs[k].data.buffer); }
      else for (const name of session.outputNames) { const t = out[name], d = new Float32Array(t.data); outputs[name] = { data: d, dims: t.dims }; transfer.push(d.buffer); }
      self.postMessage({ type: 'result', id: msg.id, preMs: t1 - t0, inferMs: t2 - t1, trackMs: t3 - t2, tracker, outputs, rgba: msg.rgba }, transfer);
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message || err), where: msg.type });
  }
};
for (const e of early) self.onmessage(e);
