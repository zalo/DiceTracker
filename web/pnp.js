// Confidence-weighted PnP: pure functions, no dependencies.
//
// Conventions: OpenCV camera (x right, y down, z forward).  A pose is {R: Float64Array(9) row-major,
// t: [x,y,z]} mapping object -> camera:  Xc = R*Xo + t.   Pixels: u = fx*X/Z + cx, v = fy*Y/Z + cy.
//
// Every observation i carries a 2x2 "whitening" matrix A_i (row-major [a,b,c,d]) such that the
// whitened residual is r_i = A_i * (proj_i - obs_i);  A_i^T A_i is the information (inverse
// covariance) of that keypoint in pixel units, already scaled by its confidence.

export function matMul3(A, B) {
  const C = new Float64Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
  return C;
}
export function transpose3(A) { return new Float64Array([A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]]); }
export function mulVec3(A, v) {
  return [A[0] * v[0] + A[1] * v[1] + A[2] * v[2], A[3] * v[0] + A[4] * v[1] + A[5] * v[2], A[6] * v[0] + A[7] * v[1] + A[8] * v[2]];
}
export function expSO3(w) {
  const th = Math.hypot(w[0], w[1], w[2]);
  const R = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  if (th < 1e-12) return R;
  const k = [w[0] / th, w[1] / th, w[2] / th], s = Math.sin(th), c = 1 - Math.cos(th);
  const K = [0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0];
  const K2 = matMul3(K, K);
  for (let i = 0; i < 9; i++) R[i] += s * K[i] + c * K2[i];
  return R;
}
export function quatToR(x, y, z, w) {
  return new Float64Array([
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]);
}
export function rotAngleDeg(A, B) { // angle of A * B^T
  const tr = A[0] * B[0] + A[1] * B[1] + A[2] * B[2] + A[3] * B[3] + A[4] * B[4] + A[5] * B[5] + A[6] * B[6] + A[7] * B[7] + A[8] * B[8];
  return Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) * 180 / Math.PI;
}

// Deterministic, well-spread set of rotations (super-Fibonacci spiral on S^3).
export function spreadRotations(n) {
  const out = [], phi = Math.SQRT2, psi = 1.533751168755204288118041;
  for (let i = 0; i < n; i++) {
    const s = i + 0.5, r = Math.sqrt(s / n), R = Math.sqrt(1 - s / n);
    const a = 2 * Math.PI * s / phi, b = 2 * Math.PI * s / psi;
    out.push(quatToR(r * Math.sin(a), r * Math.cos(a), R * Math.sin(b), R * Math.cos(b)));
  }
  return out;
}
const START_ROTS = spreadRotations(60);

function solve6(H, g) { // Gaussian elimination with partial pivoting; returns null if singular
  const n = 6, M = new Float64Array(42);
  for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) M[i * 7 + j] = H[i * 6 + j]; M[i * 7 + 6] = g[i]; }
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r * 7 + c]) > Math.abs(M[p * 7 + c])) p = r;
    if (Math.abs(M[p * 7 + c]) < 1e-18) return null;
    if (p !== c) for (let j = 0; j < 7; j++) { const tmp = M[c * 7 + j]; M[c * 7 + j] = M[p * 7 + j]; M[p * 7 + j] = tmp; }
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r * 7 + c] / M[c * 7 + c];
      if (f !== 0) for (let j = c; j < 7; j++) M[r * 7 + j] -= f * M[c * 7 + j];
    }
  }
  const x = new Float64Array(6);
  for (let i = 0; i < n; i++) x[i] = M[i * 7 + 6] / M[i * 7 + i];
  return x;
}

// Robust cost (Huber on the whitened residual norm) + optionally the normal equations.
function accumulate(R, t, pts, obs, A, K, delta, H, g) {
  const [fx, fy, cx, cy] = K;
  let cost = 0;
  if (H) { H.fill(0); g.fill(0); }
  const n = pts.length / 3;
  for (let i = 0; i < n; i++) {
    const a = A[i * 4], b = A[i * 4 + 1], c = A[i * 4 + 2], d = A[i * 4 + 3];
    if (a === 0 && b === 0 && c === 0 && d === 0) continue;
    const X = pts[i * 3], Y = pts[i * 3 + 1], Z = pts[i * 3 + 2];
    const rx = R[0] * X + R[1] * Y + R[2] * Z, ry = R[3] * X + R[4] * Y + R[5] * Z, rz = R[6] * X + R[7] * Y + R[8] * Z;
    const xc = rx + t[0], yc = ry + t[1], zc = rz + t[2];
    if (zc < 1e-4) { cost += 1e6; continue; }
    const iz = 1 / zc, eu = fx * xc * iz + cx - obs[i * 2], ev = fy * yc * iz + cy - obs[i * 2 + 1];
    const r0 = a * eu + b * ev, r1 = c * eu + d * ev;
    const s = Math.hypot(r0, r1);
    let w = 1;
    if (s <= delta) cost += 0.5 * s * s; else { cost += delta * (s - 0.5 * delta); w = delta / s; }
    if (!H) continue;
    // d(u,v)/d(Xc)
    const j00 = fx * iz, j02 = -fx * xc * iz * iz, j11 = fy * iz, j12 = -fy * yc * iz * iz;
    // dXc/d(omega) = -[rX]x ; dXc/dt = I      (left perturbation R <- exp(omega) R)
    // rows of J_uv (2x6)
    const Ju = [j02 * ry, j00 * rz - j02 * rx, -j00 * ry, j00, 0, j02];
    const Jv = [-j11 * rz + j12 * ry, -j12 * rx, j11 * rx, 0, j11, j12];
    for (let p = 0; p < 6; p++) {
      const w0p = a * Ju[p] + b * Jv[p], w1p = c * Ju[p] + d * Jv[p];
      g[p] += w * (w0p * r0 + w1p * r1);
      for (let q = p; q < 6; q++) {
        H[p * 6 + q] += w * (w0p * (a * Ju[q] + b * Jv[q]) + w1p * (c * Ju[q] + d * Jv[q]));
      }
    }
  }
  if (H) for (let p = 0; p < 6; p++) for (let q = 0; q < p; q++) H[p * 6 + q] = H[q * 6 + p];
  return cost;
}

export function refinePose(pose, pts, obs, A, K, iters = 15, delta = 2.5) {
  let R = pose.R, t = pose.t.slice();
  const H = new Float64Array(36), g = new Float64Array(6), Hd = new Float64Array(36);
  let lambda = 1e-3;
  let cost = accumulate(R, t, pts, obs, A, K, delta, H, g);
  for (let it = 0; it < iters; it++) {
    let improved = false;
    for (let tries = 0; tries < 6; tries++) {
      Hd.set(H);
      for (let p = 0; p < 6; p++) Hd[p * 7] += lambda * (H[p * 7] + 1e-9);
      const dx = solve6(Hd, g);
      if (!dx) { lambda *= 10; continue; }
      const R2 = matMul3(expSO3([-dx[0], -dx[1], -dx[2]]), R);
      const t2 = [t[0] - dx[3], t[1] - dx[4], t[2] - dx[5]];
      const c2 = accumulate(R2, t2, pts, obs, A, K, delta, null, null);
      if (c2 < cost) {
        const rel = (cost - c2) / Math.max(cost, 1e-12);
        R = R2; t = t2; cost = c2; lambda = Math.max(lambda * 0.3, 1e-9); improved = true;
        accumulate(R, t, pts, obs, A, K, delta, H, g);
        if (rel < 1e-7) it = iters;
        break;
      }
      lambda *= 8;
    }
    if (!improved) break;
  }
  return { R, t, cost, H };
}

// Translation guess from the detection box: centre ray, depth from apparent size.
export function initTranslation(box, K, objRadius) {
  const [fx, fy, cx, cy] = K;
  const u = (box[0] + box[2]) / 2, v = (box[1] + box[3]) / 2;
  const size = Math.max(box[2] - box[0], box[3] - box[1], 2);
  const z = fx * 1.75 * objRadius / size;
  return [(u - cx) / fx * z, (v - cy) / fy * z, z];
}

/**
 * Solve a confidence-weighted PnP problem.
 * @param pts  Float64Array(3n) object points
 * @param obs  Float64Array(2n) observed pixels
 * @param A    Float64Array(4n) per-point whitening matrices (pixel^-1), zeros to drop a point
 * @param K    [fx, fy, cx, cy]
 * @param opts {box:[x0,y0,x1,y1], radius, prev:{R,t}|null}
 * @returns {R, t, cost, rms, sigmaT, sigmaR, nEff}  (sigmaT metres, sigmaR degrees: 1-sigma from the Gauss-Newton Hessian)
 */
export function solvePnP(pts, obs, A, K, opts = {}) {
  const n = pts.length / 3;
  let radius = opts.radius;
  if (!radius) { radius = 0; for (let i = 0; i < n; i++) radius = Math.max(radius, Math.hypot(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2])); }
  let box = opts.box;
  if (!box) {
    box = [1e9, 1e9, -1e9, -1e9];
    for (let i = 0; i < n; i++) { box[0] = Math.min(box[0], obs[i * 2]); box[2] = Math.max(box[2], obs[i * 2]); box[1] = Math.min(box[1], obs[i * 2 + 1]); box[3] = Math.max(box[3], obs[i * 2 + 1]); }
  }
  const t0 = initTranslation(box, K, radius);
  const cands = [];
  if (opts.prev) cands.push(refinePose(opts.prev, pts, obs, A, K, 6));
  for (const R0 of START_ROTS) cands.push(refinePose({ R: R0, t: t0 }, pts, obs, A, K, 5));
  cands.sort((a, b) => a.cost - b.cost);
  let best = null;
  for (let i = 0; i < Math.min(4, cands.length); i++) {
    const r = refinePose(cands[i], pts, obs, A, K, 25);
    if (!best || r.cost < best.cost) best = r;
  }
  // quality: effective point count, whitened rms, pose covariance from H^-1
  let nEff = 0;
  for (let i = 0; i < n; i++) if (A[i * 4] !== 0 || A[i * 4 + 3] !== 0) nEff++;
  let sigmaT = Infinity, sigmaR = Infinity;
  const cov = [];
  let ok = true;
  for (let k = 0; k < 6 && ok; k++) {
    const e = new Float64Array(6); e[k] = 1;
    const Hc = Float64Array.from(best.H);
    for (let p = 0; p < 6; p++) Hc[p * 7] += 1e-12;
    const col = solve6(Hc, e);
    if (!col) ok = false; else cov.push(col[k]);
  }
  if (ok) {
    sigmaR = Math.sqrt(Math.max(cov[0] + cov[1] + cov[2], 0)) * 180 / Math.PI;
    sigmaT = Math.sqrt(Math.max(cov[3] + cov[4] + cov[5], 0));
  }
  return { R: best.R, t: best.t, cost: best.cost, rms: Math.sqrt(2 * best.cost / Math.max(nEff, 1)), sigmaT, sigmaR, nEff };
}

/**
 * Build whitening matrices from RF-DETR keypoint channels.
 * kp: Float32Array rows of 8 [x,y,findable,visible,logl11,l21,logl22,cls] in normalised coords.
 * Precision Cholesky (training loss): u0 = e^l11*dx + l21*dy ; u1 = e^l22*dy ; maha^2 = (u0^2+u1^2)/area
 * with dx,dy normalised and area = normalised box area.  In pixels: dx = du/W, dy = dv/H.
 */
export function whiteningFromKeypoints(kp, offset, K_c, W, H, boxAreaNorm, opts = {}) {
  const A = new Float64Array(K_c * 4), obs = new Float64Array(K_c * 2), conf = new Float64Array(K_c);
  const sa = 1 / Math.sqrt(Math.max(boxAreaNorm, 1e-8));
  const useCov = opts.useCov !== false, minSigma = opts.minSigmaPx ?? 0.3, fixedSigma = opts.fixedSigmaPx ?? 2.0;
  for (let j = 0; j < K_c; j++) {
    const o = offset + j * 8;
    obs[j * 2] = kp[o] * W; obs[j * 2 + 1] = kp[o + 1] * H;
    const findable = 1 / (1 + Math.exp(-kp[o + 2]));
    conf[j] = findable;
    const sw = Math.sqrt(opts.useFindable === false ? 1 : findable);
    if (useCov) {
      // clamp the precision so a single over-confident point cannot dominate (sigma >= minSigma px)
      const cap = 1 / minSigma;
      let a = Math.exp(Math.min(kp[o + 4], 20)) * sa / W, b = kp[o + 5] * sa / H, d = Math.exp(Math.min(kp[o + 6], 20)) * sa / H;
      const m = Math.max(Math.hypot(a, b), Math.abs(d));
      if (m > cap) { const s = cap / m; a *= s; b *= s; d *= s; }
      A[j * 4] = sw * a; A[j * 4 + 1] = sw * b; A[j * 4 + 2] = 0; A[j * 4 + 3] = sw * d;
    } else {
      A[j * 4] = sw / fixedSigma; A[j * 4 + 3] = sw / fixedSigma;
    }
  }
  return { A, obs, conf };
}

// 2x2 covariance (pixels) from a whitening matrix: Sigma = (A^T A)^-1
export function covFromWhitening(A, j) {
  const a = A[j * 4], b = A[j * 4 + 1], c = A[j * 4 + 2], d = A[j * 4 + 3];
  const i00 = a * a + c * c, i01 = a * b + c * d, i11 = b * b + d * d;
  const det = i00 * i11 - i01 * i01;
  if (det < 1e-18) return null;
  return [i11 / det, -i01 / det, i00 / det];
}

export function project(R, t, pts, K) {
  const n = pts.length / 3, out = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    const X = pts[i * 3], Y = pts[i * 3 + 1], Z = pts[i * 3 + 2];
    const xc = R[0] * X + R[1] * Y + R[2] * Z + t[0], yc = R[3] * X + R[4] * Y + R[5] * Z + t[1], zc = R[6] * X + R[7] * Y + R[8] * Z + t[2];
    out[i * 2] = K[0] * xc / zc + K[2]; out[i * 2 + 1] = K[1] * yc / zc + K[3];
  }
  return out;
}
