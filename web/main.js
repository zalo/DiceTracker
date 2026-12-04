// DiceTracker demo (d6 / pip dice): three.js desk + Rapier dice, tracked by an RF-DETR keypoint model
// (onnxruntime-web) and a confidence-weighted PnP.  World frame: Z up, metres (as in the dataset).
import * as THREE from 'three';
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import RAPIER from './vendor/rapier/rapier.mjs';
import * as PNP from './pnp.js';

let TW = 640, TH = 480;                         // size of the model's source image; follows the viewport shape (see layout())
const TRAY = { hx: 0.095, hy: 0.07 };          // half extents of the rolling area (small: dice stay large in view)
const ENVS = ['wooden_lounge', 'reading_room', 'warm_bar', 'white_studio_02'];
const SURFACES = { american_walnut_veneer: [3.2, 2.1], dark_wood: [3, 2], scuba_suede: [6, 4], brown_leather: [4, 2.7] };
const ACC = '#5fd0a5';
const $ = (id) => document.getElementById(id);
const fetchJson = async (u) => (await fetch(u)).json();
const QS = new URLSearchParams(location.search);
const isPhone = () => Math.min(innerWidth, innerHeight) < 600;
const PHONE0 = isPhone();

// ------------------------------------------------------------------------------- assets
// detector: ./model (RF-DETR keypoint student) or ./model_fast (dense conv head, no transformer decoder); ?det=fast|rfdetr
const DIRS = { rfdetr: './model/', fast: './model_fast/', fastm: './model_fast_m/' };
const [FAST_META, FASTM_META] = await Promise.all(['fast', 'fastm'].map(k => fetchJson(DIRS[k] + 'model.json?' + Date.now()).catch(() => null)));
const DMETA = { fast: FAST_META, fastm: FASTM_META };
let DET = QS.get('det') || (FAST_META && FAST_META.default ? 'fast' : 'rfdetr'); if (!DMETA[DET]) DET = 'rfdetr';
const MDIR = DIRS[DET];
const [SPEC_ALL, MODEL, TRK] = await Promise.all([fetchJson('./assets/dice_spec.json'), DET !== 'rfdetr' ? DMETA[DET] : fetchJson('./model/model.json?' + Date.now()), fetchJson('./model/tracker.json?' + Date.now()).catch(() => null)]);
const D6 = SPEC_ALL.d6;
D6.pts = Float64Array.from(D6.verts.flat());
{
  const edges = new Set();
  for (const f of D6.faces) for (let i = 0; i < f.length; i++) { const a = f[i], b = f[(i + 1) % f.length]; edges.add(a < b ? a + '_' + b : b + '_' + a); }
  D6.edges = [...edges].map(e => e.split('_').map(Number));
  D6.symR = D6.sym_rots.map(m => Float64Array.from(m.flat()));       // S_k (row-major);  S_k v_j = v_perm_k[j]
  D6.symRT = D6.symR.map(PNP.transpose3);
}
const NSYM = D6.symR.length;
await RAPIER.init();
const gltfLoader = new GLTFLoader(), texLoader = new THREE.TextureLoader();
const geomCache = new Map(), atlasCache = new Map();
function dieGeometry(bevel) {
  if (!geomCache.has(bevel)) geomCache.set(bevel, gltfLoader.loadAsync(`./assets/dice/d6_${bevel}.glb`).then(g => {
    let geo = null; g.scene.updateMatrixWorld(true);
    g.scene.traverse(o => { if (o.isMesh && !geo) { geo = o.geometry.clone(); geo.applyMatrix4(o.matrixWorld); } });
    return geo;
  }));
  return geomCache.get(bevel);
}
function atlas(style) {   // RGB: R = ink mask, G = recess height
  if (!atlasCache.has(style)) {
    const t = texLoader.load(`./assets/atlas/d6_${style}.png`);
    t.flipY = false; t.colorSpace = THREE.NoColorSpace; t.anisotropy = 8;
    atlasCache.set(style, t);
  }
  return atlasCache.get(style);
}

// ------------------------------------------------------------------------------- renderer / scene
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color('#1b1e25');
const camera = new THREE.PerspectiveCamera(40, 1, 0.005, 30);
camera.position.set(0.13, -0.27, 0.19);
camera.layers.enable(1);                           // layer 1 = overlays (never rendered into the model's image)
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 0.004); controls.enableDamping = true; controls.minDistance = 0.09; controls.maxDistance = 1.0; controls.maxPolarAngle = Math.PI * 0.46;
controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };

const sun = new THREE.DirectionalLight('#ffffff', 3.2); sun.castShadow = true;
sun.shadow.mapSize.set(PHONE0 ? 1024 : 2048, PHONE0 ? 1024 : 2048); sun.shadow.bias = -0.00015; sun.shadow.normalBias = 0.0004; sun.shadow.radius = 5; sun.shadow.blurSamples = 16;
Object.assign(sun.shadow.camera, { left: -0.25, right: 0.25, top: 0.25, bottom: -0.25, near: 0.2, far: 3 });
sun.shadow.camera.updateProjectionMatrix();
scene.add(sun, sun.target);

// --- image based lighting.  HDRIs are Y-up equirects; rotate them into our Z-up world.
const ENV_EULER = new THREE.Euler(Math.PI / 2, 0, 0);
scene.environmentRotation.copy(ENV_EULER); scene.backgroundRotation.copy(ENV_EULER);
scene.backgroundBlurriness = 0.45; scene.environmentIntensity = 0.75; scene.backgroundIntensity = 0.9;
const ENV_SIGN = +(QS.get('envsign') ?? 1);       // which way the Euler maps env -> world (verified with a mirror ball)
const hdrLoader = new HDRLoader().setDataType(THREE.FloatType), envCache = new Map();
function envToWorld(d) {  // direction in the HDRI's own (Y-up) frame -> world
  const m = new THREE.Matrix4().makeRotationFromEuler(ENV_EULER); if (ENV_SIGN > 0) m.invert();
  return d.clone().applyMatrix4(m);
}
function analyseEnv(tex) {  // luminance-weighted mean direction + colour of the brightest ~1.5% of the upper hemisphere
  const { data, width: W, height: H } = tex.image, lum = [], step = 2;
  for (let r = 0; r < H / 2; r += step) for (let c = 0; c < W; c += step) { const o = (r * W + c) * 4; lum.push(0.2126 * data[o] + 0.7152 * data[o + 1] + 0.0722 * data[o + 2]); }
  const sorted = Float32Array.from(lum).sort(), thr = sorted[Math.floor(sorted.length * 0.985)];
  const dir = new THREE.Vector3(), col = new THREE.Vector3(); let i = 0, wsum = 0;
  for (let r = 0; r < H / 2; r += step) {
    const v = 1 - (r + 0.5) / H, el = (v - 0.5) * Math.PI, ce = Math.cos(el);
    for (let c = 0; c < W; c += step, i++) {
      if (lum[i] < thr) continue;
      const phi = ((c + 0.5) / W - 0.5) * 2 * Math.PI, w = Math.min(lum[i], 500) * ce, o = (r * W + c) * 4;
      dir.x += w * ce * Math.cos(phi); dir.y += w * Math.sin(el); dir.z += w * ce * Math.sin(phi);
      col.x += w * data[o]; col.y += w * data[o + 1]; col.z += w * data[o + 2]; wsum += w;
    }
  }
  dir.normalize(); const m = Math.max(col.x, col.y, col.z, 1e-6);
  return { dirEnv: dir, color: new THREE.Color(col.x / m, col.y / m, col.z / m) };
}
async function setEnv(name) {
  if (!envCache.has(name)) envCache.set(name, hdrLoader.loadAsync(`./env/${name}.hdr`).then(t => { t.mapping = THREE.EquirectangularReflectionMapping; return { tex: t, ...analyseEnv(t) }; }));
  const e = await envCache.get(name);
  scene.environment = e.tex; scene.background = e.tex;
  const d = envToWorld(e.dirEnv); d.z = Math.max(d.z, 0.5); d.normalize();      // keep the key light above the table
  sun.position.copy(d).multiplyScalar(1.2); sun.target.position.set(0, 0, 0); sun.color.copy(e.color).lerp(new THREE.Color(1, 1, 1), 0.35);
  window.__sunDir = d.toArray();
}
for (const n of ENVS) $('env').add(new Option(n.replaceAll('_', ' '), n));
$('env').onchange = () => setEnv($('env').value);
await setEnv(ENVS[0]);

// --- table: scanned PBR sets (diffuse / GL normal / roughness)
const surfMats = new Map();
function surfaceMat(name) {
  if (!surfMats.has(name)) {
    const rep = SURFACES[name], load = (f, srgb) => { const t = texLoader.load(`./pbr/${name}/${f}.jpg`); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(rep[0], rep[1]); t.anisotropy = 16; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t; };
    surfMats.set(name, new THREE.MeshStandardMaterial({ map: load('diff', true), normalMap: load('nor'), roughnessMap: load('rough'), roughness: 1.0, metalness: 0 }));
  }
  return surfMats.get(name);
}
const table = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.0), surfaceMat('american_walnut_veneer'));
table.receiveShadow = true; scene.add(table);
const tableEdge = new THREE.Mesh(new THREE.BoxGeometry(1.5, 1.0, 0.03), new THREE.MeshStandardMaterial({ color: '#3b2415', roughness: 0.6 }));
tableEdge.position.z = -0.0152; scene.add(tableEdge);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshStandardMaterial({ color: '#3a3836', roughness: 0.9 }));
floor.position.z = -0.75; floor.receiveShadow = true; scene.add(floor);
for (const n of Object.keys(SURFACES)) $('surface').add(new Option(n.replaceAll('_', ' '), n));
$('surface').onchange = () => { table.material = surfaceMat($('surface').value); };
const railMat = new THREE.MeshPhysicalMaterial({ color: '#2a1a10', roughness: 0.35, clearcoat: 0.4, clearcoatRoughness: 0.2 });
const RAIL_T = 0.008, RAIL_H = 0.009;
for (const [x, y, sx, sy] of [[0, TRAY.hy + RAIL_T / 2, TRAY.hx * 2 + RAIL_T * 2, RAIL_T], [0, -TRAY.hy - RAIL_T / 2, TRAY.hx * 2 + RAIL_T * 2, RAIL_T],
  [TRAY.hx + RAIL_T / 2, 0, RAIL_T, TRAY.hy * 2], [-TRAY.hx - RAIL_T / 2, 0, RAIL_T, TRAY.hy * 2]]) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, RAIL_H), railMat); m.position.set(x, y, RAIL_H / 2); m.castShadow = m.receiveShadow = true; scene.add(m);
}
if (QS.get('ball')) {   // debug: mirror ball to check that the key light matches the environment
  const b = new THREE.Mesh(new THREE.SphereGeometry(0.02, 48, 24), new THREE.MeshStandardMaterial({ metalness: 1, roughness: 0.02 })); b.position.set(0, 0, 0.02); b.castShadow = true; scene.add(b);
}

// ------------------------------------------------------------------------------- physics
const world = new RAPIER.World({ x: 0, y: 0, z: -9.81 });
const DT = 1 / 240; world.timestep = DT;
try { world.integrationParameters.lengthUnit = 0.02; } catch (e) { /* older rapier */ }
const fixed = (desc, x, y, z) => world.createCollider(desc.setFriction(0.7).setRestitution(0.25), world.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation(x, y, z)));
fixed(RAPIER.ColliderDesc.cuboid(0.75, 0.5, 0.05), 0, 0, -0.05);
const WALL_H = 0.4;
fixed(RAPIER.ColliderDesc.cuboid(TRAY.hx + 0.05, 0.05, WALL_H), 0, TRAY.hy + 0.05, WALL_H);
fixed(RAPIER.ColliderDesc.cuboid(TRAY.hx + 0.05, 0.05, WALL_H), 0, -TRAY.hy - 0.05, WALL_H);
fixed(RAPIER.ColliderDesc.cuboid(0.05, TRAY.hy + 0.05, WALL_H), TRAY.hx + 0.05, 0, WALL_H);
fixed(RAPIER.ColliderDesc.cuboid(0.05, TRAY.hy + 0.05, WALL_H), -TRAY.hx - 0.05, 0, WALL_H);
fixed(RAPIER.ColliderDesc.cuboid(TRAY.hx + 0.1, TRAY.hy + 0.1, 0.02), 0, 0, 2 * WALL_H + 0.02);

// desk props around the tray (Blender GLBs with vertex colours)
const PROPS = [['mug_0', 0.21, 0.15, 2.4], ['books_1', -0.30, 0.17, 0.25], ['pencil_0', 0.02, -0.12, 0.2], ['cards_2', -0.20, -0.10, 0.5],
  ['plant_0', -0.02, 0.30, 0], ['keyboard_0', 0.33, -0.27, -0.2], ['coins_1', 0.14, -0.06, 1], ['notebook_2', -0.40, -0.33, 0.1], ['phone_1', 0.17, 0.04, 0.15]];
for (const [name, x, y, yaw] of PROPS) gltfLoader.load(`./assets/props/${name}.glb`, (g) => {
  g.scene.traverse(o => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.material.roughness = 0.55; o.material.metalness = 0; } });
  g.scene.position.set(x, y, 0.0004); g.scene.rotation.z = yaw; scene.add(g.scene);
});

// ------------------------------------------------------------------------------- dice
const dice = [];
const LOOKS = {
  ivory: () => ({ body: new THREE.Color(Math.random() < 0.5 ? '#f3f0e6' : '#fbfbf8'), ink: new THREE.Color('#0c0c0c') }),
  black: () => ({ body: new THREE.Color('#0d0d0f'), ink: new THREE.Color('#f4f4f2') }),
  red: () => ({ body: new THREE.Color('#b30f16'), ink: new THREE.Color('#fafafa') }),
  colour: () => ({ body: new THREE.Color().setHSL([0.6, 0.33, 0.08, 0.78, 0.5, 0.92][Math.floor(Math.random() * 6)], 0.85, 0.36), ink: new THREE.Color('#fafafa') }),
  casino: () => ({ body: new THREE.Color().setHSL([0.0, 0.33, 0.6, 0.1][Math.floor(Math.random() * 4)], 0.95, 0.45), ink: new THREE.Color('#ffffff'), clear: true }),
};
function pickLook() {
  const l = $('look').value; if (l !== 'mixed') return LOOKS[l]();
  const r = Math.random(); return LOOKS[r < 0.42 ? 'ivory' : r < 0.57 ? 'black' : r < 0.72 ? 'red' : r < 0.9 ? 'colour' : 'casino']();
}
const BUMP_CHUNK = THREE.ShaderChunk.bumpmap_pars_fragment.replace(/(texture2D\( bumpMap,[^)]*\))\.x/g, '$1.g');
function dieMaterial(style, look) {
  const m = new THREE.MeshPhysicalMaterial({
    color: look.body, map: atlas(style), bumpMap: atlas(style), bumpScale: -0.0005,
    roughness: look.clear ? 0.06 : 0.16, metalness: 0, clearcoat: look.clear ? 0.2 : 0.7, clearcoatRoughness: 0.06, ior: 1.5,
    transmission: look.clear ? 0.6 : 0, thickness: look.clear ? 0.014 : 0, attenuationColor: look.body, attenuationDistance: look.clear ? 0.006 : Infinity,
  });
  if (look.clear) m.color = new THREE.Color('#ffffff');
  m.userData.uInk = { value: look.ink };
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uInk = m.userData.uInk;
    sh.fragmentShader = sh.fragmentShader
      .replace('uniform float opacity;', 'uniform float opacity;\nuniform vec3 uInk;')
      .replace('#include <bumpmap_pars_fragment>', BUMP_CHUNK)       // recess height lives in the atlas' G channel
      .replace('#include <map_fragment>', 'float inkMask = texture2D( map, vMapUv ).r;\n diffuseColor.rgb = mix( diffuseColor.rgb, uInk, inkMask );')
      .replace('#include <transmission_fragment>', THREE.ShaderChunk.transmission_fragment.replace('material.transmission = transmission;', 'material.transmission = transmission * ( 1.0 - inkMask );'));
  };
  m.customProgramCacheKey = () => 'die-pips';
  return m;
}
const randQuat = () => new THREE.Quaternion(Math.random() - .5, Math.random() - .5, Math.random() - .5, Math.random() - .5).normalize();
const pickBevel = () => { const b = $('bevel').value; return b === 'mix' ? ['crisp', 'soft', 'round'][Math.floor(Math.random() * 3)] : b; };
function wireGeometry() {
  const pos = new Float32Array(D6.edges.length * 6);
  D6.edges.forEach(([a, b], i) => { pos.set(D6.verts[a], i * 6); pos.set(D6.verts[b], i * 6 + 3); });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); return g;
}
const WIRE = wireGeometry();
async function addDie() {
  const bevel = pickBevel(), style = Math.random() < 0.6 ? 'pips' : 'pips_big', look = pickLook();
  const mesh = new THREE.Mesh(await dieGeometry(bevel), dieMaterial(style, look));
  mesh.castShadow = mesh.receiveShadow = true; scene.add(mesh);
  const q = randQuat();
  const body = world.createRigidBody(RAPIER.RigidBodyDesc.dynamic()
    .setTranslation((Math.random() - .5) * TRAY.hx * 1.2, (Math.random() - .5) * TRAY.hy * 1.2, 0.03 + dice.length * 0.022)
    .setRotation({ x: q.x, y: q.y, z: q.z, w: q.w }).setCcdEnabled(true).setLinearDamping(0.05).setAngularDamping(0.12));
  world.createCollider(RAPIER.ColliderDesc.convexHull(Float32Array.from(D6.pts)).setDensity(1300).setFriction(0.55).setRestitution(0.38), body);
  const gt = new THREE.LineSegments(WIRE, new THREE.LineBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.6 }));
  gt.layers.set(1); gt.visible = false; mesh.add(gt);
  const d = { mesh, body, gt, oracleK: Math.floor(Math.random() * NSYM) };
  mesh.userData.die = d; dice.push(d); $('count').value = dice.length; return d;
}
function removeDie() {
  const d = dice.pop(); if (!d) return;
  scene.remove(d.mesh); d.mesh.material.dispose(); world.removeRigidBody(d.body); $('count').value = dice.length;
}
async function rebuildDice() { const n = dice.length; while (dice.length) removeDie(); for (let i = 0; i < n; i++) await addDie(); }
function throwAll() {
  const a = Math.random() * Math.PI * 2, sx = Math.cos(a) * TRAY.hx * 0.6, sy = Math.sin(a) * TRAY.hy * 0.6, n = Math.hypot(sx, sy);
  dice.forEach((d, i) => {
    const q = randQuat();
    d.body.setTranslation({ x: sx + (Math.random() - .5) * 0.03, y: sy + (Math.random() - .5) * 0.03, z: 0.04 + 0.024 * i }, true);
    d.body.setRotation({ x: q.x, y: q.y, z: q.z, w: q.w }, true);
    const sp = 0.25 + Math.random() * 0.5;
    d.body.setLinvel({ x: -sx / n * sp + (Math.random() - .5) * .2, y: -sy / n * sp + (Math.random() - .5) * .2, z: Math.random() * 0.3 }, true);
    d.body.setAngvel({ x: (Math.random() - .5) * 50, y: (Math.random() - .5) * 50, z: (Math.random() - .5) * 50 }, true);
  });
}
$('plus').onclick = () => { if (dice.length < 12) addDie(); }; $('minus').onclick = () => { if (dice.length > 1) removeDie(); };
$('throw').onclick = throwAll; $('recolor').onclick = rebuildDice; $('bevel').onchange = rebuildDice; $('look').onchange = rebuildDice;

// ------------------------------------------------------------------------------- mouse: grab & fling
const ray = new THREE.Raycaster(), ptr = new THREE.Vector2(); let grabbed = null;
const GRAB_Z = 0.04, grabPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -GRAB_Z), grabTarget = new THREE.Vector3();
const setPtr = (e) => { const r = canvas.getBoundingClientRect(); ptr.set((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); };
// One finger / mouse on a die = pick up and fling; anything else goes to OrbitControls (drag = orbit, pinch = zoom).
// This listener runs in the capture phase, before OrbitControls sees the event, so disabling the controls here wins.
const activePtrs = new Set(); let grabId = null;
canvas.addEventListener('pointerdown', (e) => {
  activePtrs.add(e.pointerId);
  if (grabbed || activePtrs.size > 1) return;         // second finger: never start a grab in the middle of a pinch
  setPtr(e); ray.setFromCamera(ptr, camera); ray.layers.set(0);
  const hit = ray.intersectObjects(dice.map(d => d.mesh), false)[0];
  if (hit) { grabbed = hit.object.userData.die; grabId = e.pointerId; controls.enabled = false; try { canvas.setPointerCapture(e.pointerId); } catch (err) { }
    grabbed.body.setAngvel({ x: (Math.random() - .5) * 25, y: (Math.random() - .5) * 25, z: (Math.random() - .5) * 25 }, true); }
}, true);
canvas.addEventListener('pointermove', (e) => { if (grabbed && e.pointerId === grabId) setPtr(e); });
const release = (e) => { activePtrs.delete(e.pointerId); if (grabbed && e.pointerId === grabId) { grabbed = null; grabId = null; controls.enabled = true; } };
for (const ev of ['pointerup', 'pointercancel']) canvas.addEventListener(ev, release, true);
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
function driveGrab() {
  if (!grabbed) return;
  ray.setFromCamera(ptr, camera);
  if (!ray.ray.intersectPlane(grabPlane, grabTarget)) return;
  grabTarget.x = THREE.MathUtils.clamp(grabTarget.x, -TRAY.hx + 0.012, TRAY.hx - 0.012); grabTarget.y = THREE.MathUtils.clamp(grabTarget.y, -TRAY.hy + 0.012, TRAY.hy - 0.012);
  const p = grabbed.body.translation(), v = { x: (grabTarget.x - p.x) * 22, y: (grabTarget.y - p.y) * 22, z: (grabTarget.z - p.z) * 22 };
  const sp = Math.hypot(v.x, v.y, v.z), mx = 1.8; if (sp > mx) { v.x *= mx / sp; v.y *= mx / sp; v.z *= mx / sp; }
  grabbed.body.setLinvel(v, true);
}

// ------------------------------------------------------------------------------- the model's camera = the view camera
// The network sees what the user sees: same pose as the orbit camera, and a centred sub-rectangle of the viewport as
// its field of view.  The rectangle's aspect is chosen so the squash to the square model input matches training
// (4:3, 16:9 and 1:1 source frames): wide landscape -> 16:9, other landscape -> 4:3, portrait -> 1:1.
const trackCam = new THREE.PerspectiveCamera(36, TW / TH, 0.01, 30);
const rtLinear = new THREE.WebGLRenderTarget(TW, TH, { type: THREE.HalfFloatType, samples: 4, depthBuffer: true });
const rtOut = new THREE.WebGLRenderTarget(TW, TH, { type: THREE.UnsignedByteType, depthBuffer: false });
const RECT_HFOV = 46 * Math.PI / 180;          // horizontal field of view of the model's rectangle (training: 38-85 deg)
const rgbaPool = [];                           // read-back buffers of the current source size
const view = { rw: 640, rh: 480, kind: '' };  // the rectangle in CSS pixels
function layout() {
  const W = innerWidth, H = innerHeight, a = W / H;
  const [tw, th] = a >= 16 / 9 ? [640, 360] : a >= 1 ? [640, 480] : [480, 480], ta = tw / th;
  view.rw = a >= ta ? H * ta : W; view.rh = a >= ta ? H : W / ta;
  if (tw !== TW || th !== TH) {                 // new source size: reallocate targets, drop pooled buffers of the old size
    TW = tw; TH = th; rtLinear.setSize(TW, TH); rtOut.setSize(TW, TH); rgbaPool.length = 0;
  }
  // derive both cameras from the rectangle: fov' = 2 atan(tan(fov/2) * rh / H)
  const tanV = Math.tan(RECT_HFOV / 2) / ta;                              // tan of half the rectangle's vertical fov
  trackCam.fov = 2 * Math.atan(tanV) * 180 / Math.PI; trackCam.aspect = ta; trackCam.updateProjectionMatrix();
  camera.fov = 2 * Math.atan(tanV * H / view.rh) * 180 / Math.PI; camera.aspect = a; camera.updateProjectionMatrix();
  const f = (TH / 2) / tanV;                                              // focal length in source pixels
  controls.maxDistance = f * 0.022 / 30;                                  // keep a 16 mm die at least ~30 px wide
  const fr = $('aiFrame').style; fr.width = view.rw + 'px'; fr.height = view.rh + 'px'; fr.left = (W - view.rw) / 2 + 'px'; fr.top = (H - view.rh) / 2 + 'px';
  $('aiFrame').classList.toggle('full', view.rw > W - 2 && view.rh > H - 2);
  $('aiFrameLbl').textContent = `AI view ${TW}×${TH}`;
  const kind = (isPhone() ? 'phone' : 'desk') + (a >= 1 ? '-land' : '-port');
  document.body.classList.toggle('phone', isPhone()); document.body.classList.toggle('land', a >= 1);
  if (kind !== view.kind) { view.kind = kind; defaultPose(); }
}
function defaultPose() {   // frame the tray: dice end up roughly 55-70 px wide in the model's source image
  const portrait = innerHeight > innerWidth, el = (portrait ? 54 : 58) * Math.PI / 180, az = portrait ? Math.PI : -Math.PI / 2;
  const acrossW = (portrait ? 2 * TRAY.hy : 2 * TRAY.hx) + 0.02, depth = ((portrait ? 2 * TRAY.hx : 2 * TRAY.hy) + 0.02) * Math.sin(el);
  const tanV = Math.tan(trackCam.fov * Math.PI / 360), tanH = tanV * trackCam.aspect;
  const dist = Math.max(acrossW / 0.9 / (2 * tanH), depth / 0.84 / (2 * tanV));
  controls.target.set(0, 0, 0.004);
  camera.position.set(dist * Math.cos(el) * Math.cos(az), dist * Math.cos(el) * Math.sin(az), dist * Math.sin(el));
  controls.update();
}
function syncTrackCam() { trackCam.position.copy(camera.position); trackCam.quaternion.copy(camera.quaternion); trackCam.updateMatrixWorld(true); }
// three.js leaves render targets scene-linear and un-tonemapped; apply the same ACES + sRGB the screen gets
const postScene = new THREE.Scene(), postCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const postMat = new THREE.ShaderMaterial({
  uniforms: { tex: { value: rtLinear.texture }, toneMappingExposure: { value: 1 } }, depthTest: false, depthWrite: false, toneMapped: false,
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: `uniform sampler2D tex; varying vec2 vUv;
    #include <tonemapping_pars_fragment>
    void main(){ vec3 c = max(texture2D(tex, vUv).rgb, 0.0); c = ACESFilmicToneMapping(c); gl_FragColor = sRGBTransferOETF(vec4(clamp(c, 0.0, 1.0), 1.0)); }` });
postScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), postMat));
function updateUi() {
  renderer.toneMappingExposure = +$('expo').value;
  $('thrO').value = (+$('thr').value).toFixed(2); $('expoO').value = (+$('expo').value).toFixed(2);
}
for (const id of ['thr', 'expo']) $(id).addEventListener('input', updateUi);
updateUi();
const intrinsics = () => { const f = (TH / 2) / Math.tan(trackCam.fov * Math.PI / 360); return [f, f, TW / 2, TH / 2]; };
const CV_FLIP = new THREE.Matrix4().makeScale(1, -1, -1);   // OpenCV camera (x right, y down, z fwd) <-> three camera (y up, z back)
const worldFromCv = () => new THREE.Matrix4().multiplyMatrices(trackCam.matrixWorld, CV_FLIP);
const rowMajorR = (m) => { const e = m.elements; return new Float64Array([e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]]); };
const mat4FromRt = (R, t) => new THREE.Matrix4().set(R[0], R[1], R[2], t[0], R[3], R[4], R[5], t[1], R[6], R[7], R[8], t[2], 0, 0, 0, 1);

// ------------------------------------------------------------------------------- inference worker
let dtracks = [], nextTid = 1;                 // per-die tracker state (see the tracker section)
let worker = null, workerReady = false, busy = false, frameId = 0, backendInfo = 'loading model…', pending = null, queued = null;
const caps = new Map();
const hc = navigator.hardwareConcurrency || 4;
const threadOpts = [1, 2, 4, 8, 12, 16].filter(t => t <= hc), defThreads = +(QS.get('threads') || threadOpts.filter(t => t <= Math.max(1, Math.min(hc / 2, 8))).pop());
for (const t of threadOpts) $('threads').add(new Option(String(t), String(t), false, t === defThreads));
if (!crossOriginIsolated) $('threads').value = '1';
// The WASM thread pool is fixed at first initialisation, so a backend/thread change needs a fresh worker.
let gpuFellBack = false;
const EP_LABEL = (info) => info.startsWith('webgpu') ? 'GPU (WebGPU)' : info.startsWith('wasm') ? 'CPU' + info.slice(4).replace(' threads', '') + (gpuFellBack ? ' (WebGPU failed)' : '') : info;
// Free the old worker's memory before anything new is allocated.  A reload or model switch on a phone otherwise finds the
// previous WASM heap and WebGPU device still alive and fails with "RangeError: Out of memory".  graceful: let the worker
// release its sessions and destroy its GPU device first (bounded wait); otherwise just terminate (page is going away).
let loadGen = 0, loadTries = 0, isRetry = false;
function disposeWorker(graceful) {
  const w = worker; worker = null; workerReady = false;
  if (!w) return Promise.resolve();
  if (!graceful) { try { w.terminate(); } catch (e) { } return Promise.resolve(); }
  return new Promise((res) => {
    let fin = false; const done = () => { if (fin) return; fin = true; try { w.terminate(); } catch (e) { } res(); };
    w.onmessage = (e) => { if (e.data && e.data.type === 'disposed') done(); };
    try { w.postMessage({ type: 'dispose' }); } catch (e) { done(); }
    setTimeout(done, 1000);
  });
}
addEventListener('pagehide', () => { disposeWorker(false); try { renderer.dispose(); renderer.forceContextLoss(); } catch (e) { } });
addEventListener('pageshow', (e) => { if (e.persisted) location.reload(); });   // never resume from the back/forward cache with a dead worker
async function loadModel() {
  const gen = ++loadGen; if (!isRetry) loadTries = 0; isRetry = false;
  workerReady = false; backendInfo = 'loading model…';
  await disposeWorker(true); if (gen !== loadGen) return;
  workerReady = false; busy = false; pending = null; queued = null; caps.clear(); backendInfo = 'loading model…'; dtracks = [];
  const gpu = $('ep').value === 'webgpu';
  // int8 weights must not run on WebGPU: their integer ops fall back to the CPU (~10 s per inference) and give different detections
  $('mdl').disabled = gpu || DET !== 'rfdetr';
  const modelFile = gpu ? 'model_gpu.onnx' : (DET !== 'rfdetr' ? 'model.onnx' : $('mdl').value);
  worker = new Worker('./infer-worker.js?ep=' + $('ep').value + (QS.get('mem') ? '&mem=' + (+QS.get('mem') || 1024) : ''), { type: 'module' });
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'ready') { workerReady = true; busy = false; backendInfo = `${m.ep}${m.ep === 'wasm' ? ' ×' + m.threads + ' threads' : ''}`; window.__ready = m; resetStats(); }
    else if (m.type === 'error') { backendInfo = `error (${m.where}): ${m.message}`; console.error('worker', m, 'try ' + loadTries); busy = false;
      // out of memory at load: memory of a previous page/worker is usually still being reclaimed, so wait and retry before giving up
      if (m.where === 'load' && /out of memory|RangeError/i.test(m.message) && loadTries < 4) { loadTries++; backendInfo = `out of memory, retrying (${loadTries}/4)…`; const g = loadGen; disposeWorker(false); setTimeout(() => { if (g === loadGen) { isRetry = true; loadModel(); } }, 1500 * loadTries); }
      else if (m.where === 'load' && $('ep').value === 'webgpu') { gpuFellBack = true; $('ep').value = 'wasm'; loadModel(); } }
    else if (m.type === 'result') { busy = false; trackerUpdate(m); if (workerReady && $('track').checked && !document.hidden) capture(); onResult(m); }  // tracker poses first (they place the next crops), feed the worker, then solve PnP
  };
  worker.postMessage({ type: 'load', url: MDIR + modelFile + '?' + Date.now(), dense: MODEL.head === 'dense' ? { grid: MODEL.grid, channels: MODEL.channels, unit: MODEL.unit, q: MODEL.num_queries, snapThr: MODEL.snap_thr } : null, resolution: MODEL.resolution, mean: MODEL.mean, std: MODEL.std, ep: $('ep').value, threads: crossOriginIsolated ? +$('threads').value : 1,
    tracker: TRK ? { url: './model/tracker.onnx?' + Date.now(), slots: TRK.slots, crop: TRK.crop, fill: TRK.fill, hidden: TRK.hidden, test: './model/tracker_test_' } : null });
}
if (QS.get('pose') === 'trk') $('poseSrc').value = 'trk';
$('det').value = DET; if (MODEL.score_thr && !QS.get('thr')) { $('thr').value = MODEL.score_thr; $('thr').dispatchEvent(new Event('input')); } for (const o of $('det').options) if (o.value !== 'rfdetr' && !DMETA[o.value]) o.disabled = true;
$('det').onchange = async () => { const u = new URL(location.href); u.searchParams.set('det', $('det').value); loadGen++; backendInfo = 'switching model…'; await disposeWorker(true); location.href = u.href; };
$('poseSrc').onchange = () => { resetStats(); };
$('ep').onchange = () => { gpuFellBack = false; loadModel(); }; $('threads').onchange = loadModel; $('mdl').onchange = loadModel;
// GPU by default when WebGPU is really available (an adapter can be obtained), otherwise CPU; ?ep=wasm|webgpu overrides
async function pickBackend() {
  if (QS.get('ep')) return QS.get('ep') === 'webgpu' ? 'webgpu' : 'wasm';
  try { if (navigator.gpu && await navigator.gpu.requestAdapter()) return 'webgpu'; } catch (e) { }
  return 'wasm';
}
$('ep').value = await pickBackend();
loadModel();

const recycle = (buf) => { if (buf && buf.byteLength === TW * TH * 4 && rgbaPool.length < 4) rgbaPool.push(buf); };   // old-size buffers are simply dropped
function capture() { const g = queued || grab(); queued = null; send(g); }
function send(g) { if (!worker) return; caps.set(g.cap.id, g.cap); pending = g.cap; busy = true; worker.postMessage({ type: 'run', id: g.cap.id, rgba: g.buf, W: g.cap.W, H: g.cap.H, flipY: true, trk: trackerRequest(g.cap) }, [g.buf.buffer]); }
function grab() {
  const tc0 = performance.now();
  syncTrackCam();
  postMat.uniforms.toneMappingExposure.value = renderer.toneMappingExposure;
  renderer.setRenderTarget(rtLinear); renderer.render(scene, trackCam);
  renderer.setRenderTarget(rtOut); renderer.render(postScene, postCam);
  const buf = rgbaPool.pop() || new Uint8Array(TW * TH * 4);
  renderer.readRenderTargetPixels(rtOut, 0, 0, TW, TH, buf);   // synchronous: ~1-3 ms on an idle GPU
  renderer.setRenderTarget(null);
  const cap = {   // everything the result needs is frozen here, so a resize between grab and result cannot mix sizes
    id: ++frameId, t: performance.now(), W: TW, H: TH, K: intrinsics(), worldFromCv: worldFromCv(),
    gt: dice.map(d => { const p = d.body.translation(), q = d.body.rotation(), v = d.body.linvel(), w = d.body.angvel();
      return { die: d, pos: new THREE.Vector3(p.x, p.y, p.z), quat: new THREE.Quaternion(q.x, q.y, q.z, q.w), speed: Math.hypot(v.x, v.y, v.z), spin: Math.hypot(w.x, w.y, w.z) }; }),
  };
  upd('capture', performance.now() - tc0, 0.15);
  return { cap, buf };
}

// ------------------------------------------------------------------------------- decode + PnP + symmetry + evaluation
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
function topValue(Rw) {  // Rw: row-major world-from-die rotation -> pip count of the face pointing up
  let best = -2, val = 0;
  D6.normals.forEach((n, i) => { const z = Rw[6] * n[0] + Rw[7] * n[1] + Rw[8] * n[2]; if (z > best) { best = z; val = D6.values[i]; } });
  return val;
}
function decode(out, TW, TH) {
  const dets = out.dets, labels = out.labels, kps = out.keypoints, sym = out.sym;
  const Q = dets.dims[1], C1 = labels.dims[2], K = kps.dims[2], KD = kps.dims[3], NS = sym ? sym.dims[2] : 0, thr = +$('thr').value, res = [];
  for (let q = 0; q < Q; q++) {
    const score = sigmoid(labels.data[q * C1]);          // column 0 = d6
    if (score < thr) continue;
    const cx = dets.data[q * 4], cy = dets.data[q * 4 + 1], w = dets.data[q * 4 + 2], h = dets.data[q * 4 + 3];
    const p = new Float64Array(NSYM);
    if (NS === NSYM) { let mx = -1e9; for (let k = 0; k < NS; k++) mx = Math.max(mx, sym.data[q * NS + k]); let s = 0; for (let k = 0; k < NS; k++) { p[k] = Math.exp(sym.data[q * NS + k] - mx); s += p[k]; } for (let k = 0; k < NS; k++) p[k] /= s; }
    else p.fill(1 / NSYM);
    res.push({ q, score, area: w * h, box: [(cx - w / 2) * TW, (cy - h / 2) * TH, (cx + w / 2) * TW, (cy + h / 2) * TH], cx: cx * TW, cy: cy * TH, kpOffset: q * K * KD, K, symP: p });
  }
  res.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of res) {   // drop duplicate queries on the same die
    const sz = Math.max(d.box[2] - d.box[0], d.box[3] - d.box[1]);
    if (!keep.some(k => Math.hypot(k.cx - d.cx, k.cy - d.cy) < 0.35 * sz)) keep.push(d);
  }
  return keep.slice(0, 12);
}
// Debug aid (?oracle=<sigma px>): replace the network output by tensors synthesised from ground truth in the exact
// ONNX layout (random corner labelling k per die + matching one-hot sym), validating decode -> PnP -> symmetry -> eval.
const ORACLE = QS.get('oracle');
function oracleOutputs(cap, sigmaPx) {
  const TW = cap.W, TH = cap.H;
  const Q = MODEL.num_queries, K = 8, K_ = cap.K;
  const dets = new Float32Array(Q * 4), labels = new Float32Array(Q * 2).fill(-8), kps = new Float32Array(Q * K * 8), sym = new Float32Array(Q * NSYM);
  const g = () => Math.sqrt(-2 * Math.log(Math.random() + 1e-12)) * Math.cos(2 * Math.PI * Math.random());
  const cvFromWorld = cap.worldFromCv.clone().invert(); let q = 0;
  for (const gt of cap.gt) {
    if (q >= Q) break;
    const Mc = new THREE.Matrix4().multiplyMatrices(cvFromWorld, new THREE.Matrix4().compose(gt.pos, gt.quat, new THREE.Vector3(1, 1, 1)));
    const k = gt.die.oracleK, R = PNP.matMul3(rowMajorR(Mc), D6.symR[k]), t = [Mc.elements[12], Mc.elements[13], Mc.elements[14]]; if (t[2] < 0.03) continue;
    const pr = PNP.project(R, t, D6.pts, K_);
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let j = 0; j < K; j++) { x0 = Math.min(x0, pr[j * 2]); x1 = Math.max(x1, pr[j * 2]); y0 = Math.min(y0, pr[j * 2 + 1]); y1 = Math.max(y1, pr[j * 2 + 1]); }
    const w = (x1 - x0) / TW, h = (y1 - y0) / TH, sa = 1 / Math.sqrt(w * h);
    dets.set([(x0 + x1) / 2 / TW, (y0 + y1) / 2 / TH, w, h], q * 4); labels[q * 2] = 3; sym[q * NSYM + k] = 9;
    for (let j = 0; j < K; j++) {
      const v = D6.verts[j], hidden = R[6] * v[0] + R[7] * v[1] + R[8] * v[2] > 0.3 * D6.radius, sg = sigmaPx * (hidden ? 4 : 1), o = (q * K + j) * 8;
      kps[o] = (pr[j * 2] + g() * sg) / TW; kps[o + 1] = (pr[j * 2 + 1] + g() * sg) / TH; kps[o + 2] = hidden ? 0 : 4; kps[o + 3] = hidden ? -4 : 4;
      kps[o + 4] = Math.log(TW / (sg * sa)); kps[o + 5] = 0; kps[o + 6] = Math.log(TH / (sg * sa));
    }
    q++;
  }
  return { dets: { data: dets, dims: [1, Q, 4] }, labels: { data: labels, dims: [1, Q, 2] }, keypoints: { data: kps, dims: [1, Q, K, 8] }, sym: { data: sym, dims: [1, Q, NSYM] } };
}

// ------------------------------------------------------------------------------- per-die temporal tracker (dienet)
// Each tracked die owns a slot in the tracker network (a recurrent state lives in the worker).  Every frame the worker cuts
// a perspective crop where the track expects its die, the network returns 8 corners lifted to 3-D, and a rigid fit gives
// the pose.  The detector only starts tracks and restarts lost ones.
const EDGE = Math.hypot(D6.verts[0][0] - D6.verts[1][0], D6.verts[0][1] - D6.verts[1][1], D6.verts[0][2] - D6.verts[1][2]);
const X0 = D6.verts.map(v => v.map(c => c / EDGE));
const trackerOn = () => !!(TRK && window.__ready && window.__ready.tracker && $('poseSrc').value === 'trk');
function trackerRequest(cap) {
  if (!trackerOn()) { dtracks = []; return null; }
  const cvFromWorld = cap.worldFromCv.clone().invert(), slots = [], cw = rot3(cvFromWorld);
  dtracks = dtracks.filter(tr => {
    const p = tr.priorW.clone().applyMatrix4(cvFromWorld);
    if (!(p.z > 0.03) || !Number.isFinite(p.x + p.y + p.z)) return false;           // must stay in front of the camera
    slots.push({ slot: tr.slot, id: tr.id, prior: [p.x, p.y, p.z], priorR: Array.from(PNP.matMul3(cw, tr.priorRw)), reset: tr.fresh }); tr.fresh = false; return true;
  });
  return { K: cap.K, edge: EDGE, slots };
}
const rot3 = (m) => { const e = m.elements; return [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]]; };   // rotation part of a Matrix4, row-major
const rotAngle = (A, B) => { let tr = 0; for (let i = 0; i < 9; i++) tr += A[i] * B[i]; return Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))); };
function procrustes(P) {   // rigid fit R X0 + t ~ P (Newton-Schulz polar factor, as in training); P: 8 x [x,y,z]
  const pc = [0, 0, 0]; for (const p of P) for (let a = 0; a < 3; a++) pc[a] += p[a] / 8;
  let Y = new Float64Array(9), n = 0;
  for (let i = 0; i < 8; i++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) Y[a * 3 + b] += (P[i][a] - pc[a]) * X0[i][b];
  for (let a = 0; a < 9; a++) n += Y[a] * Y[a]; n = Math.max(Math.sqrt(n), 1e-8);
  for (let a = 0; a < 9; a++) Y[a] = Y[a] / n + (a % 4 === 0 ? 1e-6 : 0);
  for (let it = 0; it < 12; it++) { const YYtY = PNP.matMul3(PNP.matMul3(Y, PNP.transpose3(Y)), Y); for (let a = 0; a < 9; a++) Y[a] = 1.5 * Y[a] - 0.5 * YYtY[a]; }
  return { R: Y, t: pc };   // the model cube is centred on its origin
}
function trackerUpdate(m) {
  const cap = caps.get(m.id); if (!cap || !m.tracker) return;
  const S = TRK.crop, zs = Math.sqrt(3) / TRK.fill;
  for (const u of m.tracker) {
    const tr = dtracks.find(t => t.id === u.id); if (!tr) continue;
    const o = u.out, zc = (u.f / S) * zs * Math.exp(Math.min(Math.max(o[24], -2), 2)), P = [];
    for (let i = 0; i < 8; i++) { const z = Math.max(zc + o[i * 3 + 2], 0.25 * zc); P.push([(o[i * 3] - S / 2) / u.f * z, (o[i * 3 + 1] - S / 2) / u.f * z, z]); }
    const fit = procrustes(P), R = PNP.matMul3(u.Rm, fit.R), tv = PNP.mulVec3(u.Rm, fit.t), t = [tv[0] * EDGE, tv[1] * EDGE, tv[2] * EDGE];
    const pres = sigmoid(o[49]);
    if (!(pres >= 0.3) || !(t[2] > 0.02) || !R.every(Number.isFinite)) { tr.dead = true; continue; }     // lost: the detector restarts it
    let mx = -1e9; for (let k = 0; k < NSYM; k++) mx = Math.max(mx, o[25 + k]);
    const p = new Float64Array(NSYM); let sm = 0; for (let k = 0; k < NSYM; k++) { p[k] = Math.exp(o[25 + k] - mx); sm += p[k]; } for (let k = 0; k < NSYM; k++) p[k] /= sm;
    const Pw = new THREE.Vector3(t[0], t[1], t[2]).applyMatrix4(cap.worldFromCv);
    const next = tr.lastW ? Pw.clone().add(Pw.clone().sub(tr.lastW).multiplyScalar(0.5)) : Pw.clone();     // damped constant velocity, as in training
    // hysteresis: a die that has not moved keeps exactly the same crop, so a still scene gives a still pose
    if (tr.age < 3 || next.distanceTo(tr.priorW) > 0.08 * EDGE) tr.priorW = next;
    // the rotation handed back to the network next frame (it carries the corner labelling); same hysteresis
    const Rw = PNP.matMul3(rot3(cap.worldFromCv), R);
    if (tr.age < 3 || rotAngle(Rw, tr.priorRw) > 0.035) tr.priorRw = Rw;
    tr.lastW = Pw; tr.pose = { R, t }; tr.symP = p; tr.pres = pres; tr.capId = cap.id; tr.age++;
  }
  dtracks = dtracks.filter(t => !t.dead);
}
// pair this frame's detections with the tracks; start tracks for unmatched detections, retire stale ones
function trackCentres(cap) {
  const cvFromWorld = cap.worldFromCv.clone().invert(), K = cap.K;
  for (const tr of dtracks) {
    const p = (tr.lastW || tr.priorW).clone().applyMatrix4(cvFromWorld);
    tr.u = K[0] * p.x / p.z + K[2]; tr.v = K[1] * p.y / p.z + K[3]; tr.usedBy = null;
  }
}
function matchTrack(d) {
  const sz = Math.max(d.box[2] - d.box[0], d.box[3] - d.box[1]); let best = null, bd = 0.5 * sz;
  for (const tr of dtracks) { if (tr.usedBy) continue; const dist = Math.hypot(tr.u - d.cx, tr.v - d.cy); if (dist < bd) { bd = dist; best = tr; } }
  if (best) best.usedBy = d;
  return best;
}
function trackHousekeeping(dets, cap) {
  if (!trackerOn()) return;
  for (const tr of dtracks) { tr.miss = tr.usedBy ? 0 : tr.miss + 1; }
  dtracks = dtracks.filter(tr => tr.miss <= 20);
  // two tracks that have converged onto the same die: keep the older
  dtracks = dtracks.filter(a => !dtracks.some(b => b !== a && b.id < a.id && a.lastW && b.lastW && a.lastW.distanceTo(b.lastW) < 0.4 * EDGE));
  const used = new Set(dtracks.map(t => t.slot));
  for (const d of dets) {
    if (d.track || dtracks.length >= TRK.slots) continue;
    let slot = 0; while (used.has(slot)) slot++; used.add(slot);
    const Pw = new THREE.Vector3(d.pnpPose.t[0], d.pnpPose.t[1], d.pnpPose.t[2]).applyMatrix4(cap.worldFromCv);
    dtracks.push({ id: nextTid++, slot, priorW: Pw, priorRw: PNP.matMul3(rot3(cap.worldFromCv), d.pnpPose.R), lastW: null, fresh: true, miss: 0, age: 0, pose: null, symP: null, capId: -1 });
  }
}

let tracks = [];
const ema = {};
const upd = (k, v, a = 0.08) => { if (Number.isFinite(v)) ema[k] = (ema[k] === undefined) ? v : ema[k] * (1 - a) + v * a; };
function resetStats() { for (const k of Object.keys(ema)) delete ema[k]; }
$('resetStats').onclick = resetStats;
let lastResultT = 0, lastView = null;

function onResult(m) {
  const cap = caps.get(m.id); caps.delete(m.id); if (!cap) { recycle(m.rgba); return; }
  const TW = cap.W, TH = cap.H;   // the size this frame was grabbed at (may differ from the current one after a resize)
  if (ORACLE) m.outputs = oracleOutputs(cap, Math.max(+ORACLE || 0.5, 0.05));
  const K = cap.K, t0 = performance.now(), useCov = $('useCov').checked, smooth = $('smooth').checked;
  const dets = decode(m.outputs, TW, TH), Rwc = rowMajorR(cap.worldFromCv);
  const cvFromWorld = cap.worldFromCv.clone().invert();
  const newTracks = [], useTrk = trackerOn();
  if (useTrk) trackCentres(cap);
  for (const d of dets) {
    const { A, obs, conf } = PNP.whiteningFromKeypoints(m.outputs.keypoints.data, d.kpOffset, d.K, TW, TH, d.area, { useCov });
    d.A = A; d.obs = obs; d.conf = conf;
    let tr = null, bd = 45; for (const t of tracks) { if (t.taken) continue; const dist = Math.hypot(t.cx - d.cx, t.cy - d.cy); if (dist < bd) { bd = dist; tr = t; } }
    // (a) geometry: always a valid cube, whatever labelling the network chose
    d.pose = d.pnpPose = PNP.solvePnP(D6.pts, obs, A, K, { box: d.box, radius: D6.radius, prev: tr ? tr.pose : null });
    if (useTrk) {   // the temporal tracker's pose and pip reading replace the per-frame ones once its track has run on this frame
      d.track = matchTrack(d);
      if (d.track && d.track.capId === cap.id && d.track.pose) { d.pose = d.track.pose; d.symP = d.track.symP; d.tracked = true; d.obsEval = PNP.project(d.pose.R, d.pose.t, D6.pts, K); }
    }
    d.worldM = new THREE.Matrix4().multiplyMatrices(cap.worldFromCv, mat4FromRt(d.pose.R, d.pose.t));
    const RwPnp = PNP.matMul3(Rwc, d.pose.R);
    // (b) exact orientation with the most likely symmetry element: R_true = R_pnp * S_k^T
    d.kArg = 0; for (let k = 1; k < NSYM; k++) if (d.symP[k] > d.symP[d.kArg]) d.kArg = k;
    d.Rtrue = PNP.matMul3(d.pose.R, D6.symRT[d.kArg]);
    // (c) top face: marginalise over the symmetry posterior
    const vp = new Float64Array(7);
    for (let k = 0; k < NSYM; k++) if (d.symP[k] > 1e-5) vp[topValue(PNP.matMul3(RwPnp, D6.symRT[k]))] += d.symP[k];
    // light temporal smoothing of that distribution (it lives in label-independent "value" space)
    const moved = tr ? Math.hypot(tr.cx - d.cx, tr.cy - d.cy) : 1e9;
    if (tr && smooth && moved < 3) { for (let v = 1; v <= 6; v++) vp[v] = 0.5 * tr.vp[v] + 0.5 * vp[v]; }
    d.vp = vp; d.value = 1; for (let v = 2; v <= 6; v++) if (vp[v] > vp[d.value]) d.value = v; d.valueP = vp[d.value];
    if (tr) tr.taken = true;
    newTracks.push({ cx: d.cx, cy: d.cy, pose: d.pnpPose, vp, still: tr && moved < 1.5 ? tr.still + 1 : 0, det: d });
    d.still = newTracks[newTracks.length - 1].still;
  }
  tracks = newTracks;
  trackHousekeeping(dets, cap);
  const pnpMs = performance.now() - t0;

  // ---- evaluation against the ground truth captured with this frame
  const gts = [];
  for (const g of cap.gt) {
    const M = new THREE.Matrix4().compose(g.pos, g.quat, new THREE.Vector3(1, 1, 1));
    const Mc = new THREE.Matrix4().multiplyMatrices(cvFromWorld, M), R = rowMajorR(Mc), t = [Mc.elements[12], Mc.elements[13], Mc.elements[14]];
    if (t[2] < 0.03) continue;
    const u = K[0] * t[0] / t[2] + K[2], v = K[1] * t[1] / t[2] + K[3];
    if (u < 0 || u >= TW || v < 0 || v >= TH) continue;
    const kp = PNP.project(R, t, D6.pts, K); let x0 = 1e9, x1 = -1e9; for (let j = 0; j < 8; j++) { x0 = Math.min(x0, kp[j * 2]); x1 = Math.max(x1, kp[j * 2]); }
    gts.push({ ...g, R, t, u, v, wpx: x1 - x0, kp, value: topValue(rowMajorR(M)), rest: g.speed < 0.01 && g.spin < 0.3, det: null });
  }
  const pairs = [];
  dets.forEach((d, i) => gts.forEach((g, j) => { const dist = Math.hypot(d.cx - g.u, d.cy - g.v); if (dist < Math.max(12, 0.6 * g.wpx)) pairs.push([dist, i, j]); }));
  pairs.sort((a, b) => a[0] - b[0]);
  for (const [, i, j] of pairs) { if (dets[i].gt || gts[j].det) continue; dets[i].gt = gts[j]; gts[j].det = dets[i]; }
  let nMatch = 0, valOk = 0, valN = 0, symOk = 0, sT = 0, sR = 0, sRs = 0, sKp = 0, sJ = 0, nJ = 0;
  for (const d of dets) {
    const g = d.gt; if (!g) continue; nMatch++;
    // corner error after the best symmetric alignment; that alignment is also the "true" k for the sym head
    d.eKp = 1e9; d.kBest = 0;
    for (let k = 0; k < NSYM; k++) { const perm = D6.sym_perms[k]; let e = 0; const ob = d.obsEval || d.obs; for (let j = 0; j < 8; j++) e += Math.hypot(ob[j * 2] - g.kp[perm[j] * 2], ob[j * 2 + 1] - g.kp[perm[j] * 2 + 1]); if (e / 8 < d.eKp) { d.eKp = e / 8; d.kBest = k; } }
    d.symOk = d.kArg === d.kBest; if (d.symOk) symOk++;
    d.eT = Math.hypot(d.pose.t[0] - g.t[0], d.pose.t[1] - g.t[1], d.pose.t[2] - g.t[2]) * 1000;
    d.eRs = 180; for (const S of D6.symR) d.eRs = Math.min(d.eRs, PNP.rotAngleDeg(d.pose.R, PNP.matMul3(g.R, S)));   // geometry quality
    d.eR = PNP.rotAngleDeg(d.Rtrue, g.R);                                                                            // exact, with argmax k
    sT += d.eT; sR += d.eR; sRs += d.eRs; sKp += d.eKp;
    {   // jitter: second difference over frames of the position error (world frame), mm
      const e = new THREE.Vector3(d.pose.t[0] - g.t[0], d.pose.t[1] - g.t[1], d.pose.t[2] - g.t[2]).transformDirection(cap.worldFromCv).multiplyScalar(Math.hypot(d.pose.t[0] - g.t[0], d.pose.t[1] - g.t[1], d.pose.t[2] - g.t[2]));
      const hst = g.die.errHist || (g.die.errHist = []);
      if (hst.length === 2 && hst[1].id === cap.id - 1 && hst[0].id === cap.id - 2) { sJ += e.clone().add(hst[0].e).sub(hst[1].e.clone().multiplyScalar(2)).length() * 1000; nJ++; }
      hst.push({ id: cap.id, e }); if (hst.length > 2) hst.shift();
    }
    if (g.rest) { valN++; d.valOk = d.value === g.value; if (d.valOk) valOk++; }
  }
  if (gts.length) upd('recall', nMatch / gts.length);
  if (nJ) upd('jit', sJ / nJ); upd('trk', m.trackMs || 0, 0.15); upd('ntrk', dets.filter(d => d.tracked).length, 0.15);
  upd('fp', dets.length - nMatch);
  if (valN) upd('value', valOk / valN);
  if (nMatch) { upd('sym', symOk / nMatch); upd('eT', sT / nMatch); upd('eR', sR / nMatch); upd('eRs', sRs / nMatch); upd('eKp', sKp / nMatch); }
  const now = performance.now(); if (lastResultT) upd('fps', 1000 / (now - lastResultT), 0.15); lastResultT = now;
  upd('infer', m.inferMs, 0.15); upd('pre', m.preMs, 0.15); upd('pnp', pnpMs, 0.15); upd('latency', now - cap.t, 0.15);
  lastView = { dets, gts, K, rgba: m.rgba, W: TW, H: TH };
  drawPip(lastView); updateWires(dets); renderStats(dets, gts, TW, TH); renderRoll(dets, gts);
  recycle(m.rgba);
}

// ------------------------------------------------------------------------------- overlays
const wirePool = [], labelPool = [], labelsHost = $('labels');
function updateWires(dets) {
  dets.forEach((d, i) => {
    let w = wirePool[i];
    if (!w) { w = new THREE.LineSegments(WIRE, new THREE.LineBasicMaterial({ color: ACC, depthTest: false, transparent: true })); w.layers.set(1); w.matrixAutoUpdate = false; w.renderOrder = 10; scene.add(w); wirePool[i] = w; }
    w.material.opacity = 0.35 + 0.65 * d.score; w.matrix.copy(d.worldM); w.matrixWorldNeedsUpdate = true; w.visible = true; w.userData.det = d;
  });
  for (let i = dets.length; i < wirePool.length; i++) wirePool[i].visible = false;
}
const tmpV = new THREE.Vector3();
function updateLabels() {
  const W = canvas.clientWidth, H = canvas.clientHeight; let n = 0;
  for (const w of wirePool) {
    if (!w.visible) continue; const d = w.userData.det;
    let el = labelPool[n]; if (!el) { el = document.createElement('div'); labelsHost.appendChild(el); labelPool[n] = el; } n++;
    tmpV.setFromMatrixPosition(w.matrix); tmpV.z += D6.radius * 1.2; tmpV.project(camera);
    el.style.display = tmpV.z < 1 ? '' : 'none';
    el.style.left = ((tmpV.x + 1) / 2 * W) + 'px'; el.style.top = ((1 - tmpV.y) / 2 * H - 4) + 'px';
    el.className = 'lbl' + (d.valueP < 0.6 ? ' unsure' : '');
    el.innerHTML = `${d.value}<small>${(d.valueP * 100).toFixed(0)}%</small>`;
  }
  for (let i = n; i < labelPool.length; i++) labelPool[i].style.display = 'none';
}
const pip = $('pipCanvas'), pg = pip.getContext('2d'), tmpC = document.createElement('canvas'), tg = tmpC.getContext('2d');
function drawPip(v) {
  if ($('pip').classList.contains('off')) return;
  const TW = v.W, TH = v.H;
  if (pip.width !== TW || pip.height !== TH) { pip.width = TW; pip.height = TH; }
  if (tmpC.width !== TW || tmpC.height !== TH) { tmpC.width = TW; tmpC.height = TH; }
  tg.putImageData(new ImageData(new Uint8ClampedArray(v.rgba.buffer.slice(0)), TW, TH), 0, 0);
  pg.save(); pg.translate(0, TH); pg.scale(1, -1); pg.drawImage(tmpC, 0, 0); pg.restore();   // GL rows are bottom-up
  const big = $('pip').classList.contains('big') || !isPhone(), showKp = $('showKp').checked && big;
  for (const d of v.dets) {
    const pr = PNP.project(d.pose.R, d.pose.t, D6.pts, v.K), sure = d.valueP >= 0.6;
    pg.strokeStyle = ACC; pg.lineWidth = 2; pg.beginPath();
    for (const [a, b] of D6.edges) { pg.moveTo(pr[a * 2], pr[a * 2 + 1]); pg.lineTo(pr[b * 2], pr[b * 2 + 1]); } pg.stroke();
    if (showKp) for (let k = 0; k < d.K; k++) {
      const x = d.obs[k * 2], y = d.obs[k * 2 + 1], c = d.conf[k], cov = PNP.covFromWhitening(d.A, k);
      if (cov && $('useCov').checked) {
        const tr = cov[0] + cov[2], det = cov[0] * cov[2] - cov[1] * cov[1], disc = Math.sqrt(Math.max(tr * tr / 4 - det, 0));
        const l1 = tr / 2 + disc, l2 = Math.max(tr / 2 - disc, 0), ang = 0.5 * Math.atan2(2 * cov[1], cov[0] - cov[2]);
        pg.strokeStyle = `rgba(255,255,255,${0.3 + 0.5 * c})`; pg.lineWidth = 1; pg.beginPath();
        pg.ellipse(x, y, Math.min(2 * Math.sqrt(l1), 80), Math.min(2 * Math.sqrt(l2), 80), ang, 0, Math.PI * 2); pg.stroke();
      }
      pg.fillStyle = `hsl(${120 * c},90%,55%)`; pg.beginPath(); pg.arc(x, y, 3, 0, Math.PI * 2); pg.fill();
    }
    if (!big) continue;                                        // the small thumbnail only shows boxes
    pg.font = 'bold 20px ui-sans-serif,system-ui'; const txt = `${d.value} · ${(d.valueP * 100).toFixed(0)}%`;
    const tw = pg.measureText(txt).width, bx = Math.max(0, d.box[0]), by = Math.max(24, d.box[1]);
    pg.fillStyle = 'rgba(0,0,0,.7)'; pg.fillRect(bx, by - 24, tw + 10, 23); pg.fillStyle = sure ? '#c8f5e3' : '#8a93a2'; pg.fillText(txt, bx + 5, by - 6);
  }
}
const f1 = (v, d = 1) => v === undefined ? '–' : v.toFixed(d), pct = (v) => v === undefined ? '–' : (v * 100).toFixed(0) + '%';
const cls = (v, good, ok) => v === undefined ? '' : (v <= good ? 'ok' : v <= ok ? 'warn' : 'bad'), clsHi = (v, good, ok) => v === undefined ? '' : (v >= good ? 'ok' : v >= ok ? 'warn' : 'bad');
let selfTestHold = 0;
function renderStats(dets, gts, TW, TH) {
  $('sumline').innerHTML = `recall <b class="${clsHi(ema.recall, .95, .8)}">${pct(ema.recall)}</b> · pips <b class="${clsHi(ema.value, .95, .8)}">${pct(ema.value)}</b> · ${f1(ema.eKp)} px · ${f1(ema.eT)} mm`;
  if (performance.now() < selfTestHold || !$('stats').classList.contains('open')) return;
  let h = `<table>
    <tr><td class="k">backend</td><td class="v" colspan="3">${EP_LABEL(backendInfo)}${crossOriginIsolated ? '' : ' (not isolated)'}${ORACLE ? ' · ORACLE outputs' : ''}</td></tr>
    <tr><td class="k">inference</td><td class="v ${cls(ema.infer, 50, 120)}">${f1(ema.infer)} ms</td><td class="k" colspan="2">grab ${f1(ema.capture)} · pre ${f1(ema.pre)} · pnp ${f1(ema.pnp)} ms</td></tr>
    <tr><td class="k">tracker</td><td class="v">${trackerOn() ? f1(ema.trk) + ' ms' : (TRK ? 'off' : 'n/a')}</td><td class="k" colspan="2">${trackerOn() ? f1(ema.ntrk, 0) + ' dice tracked · step ' + (TRK.iters / 1000).toFixed(0) + 'k' : (window.__ready && window.__ready.trackerError || '')}</td></tr>
    <tr><td class="k">tracking rate</td><td class="v ${clsHi(ema.fps, 20, 10)}">${f1(ema.fps)} fps</td><td class="k" colspan="2">latency ${f1(ema.latency, 0)} ms</td></tr></table>
    <h2>Accuracy vs ground truth (rolling mean)</h2><table>
    <tr><td class="k">detection recall</td><td class="v ${clsHi(ema.recall, .95, .8)}">${pct(ema.recall)}</td><td class="k">false pos / frame</td><td class="v ${cls(ema.fp, .1, .5)}">${f1(ema.fp, 2)}</td></tr>
    <tr><td class="k">corner error*</td><td class="v ${cls(ema.eKp, 2.5, 6)}">${f1(ema.eKp)} px</td><td class="k">translation error</td><td class="v ${cls(ema.eT, 3, 8)}">${f1(ema.eT)} mm</td></tr>
    <tr><td class="k">rotation mod. sym.</td><td class="v ${cls(ema.eRs, 5, 12)}">${f1(ema.eRs)}°</td><td class="k">exact rotation</td><td class="v ${cls(ema.eR, 8, 25)}">${f1(ema.eR)}°</td></tr>
    <tr><td class="k">symmetry head</td><td class="v ${clsHi(ema.sym, .9, .7)}">${pct(ema.sym)}</td><td class="k">top value (at rest)</td><td class="v ${clsHi(ema.value, .95, .8)}">${pct(ema.value)}</td></tr>
    <tr><td class="k">jitter</td><td class="v ${cls(ema.jit, 1.5, 4)}">${f1(ema.jit, 2)} mm</td><td class="k" colspan="2">frame-to-frame wobble of the position error</td></tr></table>
    <h2>Dice in view (${gts.length}) · detections (${dets.length})</h2>
    <table><tr><th>GT</th><th>read</th><th>p</th><th>Δt mm</th><th>sym°</th><th>exact°</th><th>kp px</th><th>k</th><th>px</th></tr>`;
  for (const g of gts) {
    const d = g.det;
    h += `<tr><td>${g.value}${g.rest ? '' : ' ~'}</td>` + (d
      ? `<td class="${d.value === g.value ? 'ok' : (g.rest ? 'bad' : 'dimv')}">${d.value}</td><td class="${d.valueP < 0.6 ? 'dimv' : ''}">${(d.valueP * 100).toFixed(0)}%</td><td>${f1(d.eT)}</td><td>${f1(d.eRs)}</td><td>${f1(d.eR, 0)}</td><td>${f1(d.eKp)}</td><td class="${d.symOk ? 'ok' : 'bad'}">${d.symOk ? '✓' : '✗'}</td>`
      : `<td class="bad" colspan="7" style="text-align:center">missed</td>`) + `<td class="k">${g.wpx.toFixed(0)}</td></tr>`;
  }
  for (const d of dets) if (!d.gt) h += `<tr><td class="warn" colspan="9" style="text-align:center">false positive (${(d.score * 100).toFixed(0)}%)</td></tr>`;
  $('statsBody').innerHTML = h + '</table><div class="sub" style="margin-top:6px">* after best symmetric alignment · ~ die still moving (not scored) · k = symmetry head correct · px = die width in the model source frame (' + TW + '×' + TH + ')</div>';
}
function renderRoll(dets, gts) {
  const el = $('top'), ds = [...dets].sort((a, b) => a.cx - b.cx);
  const settled = ds.length > 0 && ds.every(d => d.still >= 2 && d.valueP >= 0.6);
  el.classList.toggle('rolling', !settled);
  $('rollVals').innerHTML = ds.length ? ds.map(d => d.valueP >= 0.6 ? d.value : '?').join('<span>·</span>') + (settled ? `<span>=</span>${ds.reduce((s, d) => s + d.value, 0)}` : '') : '–';
  const gs = [...gts].sort((a, b) => a.u - b.u), rest = gs.length > 0 && gs.every(g => g.rest);
  if (!rest) { $('rollGt').textContent = 'rolling…'; return; }
  const ok = settled && ds.length === gs.length && ds.map(d => d.value).sort().join() === gs.map(g => g.value).sort().join();
  $('rollGt').innerHTML = `truth: ${gs.map(g => g.value).join(' · ')} = ${gs.reduce((s, g) => s + g.value, 0)} ${settled ? (ok ? '<span class="ok">✓</span>' : '<span class="bad">✗</span>') : ''}`;
}

// ------------------------------------------------------------------------------- PnP self-test (convention chain)
// Projects die corners with three.js' own camera maths, adds pixel noise, solves, and compares the recovered
// world pose with the truth: checks intrinsics, CV<->three flip, the solver and the symmetry composition at once.
window.pnpSelfTest = (n = 200, noisePx = 0.3) => {
  syncTrackCam();
  const K = intrinsics(), wcv = worldFromCv(), Rwc = rowMajorR(wcv), g = () => Math.sqrt(-2 * Math.log(Math.random() + 1e-12)) * Math.cos(2 * Math.PI * Math.random());
  let mt = 0, mr = 0, st = 0, sr = 0, valOk = 0, valN = 0;
  for (let it = 0; it < n; it++) {
    const pos = new THREE.Vector3((Math.random() - .5) * TRAY.hx * 1.6, (Math.random() - .5) * TRAY.hy * 1.6, 0.008 + Math.random() * 0.03), q = randQuat();
    const M = new THREE.Matrix4().compose(pos, q, new THREE.Vector3(1, 1, 1)), k = Math.floor(Math.random() * NSYM), perm = D6.sym_perms[k];
    const obs = new Float64Array(16), A = new Float64Array(32);
    for (let j = 0; j < 8; j++) {   // network-style labelling: slot j holds corner perm_k[j]
      tmpV.set(...D6.verts[perm[j]]).applyMatrix4(M).project(trackCam);
      obs[j * 2] = (tmpV.x + 1) / 2 * TW + g() * noisePx; obs[j * 2 + 1] = (1 - tmpV.y) / 2 * TH + g() * noisePx; A[j * 4] = A[j * 4 + 3] = 1 / Math.max(noisePx, 0.05);
    }
    const r = PNP.solvePnP(D6.pts, obs, A, K, { radius: D6.radius });
    const Rtrue = PNP.matMul3(PNP.matMul3(Rwc, r.R), D6.symRT[k]), Rgt = rowMajorR(M);
    const W = new THREE.Matrix4().multiplyMatrices(wcv, mat4FromRt(r.R, r.t));
    const eT = tmpV.setFromMatrixPosition(W).distanceTo(pos) * 1000, eR = PNP.rotAngleDeg(Rtrue, Rgt);
    mt = Math.max(mt, eT); mr = Math.max(mr, eR); st += eT; sr += eR;
    // only score the pip reading when the truth is unambiguous (top face clearly up)
    let zs = D6.normals.map(nn => Rgt[6] * nn[0] + Rgt[7] * nn[1] + Rgt[8] * nn[2]).sort((a, b) => b - a);
    if (zs[0] - zs[1] > 0.15) { valN++; if (topValue(Rtrue) === topValue(Rgt)) valOk++; }
  }
  const out = { n, noisePx, meanT_mm: +(st / n).toFixed(3), maxT_mm: +mt.toFixed(3), meanR_deg: +(sr / n).toFixed(3), maxR_deg: +mr.toFixed(3), topValueOk: `${valOk}/${valN}` };
  console.table(out); return out;
};
$('selftest').onclick = () => { const v = window.pnpSelfTest(); selfTestHold = performance.now() + 8000; openPanel('stats', true);
  $('statsBody').innerHTML = `<h2 style="border:0;margin-top:0;padding-top:0">PnP self-test</h2><div class="sub">${v.n} random poses × random corner labelling, exact corners + ${v.noisePx} px noise, through the same camera, solver and symmetry maths as the tracker</div>
  <table style="margin-top:6px"><tr><td class="k">translation error</td><td class="v">${v.meanT_mm} mm mean · ${v.maxT_mm} max</td></tr><tr><td class="k">exact rotation error</td><td class="v">${v.meanR_deg}° mean · ${v.maxR_deg}° max</td></tr><tr><td class="k">top value correct</td><td class="v">${v.topValueOk}</td></tr></table>`; };

// ------------------------------------------------------------------------------- main loop
// ---- panels: side panels on desktop (open), bottom sheets on phones (closed by default); PiP cycles small -> big -> hidden
function openPanel(id, on) {
  const el = $(id), other = id === 'stats' ? 'controls' : 'stats';
  el.classList.toggle('open', on ?? !el.classList.contains('open'));
  if (isPhone() && el.classList.contains('open')) $(other).classList.remove('open');           // one sheet at a time on a phone
  $('btnStats').classList.toggle('on', $('stats').classList.contains('open')); $('btnSettings').classList.toggle('on', $('controls').classList.contains('open'));
  document.body.classList.toggle('sheet', $('stats').classList.contains('open') || $('controls').classList.contains('open'));
}
$('btnStats').onclick = () => openPanel('stats'); $('btnSettings').onclick = () => openPanel('controls');
$('sumline').onclick = () => openPanel('stats'); $('sumline').style.cursor = 'pointer';
$('pip').onclick = () => { const c = $('pip').classList; if (c.contains('off')) c.remove('off'); else if (c.contains('big')) { c.remove('big'); c.add('off'); } else c.add('big'); if (lastView && !c.contains('off')) drawPip(lastView); };
$('resetView').onclick = defaultPose;
if (!PHONE0) { openPanel('controls', true); openPanel('stats', true); }
function resize() { renderer.setSize(innerWidth, innerHeight, false); layout(); }
addEventListener('resize', resize); addEventListener('orientationchange', () => setTimeout(resize, 250));
if (window.visualViewport) visualViewport.addEventListener('resize', resize);
resize();
for (let i = 0; i < +(QS.get('n') || 8); i++) await addDie();
let last = performance.now(), acc = 0, frameN = 0;
function frame(now) {
  requestAnimationFrame(frame);
  acc += Math.min((now - last) / 1000, 0.05); last = now;
  while (acc >= DT) { driveGrab(); world.step(); acc -= DT; }
  const showGt = $('showGt').checked;
  for (const d of dice) {
    const p = d.body.translation(), q = d.body.rotation();
    if (p.z < -0.2 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) { d.body.setTranslation({ x: 0, y: 0, z: 0.06 }, true); d.body.setLinvel({ x: 0, y: 0, z: 0 }, true); }
    d.mesh.position.set(p.x, p.y, p.z); d.mesh.quaternion.set(q.x, q.y, q.z, q.w); d.gt.visible = showGt;
  }
  controls.update();
  if (controls.target.z < 0) controls.target.z = 0;                         // never orbit below the table top
  if (camera.position.z < 0.03) camera.position.z = 0.03;
  if ((++frameN & 15) === 0) $('status').innerHTML = workerReady
    ? `<b>${EP_LABEL(backendInfo)}</b> · ${ema.infer === undefined ? '–' : (ema.infer + (ema.trk || 0)).toFixed(0)} ms · <b>${ema.fps === undefined ? '–' : ema.fps.toFixed(0)}</b> fps${ORACLE ? ' · oracle' : ''}`
    : EP_LABEL(backendInfo);
  if (workerReady && !busy && $('track').checked) capture();
  else if (workerReady && busy && !queued && $('track').checked) queued = grab();
  if (!$('track').checked) for (const w of wirePool) w.visible = false;
  const tr0 = performance.now(); renderer.render(scene, camera); upd('render', performance.now() - tr0, 0.1);
  updateLabels();
}
requestAnimationFrame(frame);
window.__demo = { scene, controls, camera, view, defaultPose, get size() { return [TW, TH]; }, dice, ema, throwAll, addDie, removeDie, D6, MODEL, trackCam, get lastView() { return lastView; }, get backendInfo() { return backendInfo; } };

// ------------------------------------------------------------------------------- telemetry
// Every 5 s (and on errors) post a small status record to the demo server so real-device performance and
// failures can be diagnosed: device/browser, backend actually running, timings, accuracy vs ground truth.
// No images, no input events.  Disable with ?telemetry=0.
{
  const sid = Math.random().toString(36).slice(2, 10), t0 = performance.now(); let seq = 0, gpuInfo = null;
  const errs = [];
  const pushErr = (m) => { if (errs.length < 8) errs.push(String(m).slice(0, 300)); };
  addEventListener('error', (e) => pushErr(e.message + ' @' + (e.filename || '').split('/').pop() + ':' + e.lineno));
  addEventListener('unhandledrejection', (e) => pushErr('rejection: ' + (e.reason && e.reason.message || e.reason)));
  const ce = console.error; console.error = (...a) => { pushErr(a.map(x => typeof x === 'object' ? JSON.stringify(x) : String(x)).join(' ')); ce.apply(console, a); };
  (async () => { try { const a = await navigator.gpu?.requestAdapter(); gpuInfo = a ? { vendor: a.info?.vendor, arch: a.info?.architecture, f16: a.features.has('shader-f16') } : 'none'; } catch (e) { gpuInfo = 'error'; } })();
  const r1 = (v) => (typeof v === 'number' && isFinite(v)) ? +v.toFixed(2) : null;
  const send = (kind) => {
    if (QS.get('telemetry') === '0' || location.hostname.endsWith('github.io')) return;   // static hosting has no telemetry sink
    const rec = {
      sid, seq: seq++, kind, up: Math.round((performance.now() - t0) / 1000), ua: navigator.userAgent.slice(0, 160), cores: navigator.hardwareConcurrency,
      view: [innerWidth, innerHeight, devicePixelRatio], src: [TW, TH], isolated: crossOriginIsolated, gpu: gpuInfo, hidden: document.hidden,
      backend: backendInfo, ready: window.__ready ? { ep: window.__ready.ep, loadMs: Math.round(window.__ready.loadMs), threads: window.__ready.threads } : null,
      model: { det: DET, res: MODEL.resolution, q: MODEL.num_queries, iters: MODEL.iters }, dice: dice.length, tracking: $('track').checked,
      tracker: { on: trackerOn(), capture: window.__ready ? window.__ready.trackerCapture : null, parity: window.__ready ? window.__ready.trackerParity : null, err: window.__ready ? window.__ready.trackerError : null, it: TRK ? TRK.iters : null, n: r1(ema.ntrk) },
      ms: { infer: r1(ema.infer), trk: r1(ema.trk), grab: r1(ema.capture), pre: r1(ema.pre), pnp: r1(ema.pnp), render: r1(ema.render), latency: r1(ema.latency) }, fps: r1(ema.fps),
      acc: { recall: r1(ema.recall), fp: r1(ema.fp), top: r1(ema.value), sym: r1(ema.sym), kpPx: r1(ema.eKp), tMm: r1(ema.eT), jit: r1(ema.jit), rotSym: r1(ema.eRs), rot: r1(ema.eR) },
      errs: errs.splice(0),
    };
    try { fetch('./telemetry', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(rec), keepalive: true }).catch(() => { }); } catch (e) { }
  };
  setTimeout(() => send('start'), 1500);
  setInterval(() => { if (!document.hidden) send('tick'); }, 5000);
  addEventListener('pagehide', () => send('end'));
}
