// One 3D pane per planner, and the (time -> state) replay of a trajectory.
// User frame everywhere (x to the user's right, y away from the user, z up, metres); three.js runs z-up here.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js';
import URDFLoader from 'urdf-loader';

const DEG = Math.PI / 180;
const ARM = ['panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4', 'panda_joint5', 'panda_joint6',
  'panda_joint7', 'panda_finger_joint1'];
export const CARD_BEAT_S = 3.0; // a failing step / refusal / verdict card is held this long (at 1x)

// Camera presets. "user" is the dataset renderer's user camera (ptw/render/camera.py), i.e. the model's own view.
export const CAMERAS = {
  front: { eye: [0, -0.42, 0.88], target: [0, 0.46, 0.08], fov: 45 },
  user: { eye: [0, -0.8, 1.45], target: [0, 0.5, 0], fov: 45 },
  top: { eye: [0, 0.44, 2.1], target: [0, 0.44, 0], fov: 38, up: [0, 1, 0] },
  robot: { eye: [0.05, 1.75, 1.05], target: [0, 0.35, 0.05], fov: 45 },
  orbit: { eye: [1.15, -0.35, 0.95], target: [0, 0.42, 0.1], fov: 45, auto: true },
};

// --- robot --------------------------------------------------------------------------------------------------------
let robotTemplate = null;
export async function loadRobot(base = 'assets/panda') {
  if (robotTemplate) return robotTemplate;
  const manager = new THREE.LoadingManager();
  const allLoaded = new Promise((res) => { manager.onLoad = res; });
  const loader = new URDFLoader(manager);
  loader.packages = { moveit_resources_panda_description: base };
  // ColladaLoader turns Z_UP assets into Y_UP with a root rotation; the URDF expects the file's own (z-up) frame.
  loader.loadMeshCb = (path, mgr, material, done) => {
    new ColladaLoader(mgr).load(path, (dae) => { dae.scene.rotation.set(0, 0, 0); done(dae.scene); },
      null, (err) => done(null, err));
  };
  const robot = await new Promise((res, rej) => loader.load(`${base}/urdf/panda.urdf`, res, null, rej));
  await allLoaded;
  robot.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  robotTemplate = robot;
  return robot;
}

// --- objects ------------------------------------------------------------------------------------------------------
function partMesh(part) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(part.v, 3));
  g.setIndex(part.f);
  const flat = g.toNonIndexed(); // flat shading: boxes and cylinder caps keep crisp edges
  flat.computeVertexNormals();
  const c = new THREE.Color().setRGB(part.rgba[0], part.rgba[1], part.rgba[2], THREE.SRGBColorSpace);
  const m = new THREE.MeshStandardMaterial({ color: c, roughness: 0.65, metalness: 0.0 });
  const mesh = new THREE.Mesh(flat, m);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

export function geomKey(o) { return `${o.category}|${o.size || 'default'}|${o.color || ''}`; }

export function objectGroup(o, geometry) {
  const entry = geometry.entries[geomKey(o)];
  const grp = new THREE.Group();
  grp.name = o.id;
  grp.userData = { id: o.id, height: entry ? entry.height : 0.05 };
  if (entry) for (const p of entry.parts) grp.add(partMesh(p));
  return grp;
}

function setPose(obj, p) {
  obj.position.set(p.x, p.y, p.z || 0);
  obj.rotation.set(0, 0, (p.yaw || 0) * DEG);
  obj.updateMatrix();
}

// --- trajectory sampling ------------------------------------------------------------------------------------------
export function sampleQ(action, t) {
  const ts = action.t, qs = action.q;
  if (t <= ts[0]) return qs[0];
  if (t >= ts[ts.length - 1]) return qs[qs.length - 1];
  let lo = 0, hi = ts.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ts[mid] <= t) lo = mid; else hi = mid; }
  const a = (t - ts[lo]) / (ts[hi] - ts[lo]);
  return qs[lo].map((v, k) => v + (qs[hi][k] - v) * a);
}

// Beats of one planner: what happens at each "step" of the side-by-side timeline.
//   move    an action's MTC motion (passed in the verifier)
//   fail    the first failing step: no motion, the card + the culprit highlighted
//   verdict a closing card (goal missed, impossible task attempted)
//   refuse / noplan   the whole answer is a refusal / not a valid plan
export function beatsOf(side) {
  const tr = side.traj;
  const view = side.plain || {};
  const beats = [];
  if (!side.parse_ok || side.outcome === 'format') return [{ kind: 'noplan', dur: CARD_BEAT_S }];
  if (side.refused) return [{ kind: 'refuse', dur: CARD_BEAT_S }];
  const nMoves = tr ? tr.actions.length : 0;
  (view.steps || []).forEach((st, i) => {
    if (i < nMoves) beats.push({ kind: 'move', step: i, action: i, dur: tr.actions[i].duration });
    else if (i === view.failed_at) beats.push({ kind: 'fail', step: i, dur: CARD_BEAT_S });
  });
  if (view.failed_at == null && view.caption) beats.push({ kind: 'verdict', dur: CARD_BEAT_S });
  return beats;
}

// --- one pane -----------------------------------------------------------------------------------------------------
export class Pane {
  constructor(host, robot, geometry) {
    this.host = host;
    this.geometry = geometry;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xeef1f5);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.02, 20);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.autoRotateSpeed = 1.2;
    this.onCameraChange = null;
    this.controls.addEventListener('change', () => { if (!this._syncing && this.onCameraChange) this.onCameraChange(this); });
    this._lights();
    this._table();
    this.robot = robot.clone(true);
    const base = geometry.robot_base;
    this.robotMount = new THREE.Group();
    this.robotMount.position.set(base.x, base.y, base.z);
    this.robotMount.rotation.set(0, 0, base.yaw * DEG);
    this.robotMount.add(this.robot);
    this.scene.add(this.robotMount);
    this.objects = new Map();
    this.objRoot = new THREE.Group();
    this.scene.add(this.objRoot);
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    this._heldCache = new Map();
    this.highlight = null; // {id, kind: 'culprit'}
    this.outline = []; // [{id, color}]
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    this.setCamera('front');
  }

  _lights() {
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8070, 1.6));
    const d = new THREE.DirectionalLight(0xffffff, 1.6);
    d.position.set(-0.8, -0.6, 2.2);
    d.castShadow = true;
    d.shadow.mapSize.set(2048, 2048);
    Object.assign(d.shadow.camera, { left: -1.2, right: 1.2, top: 1.4, bottom: -0.6, near: 0.5, far: 5 });
    d.shadow.bias = -0.0005;
    d.target.position.set(0, 0.4, 0);
    this.scene.add(d, d.target);
  }

  _table() {
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8),
      new THREE.MeshStandardMaterial({ color: 0xd9dde3, roughness: 1 }));
    floor.position.z = -0.75;
    floor.receiveShadow = true;
    this.scene.add(floor);
    for (const p of this.geometry.table) {
      const m = partMesh(p);
      m.castShadow = false;
      this.scene.add(m);
    }
    const tb = this.geometry.table_bounds;
    // legs, for scale only
    const legMat = new THREE.MeshStandardMaterial({ color: 0x6b5a45, roughness: 0.8 });
    for (const [x, y] of [[tb.x_min + 0.05, tb.y_min + 0.05], [tb.x_max - 0.05, tb.y_min + 0.05],
      [tb.x_min + 0.05, tb.y_max - 0.05], [tb.x_max - 0.05, tb.y_max - 0.05]]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, 0.71), legMat);
      leg.position.set(x, y, -0.04 - 0.355);
      this.scene.add(leg);
    }
  }

  resize() {
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this._fitFov();
  }

  // Keep at least the preset's field of view across the pane's width, so a narrow pane still shows the whole table.
  _fitFov() {
    const base = this._baseFov || 45;
    const a = this.camera.aspect;
    const need = a < 1.05 ? 2 * Math.atan(Math.tan((base * DEG) / 2) * (1.05 / a)) / DEG : base;
    this.camera.fov = Math.min(80, need);
    this.camera.updateProjectionMatrix();
  }

  setCamera(name) {
    const c = CAMERAS[name];
    this.camera.position.set(...c.eye);
    this.camera.up.set(...(c.up || [0, 0, 1]));
    this._baseFov = c.fov;
    this._fitFov();
    this.controls.target.set(...c.target);
    this.controls.autoRotate = !!c.auto;
    this.controls.update();
  }

  copyCameraFrom(other) {
    this._syncing = true;
    this.camera.position.copy(other.camera.position);
    this.camera.up.copy(other.camera.up);
    this._baseFov = other._baseFov;
    this._fitFov();
    this.controls.target.copy(other.controls.target);
    this.controls.autoRotate = other.controls.autoRotate;
    this.controls.update();
    this._syncing = false;
  }

  // Load a case for one planner side: objects of s_0, beats, trajectory.
  load(caseRec, side) {
    this.caseRec = caseRec;
    this.side = side;
    this.traj = side.trajData || null;
    this.beats = beatsOf({ ...side, traj: this.traj });
    this.objRoot.clear();
    this.objects.clear();
    this._heldCache.clear();
    for (const o of [...caseRec.scene.objects, ...caseRec.scene.fixtures]) {
      const g = objectGroup(o, this.geometry);
      g.matrixAutoUpdate = false;
      this.objRoot.add(g);
      this.objects.set(o.id, g);
    }
    this.setScene(0);
    this.setJoints(this.home());
  }

  home() { return this.traj ? this.traj.home : [0, -0.785, 0, -2.356, 0, 1.571, 0.785, 0.04]; }

  sceneAt(k) {
    if (this.traj && this.traj.scenes.length) return this.traj.scenes[Math.min(k, this.traj.scenes.length - 1)];
    const out = {};
    for (const o of [...this.caseRec.scene.objects, ...this.caseRec.scene.fixtures]) out[o.id] = o.pose;
    return out;
  }

  setScene(k) {
    const s = this.sceneAt(k);
    for (const [id, g] of this.objects) if (s[id]) setPose(g, s[id]);
  }

  setJoints(q) {
    for (let k = 0; k < ARM.length; k++) this.robot.setJointValue(ARM[k], q[k]);
  }

  handMatrix() {
    this.scene.updateMatrixWorld(true);
    return this.robot.links.panda_hand.matrixWorld.clone();
  }

  // The held object's pose relative to the hand, fixed at the "-attach" instant (scene s_i, joints q(attach_t)).
  heldOffset(ai) {
    if (this._heldCache.has(ai)) return this._heldCache.get(ai);
    const a = this.traj.actions[ai];
    this.setJoints(sampleQ(a, a.attach_t));
    const obj = this.objects.get(a.object);
    setPose(obj, this.sceneAt(ai)[a.object]);
    const off = this.handMatrix().invert().multiply(obj.matrix);
    this._heldCache.set(ai, off);
    return off;
  }

  // Pure state at (beat index, local time in the beat): joints, object poses, highlights.
  show(bi, t) {
    this.outline = [];
    this.highlight = null;
    const beats = this.beats;
    const done = bi >= beats.length;
    const b = done ? null : beats[bi];
    const movesBefore = beats.slice(0, Math.min(bi, beats.length)).filter((x) => x.kind === 'move').length;
    if (b && b.kind === 'move') {
      const a = this.traj.actions[b.action];
      const tt = Math.min(t, a.duration);
      const held = a.attach_t != null && tt >= a.attach_t && (a.detach_t == null || tt < a.detach_t);
      const placed = a.detach_t != null && tt >= a.detach_t;
      let off = null;
      if (held) off = this.heldOffset(b.action);
      this.setScene(placed ? b.action + 1 : b.action);
      this.setJoints(sampleQ(a, tt));
      if (held) {
        const obj = this.objects.get(a.object);
        obj.matrix.copy(this.handMatrix().multiply(off));
        obj.matrixWorldNeedsUpdate = true; // matrixAutoUpdate is off for scene objects
      }
      const act = (this.side.plan || [])[b.step];
      this.outline.push({ id: a.object, color: 0xffc400 });
      const dest = act && act.destination ? (act.destination.target || act.destination.anchor) : null;
      if (dest) this.outline.push({ id: dest, color: 0x22aa66 });
    } else {
      this.setScene(movesBefore);
      this.setJoints(this.home());
      const view = this.side.plain || {};
      if (b && (b.kind === 'fail' || b.kind === 'verdict') && view.culprit) this.highlight = { id: view.culprit };
      if (b && b.kind === 'fail') {
        const act = (this.side.plan || [])[b.step];
        if (act && act.object && act.object !== view.culprit) this.outline.push({ id: act.object, color: 0xffc400 });
      }
      if (done && view.culprit && this.side.badge && this.side.badge.kind === 'loss') this.highlight = { id: view.culprit };
    }
    this._applyMarks();
  }

  _applyMarks() {
    this.markers.clear();
    for (const { id, color } of this.outline) {
      const g = this.objects.get(id);
      if (!g) continue;
      g.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(g);
      if (box.isEmpty()) continue;
      box.expandByScalar(0.008);
      this.markers.add(new THREE.Box3Helper(box, color));
    }
  }

  render(nowMs) {
    // the culprit pulses red
    for (const [id, g] of this.objects) {
      const on = this.highlight && this.highlight.id === id;
      const k = on ? 0.55 + 0.45 * Math.sin(nowMs / 160) : 0;
      g.traverse((m) => {
        if (m.isMesh) { m.material.emissive.setRGB(k, 0, 0); m.material.emissiveIntensity = on ? 1.0 : 0; }
      });
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

// --- the shared timeline ------------------------------------------------------------------------------------------
// "step" sync: every pane starts beat k together; beat k lasts as long as the slowest pane's beat k.
// "clock" sync: each pane plays its own beats back to back.
export class Timeline {
  constructor(panes, mode = 'step') { this.panes = panes; this.setMode(mode); }

  setMode(mode) {
    this.mode = mode;
    const n = Math.max(0, ...this.panes.map((p) => p.beats.length));
    if (mode === 'step') {
      this.starts = [0];
      for (let k = 0; k < n; k++) {
        const d = Math.max(0, ...this.panes.map((p) => (p.beats[k] ? p.beats[k].dur : 0)));
        this.starts.push(this.starts[k] + d + 0.6);
      }
      this.total = this.starts[n];
    } else {
      this.paneStarts = this.panes.map((p) => {
        const s = [0];
        p.beats.forEach((b, k) => s.push(s[k] + b.dur + 0.6));
        return s;
      });
      this.total = Math.max(0, ...this.paneStarts.map((s) => s[s.length - 1]));
    }
    this.nSteps = n;
  }

  // (beat index, local t) of pane i at global time T
  locate(i, T) {
    const starts = this.mode === 'step' ? this.starts : this.paneStarts[i];
    const n = starts.length - 1;
    for (let k = 0; k < n; k++) if (T < starts[k + 1]) return [k, T - starts[k]];
    return [this.panes[i].beats.length, 0];
  }

  stepAt(T) {
    if (this.mode !== 'step') return null;
    for (let k = 0; k < this.nSteps; k++) if (T < this.starts[k + 1]) return k;
    return this.nSteps;
  }

  apply(T) { this.panes.forEach((p, i) => { const [b, t] = this.locate(i, T); p.show(b, t); p.cursor = [b, t]; }); }
}
