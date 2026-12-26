import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

/* A procedural model of the plant: grid pylon, transformer, electric arc furnace
   and a containerised battery that opens into its parts. Illustrative, not a site survey. */

export const LABELS = ["Inverter, 250 kW", "Battery racks, 500 kWh", "LFP cell module", "Enclosure and cooling"];

export type Frame = { labels: { x: number; y: number; show: number }[] };

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const phase = (p: number, a: number, b: number) => {
  const t = clamp((p - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const v3 = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

/* Camera stops along the scroll: [progress, position, target] */
const SHOTS: [number, THREE.Vector3, THREE.Vector3][] = [
  [0.0, v3(7, 11, 31), v3(-0.6, 2.4, 0)],
  [0.22, v3(6, 7, 17), v3(-0.3, 2.6, -0.5)],
  [0.44, v3(15, 6.5, 17), v3(7.4, 1.6, 2)],
  [0.62, v3(13, 8.5, 18.5), v3(7.7, 2.8, 2)],
  [0.78, v3(9.5, 8.5, 19), v3(7.7, 2.8, 2)],
  [0.92, v3(4, 10, 30), v3(0.2, 2.2, 0)],
  [1.0, v3(2, 10, 30), v3(0.2, 2.2, 0)],
];

function glowTexture(inner: string, outer: string) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  const r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  r.addColorStop(0, inner);
  r.addColorStop(1, outer);
  g.fillStyle = r;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

export function createScene(canvas: HTMLCanvasElement, onFrame: (f: Frame) => void) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14181d);
  scene.fog = new THREE.Fog(0x14181d, 38, 80);
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = pmrem.fromScene(new RoomEnvironment(), 0.04);
  scene.environment = env.texture;
  scene.environmentIntensity = 0.35;
  const camera = new THREE.PerspectiveCamera(32, 1, 0.5, 120);

  scene.add(new THREE.HemisphereLight(0xaebfd4, 0x171a1f, 0.9));
  const moon = new THREE.DirectionalLight(0xdbe6f5, 2.2);
  moon.position.set(-8, 18, 14);
  moon.castShadow = true;
  moon.shadow.mapSize.set(1024, 1024);
  Object.assign(moon.shadow.camera, { left: -18, right: 18, top: 18, bottom: -18, near: 1, far: 60 });
  moon.shadow.bias = -0.0008;
  scene.add(moon);

  const std = (color: number, roughness = 0.6, metalness = 0.5, extra: THREE.MeshStandardMaterialParameters = {}) =>
    new THREE.MeshStandardMaterial({ color, roughness, metalness, ...extra });
  const steel = std(0x59626e, 0.45, 0.8);
  const dark = std(0x2b323b, 0.6, 0.7);
  const paint = std(0xdfe4ea, 0.45, 0.25);
  const concrete = std(0x20262e, 0.95, 0.05);
  const yellow = std(0xd9a01c, 0.5, 0.4);
  const graphite = std(0x16191d, 0.35, 0.6);
  const teal = std(0x17b29f, 0.35, 0.4, { emissive: 0x0a6b5f, emissiveIntensity: 0.7 });
  const molten = std(0xff8a2a, 0.4, 0, { emissive: 0xff5a0a, emissiveIntensity: 2.4 });
  const windowGlow = std(0x3a2a1c, 0.6, 0, { emissive: 0xff8a3a, emissiveIntensity: 0.45 });

  const add = <T extends THREE.Object3D>(o: T, parent: THREE.Object3D = scene) => (parent.add(o), o);
  const mesh = (g: THREE.BufferGeometry, m: THREE.Material, x: number, y: number, z: number, parent?: THREE.Object3D) => {
    const o = new THREE.Mesh(g, m);
    o.position.set(x, y, z);
    o.castShadow = o.receiveShadow = true;
    return add(o, parent);
  };
  const box = (w: number, h: number, d: number, m: THREE.Material, x: number, y: number, z: number, parent?: THREE.Object3D, r = 0) =>
    mesh(r ? new RoundedBoxGeometry(w, h, d, 2, r) : new THREE.BoxGeometry(w, h, d), m, x, y, z, parent);
  const cyl = (rt: number, rb: number, h: number, m: THREE.Material, x: number, y: number, z: number, parent?: THREE.Object3D, seg = 28) =>
    mesh(new THREE.CylinderGeometry(rt, rb, h, seg), m, x, y, z, parent);
  const beam = (a: THREE.Vector3, b: THREE.Vector3, r: number, m: THREE.Material, parent?: THREE.Object3D) => {
    const o = cyl(r, r, a.distanceTo(b), m, 0, 0, 0, parent, 6);
    o.position.copy(a).add(b).multiplyScalar(0.5);
    o.quaternion.setFromUnitVectors(v3(0, 1, 0), b.clone().sub(a).normalize());
    return o;
  };

  /* Ground */
  mesh(new THREE.PlaneGeometry(120, 80).rotateX(-Math.PI / 2), concrete, 0, 0, 0);
  const lines = add(new THREE.GridHelper(80, 40, 0x303945, 0x283039));
  lines.position.y = 0.01;

  /* Melt shop: columns, crane girder, sawtooth roof, lit windows */
  box(13, 4.2, 0.3, dark, -0.5, 2.1, -6.4);
  for (let i = 0; i < 9; i++) box(0.9, 0.55, 0.05, windowGlow, -5.9 + i * 1.36, 3.2, -6.22);
  for (const x of [-7, -3.8, 3.2, 6]) {
    box(0.28, 6, 0.28, steel, x, 3, -3.4);
    beam(v3(x, 6, -3.4), v3(x, 5.6, -6.4), 0.07, steel);
  }
  box(13.4, 0.35, 0.35, yellow, -0.5, 5.6, -3.4);
  box(0.9, 0.45, 0.7, dark, -2.2, 5.25, -3.4);
  beam(v3(-2.2, 5, -3.4), v3(-2.2, 3.9, -3.4), 0.025, steel);
  const tooth = new THREE.Shape([new THREE.Vector2(0, 0), new THREE.Vector2(2.6, 0), new THREE.Vector2(0, 1.2)]);
  const toothGeo = new THREE.ExtrudeGeometry(tooth, { depth: 3, bevelEnabled: false });
  for (let i = 0; i < 5; i++) mesh(toothGeo, dark, -7 + i * 2.6, 6, -6.4);
  for (const x of [-5.6, -4.3]) {
    cyl(0.34, 0.45, 9, steel, x, 4.5, -7.6);
    cyl(0.4, 0.4, 0.25, molten, x, 8.6, -7.6).scale.set(1, 0.3, 1);
  }

  /* Ladle beside the furnace */
  cyl(0.75, 0.55, 1.3, dark, -3.2, 0.65, 0.4);
  cyl(0.68, 0.68, 0.05, molten, -3.2, 1.3, 0.4);

  /* Electric arc furnace */
  const furnace = add(new THREE.Group());
  furnace.position.set(0, 0, -0.6);
  for (const x of [-1.2, 1.2]) box(0.35, 0.9, 2.2, steel, x, 0.45, 0, furnace);
  cyl(1.75, 1.35, 1.6, dark, 0, 1.7, 0, furnace);
  cyl(1.86, 1.86, 0.18, steel, 0, 2.52, 0, furnace);
  cyl(1.8, 1.8, 0.14, steel, 0, 1.55, 0, furnace);
  cyl(1.55, 1.55, 0.06, molten, 0, 2.63, 0, furnace);
  box(1, 0.5, 0.2, molten, 0, 1.75, 1.63, furnace, 0.05);
  box(0.5, 0.22, 0.9, steel, -2, 1.9, 0, furnace);
  const tips: THREE.Vector3[] = [];
  const electrodes = add(new THREE.Group(), furnace);
  for (const [x, z] of [[-0.45, 0.25], [0.45, 0.25], [0, -0.45]]) {
    cyl(0.16, 0.16, 2.4, graphite, x, 4.35, z, electrodes, 16);
    beam(v3(x, 5.1, z), v3(2.7, 5.1, -0.9), 0.09, yellow, electrodes);
    tips.push(v3(x, 3.12, z));
  }
  box(0.45, 5.6, 0.45, yellow, 2.7, 2.8, -0.9, furnace);

  const arcGeo = new THREE.BufferGeometry();
  const ARC_STEPS = 7;
  arcGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(tips.length * ARC_STEPS * 6), 3));
  const arcs = add(new THREE.LineSegments(arcGeo, new THREE.LineBasicMaterial({ color: 0xcfe6ff })), furnace);
  arcs.frustumCulled = false;

  const hot = glowTexture("rgba(255,170,80,0.95)", "rgba(255,90,10,0)");
  const sprite = (tex: THREE.Texture, size: number, x: number, y: number, z: number, parent: THREE.Object3D, additive = true) => {
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthWrite: false, transparent: true, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending }));
    s.position.set(x, y, z);
    s.scale.setScalar(size);
    return add(s, parent);
  };
  const glow = sprite(hot, 5, 0, 2.9, 0, furnace);
  const fireLight = add(new THREE.PointLight(0xff7a22, 30, 22, 1.8), furnace);
  fireLight.position.set(0, 3.6, 0.4);

  const SPARKS = 140;
  const sparkGeo = new THREE.BufferGeometry();
  sparkGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(SPARKS * 3), 3));
  const sparks = add(new THREE.Points(sparkGeo, new THREE.PointsMaterial({ color: 0xffb257, size: 0.09, blending: THREE.AdditiveBlending, transparent: true, depthWrite: false })), furnace);
  sparks.frustumCulled = false;

  const smokeTex = glowTexture("rgba(150,162,178,0.35)", "rgba(150,162,178,0)");
  const smoke = Array.from({ length: 18 }, (_, i) => sprite(smokeTex, 1, i % 2 ? -5.6 : -4.3, 9, -7.6, scene, false));

  /* Grid pylon and transformer */
  const pylon = add(new THREE.Group());
  pylon.position.set(-10.5, 0, -2);
  const leg = (y: number) => 1.1 - y * 0.105;
  for (let y = 0; y < 8; y += 1.6) {
    const a = leg(y);
    const b = leg(y + 1.6);
    for (const [sx, sz] of [[1, 1], [1, -1], [-1, -1], [-1, 1]]) {
      beam(v3(sx * a, y, sz * a), v3(sx * b, y + 1.6, sz * b), 0.045, steel, pylon);
      beam(v3(sx * a, y, sz * a), v3(-sz * b, y + 1.6, sx * b), 0.02, steel, pylon);
    }
  }
  for (const y of [6.6, 7.9]) box(3.4, 0.09, 0.09, steel, 0, y, 0, pylon);
  box(1.8, 1.5, 1.4, dark, -6.3, 0.75, 1.2, undefined, 0.08);
  for (let i = 0; i < 6; i++) box(0.08, 1.2, 0.35, steel, -7 + i * 0.28, 0.75, 2.05);
  for (const x of [-6.8, -6.3, -5.8]) cyl(0.09, 0.14, 0.7, paint, x, 1.85, 1.2, undefined, 10);

  /* Power lines with travelling pulses */
  const dot = new THREE.SphereGeometry(0.13, 10, 10);
  const line = (points: THREE.Vector3[], color: number) => {
    const curve = new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.2);
    mesh(new THREE.TubeGeometry(curve, 60, 0.045, 6), graphite, 0, 0, 0);
    const material = new THREE.MeshBasicMaterial({ color });
    const pulses = Array.from({ length: 9 }, () => add(new THREE.Mesh(dot, material)));
    return { curve, material, pulses, offset: 0, speed: 0 };
  };
  line([v3(-30, 8.4, -4), v3(-20, 6.6, -3), v3(-12.2, 7.9, -2)], 0xffffff).pulses.forEach((p) => (p.visible = false));
  const gridIn = line([v3(-9, 7.9, -2), v3(-7.6, 4, 0), v3(-6.3, 2.2, 1.2)], 0xe9edf2);
  const gridOut = line([v3(-5.4, 0.3, 1.6), v3(-3.6, 0.1, 1.9), v3(-1.8, 0.1, 1.1), v3(-1.2, 1.2, 0.2)], 0xe9edf2);
  const charging = line([v3(-5.6, 0.2, 2), v3(-2, 0.08, 4.6), v3(2.5, 0.08, 4.4), v3(5.4, 0.4, 2.6)], 0x2fe0c8);
  const supply = line([v3(5.4, 0.7, 1.7), v3(3.8, 0.1, 1.4), v3(2.2, 0.1, 0.8), v3(1.4, 1.2, 0)], 0x2fe0c8);

  /* Battery container, built from parts that can separate */
  const bess = add(new THREE.Group());
  bess.position.set(8, 0, 2);
  const parts: { o: THREE.Object3D; home: THREE.Vector3; away: THREE.Vector3; at: number }[] = [];
  const part = (o: THREE.Object3D, dx: number, dy: number, dz: number, at = 0) => {
    parts.push({ o, home: o.position.clone(), away: v3(dx, dy, dz), at });
    return o;
  };
  box(5.4, 0.22, 2.5, dark, 0, 0.11, 0, bess);
  const roof = part(add(new THREE.Group(), bess), 0, 3.5, -0.4);
  box(5.4, 0.16, 2.5, paint, 0, 2.68, 0, roof, 0.05);
  for (const x of [-1.3, 0.3]) {
    box(1.2, 0.32, 1.5, steel, x, 2.93, 0, roof, 0.06);
    cyl(0.42, 0.42, 0.06, graphite, x, 3.11, 0, roof);
  }
  const front = add(new THREE.Group(), bess);
  front.position.set(0, 0.22, 1.2);
  const skin = add(new THREE.Group(), front);
  skin.position.set(0, -0.22, -1.2);
  box(5.3, 2.38, 0.09, paint, 0, 1.41, 1.2, skin, 0.03);
  for (let i = 0; i < 4; i++) {
    box(0.05, 2.2, 0.03, dark, -1.98 + i * 1.32, 1.41, 1.26, skin);
    box(0.06, 0.5, 0.06, steel, -1.55 + i * 1.32, 1.35, 1.29, skin);
  }
  box(5.3, 0.12, 0.03, teal, 0, 2.3, 1.26, skin);
  part(box(5.3, 2.38, 0.09, paint, 0, 1.41, -1.2, bess, 0.03), 0, 0.9, -2.6, 0.05);
  part(box(0.09, 2.38, 2.4, paint, -2.65, 1.41, 0, bess, 0.03), -2.6, 0, 0, 0.1);
  part(box(0.09, 2.38, 2.4, paint, 2.65, 1.41, 0, bess, 0.03), 2.8, 0, 0, 0.1);

  const casing = std(0x8792a1, 0.4, 0.7);
  let cellModule!: THREE.Object3D;
  let rackAnchor!: THREE.Object3D;
  for (let r = 0; r < 4; r++) {
    const rack = part(add(new THREE.Group(), bess), (r - 1.5) * 0.75, 0.35, 0, 0.2);
    rack.position.set(-2.05 + r * 1.02, 0, 0);
    for (const x of [-0.42, 0.42]) box(0.05, 2.2, 0.05, steel, x, 1.33, 0.75, rack);
    for (let m = 0; m < 6; m++) {
      const hero = r === 1 && m === 5;
      const module = part(add(new THREE.Group(), rack), 0, hero ? 1.5 : m * 0.24, hero ? 2.3 : m % 2 ? 0.4 : 0.1, 0.3 + m * 0.03);
      module.position.y = 0.42 + m * 0.36;
      box(0.82, 0.29, 1.5, casing, 0, 0, 0, module, 0.03);
      box(0.6, 0.05, 0.03, teal, 0, 0, 0.77, module);
      for (let c = 0; c < 8; c++) {
        const cx = -0.27 + (c % 4) * 0.18;
        const cz = c < 4 ? -0.35 : 0.35;
        const cell = box(0.15, 0.26, 0.62, teal, cx, 0.03, cz, module, 0.025);
        if (hero) part(cell, cx * 1.4, 0.75, cz * 0.6, 0.55);
      }
      if (hero) cellModule = module;
    }
    if (r === 3) rackAnchor = rack;
  }
  const inverter = part(add(new THREE.Group(), bess), 1.9, 0.5, 1.2, 0.2);
  inverter.position.set(2.1, 0, 0);
  box(0.75, 1.9, 1.7, steel, 0, 1.18, 0, inverter, 0.06);
  box(0.5, 0.3, 0.03, teal, 0, 1.7, 0.87, inverter);
  for (let i = 0; i < 6; i++) box(0.55, 0.05, 0.03, graphite, 0, 0.55 + i * 0.13, 0.87, inverter);

  const MOTES = 220;
  const moteGeo = new THREE.BufferGeometry();
  const seeds = Array.from({ length: MOTES * 3 }, (_, i) => Math.abs(Math.sin(i * 127.1) * 43758.5453) % 1);
  moteGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MOTES * 3), 3));
  const moteMat = new THREE.PointsMaterial({ color: 0x4ff0d8, size: 0.07, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  add(new THREE.Points(moteGeo, moteMat), bess).frustumCulled = false;

  /* State and loop */
  let progress = 0;
  let still = false;
  let visible = true;
  let frame = 0;
  const pos = v3(0, 0, 0);
  const target = v3(0, 0, 0);
  const tmp = v3(0, 0, 0);

  const project = (object: THREE.Object3D, dy: number, show: number) => {
    object.getWorldPosition(tmp);
    tmp.y += dy;
    tmp.project(camera);
    return { x: (tmp.x * 0.5 + 0.5) * canvas.clientWidth, y: (-tmp.y * 0.5 + 0.5) * canvas.clientHeight, show };
  };

  const render = (ms: number) => {
    const t = still ? 2 : ms / 1000;
    const p = progress;
    const spike = phase(p, 0.1, 0.22);
    const open = phase(p, 0.46, 0.64) * (1 - phase(p, 0.79, 0.9));
    const covering = phase(p, 0.86, 0.93);

    /* camera */
    let i = 0;
    while (i < SHOTS.length - 2 && p > SHOTS[i + 1][0]) i++;
    const k = phase(p, SHOTS[i][0], SHOTS[i + 1][0]);
    pos.lerpVectors(SHOTS[i][1], SHOTS[i + 1][1], k);
    target.lerpVectors(SHOTS[i][2], SHOTS[i + 1][2], k);
    const narrow = camera.aspect < 1;
    const wide = 1 - phase(p, 0.08, 0.2) + phase(p, 0.82, 0.92); // shots that show the whole plant
    const fit = narrow ? Math.max(1, (0.95 + wide * 0.5) / camera.aspect) * 0.95 : Math.max(1, 1.7 / camera.aspect) * (1 + wide * 0.14);
    camera.position.copy(pos).sub(target).multiplyScalar(fit).add(target);
    camera.lookAt(target);
    const far = camera.position.distanceTo(target);
    const haze = scene.fog as THREE.Fog;
    haze.near = far + 8;
    haze.far = far + 50;

    /* furnace */
    const flicker = 0.75 + Math.sin(t * 31) * 0.12 + Math.sin(t * 17.3) * 0.13;
    const power = 0.45 + spike * 0.55;
    molten.emissiveIntensity = 1.4 + power * flicker * 1.6;
    fireLight.intensity = 45 * power * flicker;
    glow.scale.setScalar(3.4 + power * flicker * 2.6);
    electrodes.position.y = -spike * 0.12;
    const arc = arcGeo.attributes.position as THREE.BufferAttribute;
    let n = 0;
    tips.forEach((tip, e) => {
      let x = tip.x;
      let y = tip.y - spike * 0.12;
      let z = tip.z;
      for (let s = 1; s <= ARC_STEPS; s++) {
        const j = s === ARC_STEPS ? 0 : 0.14 * power;
        const nx = tip.x + Math.sin(t * 47 + s * 5 + e * 9) * j;
        const ny = tip.y - (s / ARC_STEPS) * 0.45;
        const nz = tip.z + Math.cos(t * 39 + s * 7 + e * 3) * j;
        arc.setXYZ(n++, x, y, z);
        arc.setXYZ(n++, nx, ny, nz);
        [x, y, z] = [nx, ny, nz];
      }
    });
    arc.needsUpdate = true;
    arcs.visible = Math.sin(t * 23) > -0.55;
    const sp = sparkGeo.attributes.position as THREE.BufferAttribute;
    for (let s = 0; s < SPARKS; s++) {
      const life = (t * (0.7 + seeds[s] * 0.8) + seeds[s + SPARKS]) % 1;
      const a = seeds[s + 2 * SPARKS] * Math.PI * 2;
      const reach = (0.4 + seeds[s] * 2.2) * power * life;
      sp.setXYZ(s, Math.cos(a) * reach, 2.7 + life * (2 + seeds[s + SPARKS] * 2) * power - life * life * 2.6, Math.sin(a) * reach);
    }
    sp.needsUpdate = true;
    smoke.forEach((s, idx) => {
      const life = (t * 0.09 + idx / smoke.length) % 1;
      s.position.set((idx % 2 ? -5.6 : -4.3) + life * 2.2, 8.9 + life * 4, -7.6);
      s.scale.setScalar(0.8 + life * 3);
      s.material.opacity = Math.sin(life * Math.PI);
    });

    /* power flow */
    gridIn.material.color.set(0xe9edf2).lerp(new THREE.Color(0xff6b2c), spike * (1 - covering));
    gridOut.material.color.copy(gridIn.material.color);
    const flow = (l: typeof gridIn, speed: number, amount: number) => {
      l.pulses.forEach((dotMesh, idx) => {
        const u = (idx / l.pulses.length + t * speed) % 1;
        l.curve.getPointAt(u, dotMesh.position);
        dotMesh.scale.setScalar(amount);
        dotMesh.visible = amount > 0.02;
      });
    };
    const load = 0.75 + spike * 0.65 - covering * 0.45;
    flow(gridIn, 0.35, load);
    flow(gridOut, 0.35, load);
    flow(charging, 0.22, phase(p, 0.34, 0.4) * (1 - phase(p, 0.46, 0.52)));
    flow(supply, 0.45, covering * 1.3);

    /* battery taking itself apart */
    for (const q of parts) {
      const a = q.at * 0.6;
      const e = phase(open, a, a + 0.64);
      q.o.position.copy(q.home).addScaledVector(q.away, e);
    }
    front.rotation.x = phase(open, 0, 0.5) * Math.PI * 0.53;
    const mp = moteGeo.attributes.position as THREE.BufferAttribute;
    for (let s = 0; s < MOTES; s++) {
      const life = (t * 0.18 + seeds[s]) % 1;
      mp.setXYZ(s, (seeds[s + MOTES] - 0.5) * 8, 0.4 + life * 5.5, (seeds[s + 2 * MOTES] - 0.5) * 5);
    }
    mp.needsUpdate = true;
    moteMat.opacity = open * 0.8;

    scene.updateMatrixWorld();
    camera.updateMatrixWorld();
    renderer.render(scene, camera);
    const show = phase(open, 0.75, 1);
    onFrame({
      labels: [project(inverter, 2.3, show), project(rackAnchor, 0.2, show), project(cellModule, 1.2, show), project(roof, 3.3, show)],
    });
  };

  const loop = (ms: number) => {
    render(ms);
    frame = requestAnimationFrame(loop);
  };
  const run = () => {
    cancelAnimationFrame(frame);
    if (still) frame = requestAnimationFrame(render);
    else if (visible) frame = requestAnimationFrame(loop);
  };

  const resize = () => {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // leave room for the text: subject sits right on desktop, low on phones
    if (w > 860) camera.setViewOffset(w, h, -w * 0.2, -h * 0.03, w, h);
    else camera.setViewOffset(w, h, 0, -h * 0.13, w, h);
    camera.updateProjectionMatrix();
    run();
  };
  const sizes = new ResizeObserver(resize);
  sizes.observe(canvas);
  const sight = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    run();
  });
  sight.observe(canvas);

  return {
    setProgress(p: number) {
      progress = p;
      if (still) run();
    },
    setStill(p: number) {
      still = true;
      progress = p;
      run();
    },
    dispose() {
      cancelAnimationFrame(frame);
      sizes.disconnect();
      sight.disconnect();
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose();
        const material = m.material as (THREE.Material & { map?: THREE.Texture }) | undefined;
        material?.map?.dispose();
        material?.dispose();
      });
      env.dispose();
      pmrem.dispose();
      renderer.dispose();
    },
  };
}
