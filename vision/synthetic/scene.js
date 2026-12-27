// A kitchen pass, drawn in 3D, driven by a script of who puts what down and when.
// Everything is made in code: no photos, no downloaded models, no real people.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const random = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

// ---------------------------------------------------------------- textures

function paint(w, h, draw, repeat) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  if (repeat) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(...repeat);
  }
  return t;
}

const wood = (r, base, dark) =>
  paint(512, 512, (g, w, h) => {
    g.fillStyle = base;
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 240; i++) {
      const y = r() * h;
      g.strokeStyle = dark;
      g.globalAlpha = 0.04 + r() * 0.16;
      g.lineWidth = 0.6 + r() * 2.2;
      g.beginPath();
      g.moveTo(0, y);
      g.bezierCurveTo(w * 0.3, y + (r() - 0.5) * 18, w * 0.6, y + (r() - 0.5) * 18, w, y + (r() - 0.5) * 10);
      g.stroke();
    }
  });

const checker = () =>
  paint(256, 256, (g, w) => {
    g.fillStyle = "#f7f3ea";
    g.fillRect(0, 0, w, w);
    const n = 8;
    for (let i = 0; i < n; i++)
      for (let k = 0; k < n; k++) {
        const both = i % 2 && k % 2;
        g.fillStyle = both ? "#c5281f" : i % 2 || k % 2 ? "#e3827a" : "#f7f3ea";
        g.fillRect((i * w) / n, (k * w) / n, w / n, w / n);
      }
  });

const tortilla = (r) =>
  paint(256, 256, (g, w, h) => {
    g.fillStyle = "#ecd3a0";
    g.fillRect(0, 0, w, h);
    for (let i = 0; i < 90; i++) {
      const x = r() * w, y = r() * h, s = 3 + r() * 15;
      const f = g.createRadialGradient(x, y, 0, x, y, s);
      f.addColorStop(0, `rgba(${150 + r() * 40},${88 + r() * 30},36,${0.2 + r() * 0.45})`);
      f.addColorStop(1, "rgba(160,95,40,0)");
      g.fillStyle = f;
      g.fillRect(x - s, y - s, 2 * s, 2 * s);
    }
  });

function brushed(r) {
  const c = document.createElement("canvas");
  c.width = c.height = 1024;
  const g = c.getContext("2d");
  g.fillStyle = "#8a8a8a";
  g.fillRect(0, 0, 1024, 1024);
  for (let i = 0; i < 5200; i++) {
    const v = 90 + r() * 110;
    g.strokeStyle = `rgba(${v},${v},${v},.22)`;
    g.lineWidth = 0.5 + r();
    const y = r() * 1024, x = r() * 1024 - 300;
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(x + 200 + r() * 700, y);
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(2, 1.4);
  t.anisotropy = 8;
  return t;
}

// ---------------------------------------------------------------- food

/** Many small bits as one mesh, coloured per vertex. */
class Bits {
  constructor() {
    this.parts = [];
  }
  add(geometry, color, position, rotation = [0, 0, 0], scale = 1) {
    let g = geometry.index ? geometry.toNonIndexed() : geometry.clone();
    for (const k of Object.keys(g.attributes)) if (k !== "position" && k !== "normal") g.deleteAttribute(k);
    const s = Array.isArray(scale) ? V(...scale) : V(scale, scale, scale);
    g.applyMatrix4(new THREE.Matrix4().compose(position, new THREE.Quaternion().setFromEuler(new THREE.Euler(...rotation)), s));
    const c = new THREE.Color(color), n = g.attributes.position.count, a = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) a.set([c.r, c.g, c.b], i * 3);
    g.setAttribute("color", new THREE.BufferAttribute(a, 3));
    this.parts.push(g);
  }
  mesh(options = {}) {
    const m = new THREE.Mesh(
      mergeGeometries(this.parts),
      new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.62, clearcoat: 0.25, clearcoatRoughness: 0.5, ...options })
    );
    m.castShadow = m.receiveShadow = true;
    return m;
  }
}

function lump(r, detail = 2) {
  const g = new THREE.IcosahedronGeometry(1, detail), p = g.attributes.position, v = V(0, 0, 0);
  const k = [r() * 9, r() * 9, r() * 9];
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    v.multiplyScalar(1 + 0.16 * Math.sin(v.x * 3.1 + k[0]) + 0.14 * Math.sin(v.y * 3.7 + k[1]) + 0.12 * Math.sin(v.z * 4.3 + k[2]));
    p.setXYZ(i, v.x, v.y, v.z);
    v.normalize();
    g.attributes.normal.setXYZ(i, v.x, v.y, v.z); // smooth, the geometry has no shared corners
  }
  return g;
}

const pick = (r, list) => list[Math.floor(r() * list.length)];
const spin = (r) => [r() * 6.3, r() * 6.3, r() * 6.3];
const MEAT = ["#5d2f17", "#6f3a1c", "#4b2512", "#7d4522"];
const leaf = new THREE.CircleGeometry(1, 6);
const cube = new RoundedBoxGeometry(1, 1, 1, 2, 0.16);

function tacoShell(texture, r) {
  const R = 1.0, a = 0.3, g = new THREE.RingGeometry(0.001, R, 56, 22), p = g.attributes.position;
  const tilt = 0.16 + r() * 0.14, w1 = r() * 6, w2 = r() * 6;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), s = p.getY(i), m = (a * Math.PI) / 2, side = Math.sign(s) || 1, d = Math.abs(s);
    let y, z;
    if (d <= m) [y, z] = [a * (1 - Math.cos(d / a)), side * a * Math.sin(d / a)];
    else [y, z] = [a + (d - m) * Math.cos(tilt), side * (a + (d - m) * Math.sin(tilt))];
    z += 0.035 * Math.sin(x * 5 + w1 + side) * d;
    y += 0.03 * Math.sin(x * 7 + w2);
    p.setXYZ(i, x, y, z);
  }
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: texture, roughness: 0.85, side: THREE.DoubleSide }));
  m.castShadow = m.receiveShadow = true;
  return m;
}

function taco(texture, r) {
  const group = new THREE.Group();
  group.add(tacoShell(texture, r));
  const b = new Bits();
  for (let i = 0; i < 46; i++) {
    const x = (r() - 0.5) * 1.5, top = Math.sqrt(1 - x * x) * 0.62;
    b.add(lump(r, 1), pick(r, MEAT), V(x, 0.18 + r() * top * 0.95, (r() - 0.5) * 0.46), spin(r), 0.09 + r() * 0.07);
  }
  for (let i = 0; i < 26; i++) {
    const x = (r() - 0.5) * 1.35, top = Math.sqrt(1 - x * x) * 0.68;
    b.add(cube, pick(r, ["#f4ecf0", "#e8d6e4", "#c98fbd"]), V(x, top + r() * 0.12, (r() - 0.5) * 0.5), spin(r), [0.11, 0.05, 0.09]);
  }
  for (let i = 0; i < 30; i++) {
    const x = (r() - 0.5) * 1.4, top = Math.sqrt(1 - x * x) * 0.72;
    b.add(leaf, pick(r, ["#3f8f2f", "#5aa83f", "#2f7325"]), V(x, top + r() * 0.13, (r() - 0.5) * 0.52), [-1.2 + r() * 0.8, r() * 6, r()], [0.09, 0.06, 1]);
  }
  for (let i = 0; i < 7; i++) b.add(cube, "#c8321f", V((r() - 0.5) * 1.2, 0.68 + r() * 0.1, (r() - 0.5) * 0.45), spin(r), 0.09);
  group.add(b.mesh({ side: THREE.DoubleSide }));
  return group;
}

function board(w, h, d, map, x, y, z) {
  const m = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 2, 0.03), new THREE.MeshStandardMaterial({ map, roughness: 0.7 }));
  m.position.set(x, y, z);
  m.castShadow = m.receiveShadow = true;
  return m;
}

const DISHES = {
  tacos(r) {
    const g = new THREE.Group(), w = wood(r, "#d9b27c", "#8c5a28"), t = tortilla(r);
    const W = 3.9, D = 2.5, H = 0.72, k = 0.11;
    g.add(board(W, k, D, w, 0, k / 2, 0));
    for (const s of [-1, 1]) {
      g.add(board(W, H, k, w, 0, H / 2, (s * (D - k)) / 2), board(k, H, D, w, (s * (W - k)) / 2, H / 2, 0));
    }
    const paper = new THREE.Mesh(new THREE.PlaneGeometry(W - 0.3, D - 0.3, 24, 16), new THREE.MeshStandardMaterial({ map: checker(), roughness: 0.9, side: THREE.DoubleSide }));
    const p = paper.geometry.attributes.position;
    for (let i = 0; i < p.count; i++) p.setZ(i, 0.05 + 0.05 * Math.sin(p.getX(i) * 4) * Math.cos(p.getY(i) * 5) + 0.35 * Math.max(0, Math.abs(p.getY(i)) - 0.85));
    paper.geometry.computeVertexNormals();
    paper.rotation.x = -Math.PI / 2;
    paper.position.y = k + 0.04;
    paper.receiveShadow = true;
    g.add(paper);
    for (let i = 0; i < 3; i++) {
      const c = taco(t, r);
      c.rotation.y = Math.PI / 2 + (r() - 0.5) * 0.12;
      c.position.set(-1.18 + i * 1.18, k + 0.08, (r() - 0.5) * 0.08);
      g.add(c);
    }
    return g;
  },
  fajita(r) {
    const g = new THREE.Group();
    const steel = new THREE.MeshStandardMaterial({ color: "#c9ced1", metalness: 1, roughness: 0.24, side: THREE.DoubleSide });
    const profile = [[0, 0.12], [1.25, 0.12], [1.42, 0.2], [1.55, 0.56], [1.66, 0.58], [1.64, 0.53], [1.5, 0.12], [1.36, 0.04], [0, 0.04]];
    const pan = new THREE.Mesh(new THREE.LatheGeometry(profile.map(([x, y]) => new THREE.Vector2(x, y)), 72), steel);
    pan.castShadow = pan.receiveShadow = true;
    g.add(pan);
    for (const s of [-1, 1]) {
      const h = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.06, 10, 28, Math.PI), steel);
      h.rotation.set(-Math.PI / 2, 0, (-s * Math.PI) / 2);
      h.position.set(s * 1.6, 0.52, 0);
      h.castShadow = true;
      g.add(h);
    }
    const b = new Bits();
    for (let i = 0; i < 90; i++) {
      const a = Math.PI + 0.25 + r() * (Math.PI - 0.5), q = Math.sqrt(r()) * 1.22;
      b.add(cube, pick(r, MEAT), V(Math.cos(a) * q, 0.24 + r() * 0.24, -Math.sin(a) * q * 0.94), spin(r), 0.2 + r() * 0.1);
    }
    for (let i = 0; i < 95; i++) {
      const a = 0.25 + r() * (Math.PI - 0.5), q = Math.sqrt(r()) * 1.22;
      b.add(cube, pick(r, ["#8b5a34", "#9d6a40", "#74462a", "#b07c4e"]), V(Math.cos(a) * q, 0.24 + r() * 0.26, -Math.sin(a) * q * 0.94), [r() * 0.6, r() * 6, r() * 0.6], [0.42, 0.07, 0.09]);
    }
    for (let i = 0; i < 26; i++) {
      const a = r() * 6.3, q = 0.35 + Math.sqrt(r()) * 0.85;
      b.add(cube, pick(r, ["#cf2f1e", "#e7a21d", "#3f8d33"]), V(Math.cos(a) * q, 0.48 + r() * 0.08, Math.sin(a) * q), [r() * 0.5, r() * 6, r() * 0.4], [0.5, 0.05, 0.1]);
    }
    for (let i = 0; i < 6; i++) {
      const x = -1.02 + i * 0.41;
      const s = new THREE.TorusGeometry(0.2, 0.095, 10, 18, 4.3);
      b.add(s, pick(r, ["#f0925a", "#ee8248", "#f5a878"]), V(x, 0.6, (r() - 0.5) * 0.1), [-Math.PI / 2 + 0.2, 0, 1 + r() * 0.6]);
      b.add(new THREE.TorusGeometry(0.2, 0.098, 8, 6, 0.5), "#fbe3d2", V(x, 0.605, 0), [-Math.PI / 2 + 0.2, 0, 2.2 + r()]);
    }
    g.add(b.mesh());
    return g;
  },
  bowl(r) {
    const g = new THREE.Group();
    const profile = [[0, 0.1], [0.7, 0.12], [1.2, 0.42], [1.5, 0.92], [1.6, 0.92], [1.34, 0.34], [0.82, 0.02], [0, 0]];
    const m = new THREE.Mesh(
      new THREE.LatheGeometry(profile.map(([x, y]) => new THREE.Vector2(x, y)), 72),
      new THREE.MeshPhysicalMaterial({ map: wood(r, "#b98047", "#6b3d18"), roughness: 0.45, clearcoat: 0.3, side: THREE.DoubleSide })
    );
    m.castShadow = m.receiveShadow = true;
    g.add(m);
    const b = new Bits(), at = (from, to, y = 0.62) => {
      const a = from + r() * (to - from), q = Math.sqrt(r()) * 1.2;
      return V(Math.cos(a) * q, y + r() * 0.18 + (1.2 - q) * 0.14, Math.sin(a) * q);
    };
    for (let i = 0; i < 80; i++) b.add(cube, pick(r, ["#efe6cf", "#f6efdd"]), at(0, 6.3, 0.5), spin(r), [0.17, 0.05, 0.05]);
    for (let i = 0; i < 85; i++) b.add(new THREE.SphereGeometry(1, 8, 6), pick(r, ["#f3c128", "#f7d04b", "#e5ab17"]), at(0, 1.1), spin(r), [0.085, 0.07, 0.075]);
    for (let i = 0; i < 70; i++) b.add(cube, pick(r, ["#cd2f1f", "#b32417", "#e05a3c", "#f0e6e4"]), at(1.15, 2.3), spin(r), 0.12);
    for (let i = 0; i < 24; i++) b.add(lump(r, 1), pick(r, ["#7fa63a", "#8fb548", "#6d942f"]), at(2.4, 3.4), spin(r), 0.2);
    for (let i = 0; i < 46; i++) b.add(lump(r, 1), pick(r, MEAT), at(3.45, 4.7), spin(r), 0.12 + r() * 0.07);
    for (let i = 0; i < 70; i++) b.add(cube, pick(r, ["#68a33c", "#8dc05a", "#4c8429"]), at(4.75, 6.2), spin(r), [0.36, 0.02, 0.09]);
    b.add(lump(r, 2), "#fbfaf5", V(0, 0.86, 0), [0, 0, 0], [0.27, 0.15, 0.25]);
    g.add(b.mesh({ side: THREE.DoubleSide }));
    return g;
  },
  nachos(r) {
    const g = new THREE.Group();
    const profile = [[0, 0.07], [1.15, 0.08], [1.6, 0.24], [1.72, 0.26], [1.7, 0.2], [1.2, 0.0], [0, 0]];
    const plate = new THREE.Mesh(new THREE.LatheGeometry(profile.map(([x, y]) => new THREE.Vector2(x, y)), 72), new THREE.MeshPhysicalMaterial({ color: "#f3f1ec", roughness: 0.3, clearcoat: 0.6, side: THREE.DoubleSide }));
    plate.scale.z = 0.86;
    plate.castShadow = plate.receiveShadow = true;
    g.add(plate);
    const chip = new THREE.CylinderGeometry(1, 1, 0.09, 3), b = new Bits();
    for (let i = 0; i < 46; i++) {
      const a = r() * 6.3, q = Math.sqrt(r()) * 1.1;
      b.add(chip, pick(r, ["#e2a63f", "#d99630", "#edb95a", "#cf8a27"]), V(Math.cos(a) * q, 0.2 + r() * 0.38 + (1.1 - q) * 0.28, Math.sin(a) * q * 0.84), [(r() - 0.5) * 1.3, r() * 6.3, (r() - 0.5) * 1.3], 0.38);
    }
    for (let i = 0; i < 16; i++) {
      const a = r() * 6.3, q = Math.sqrt(r()) * 0.75;
      b.add(lump(r, 1), pick(r, ["#f0a81c", "#f4b733"]), V(Math.cos(a) * q, 0.72 + r() * 0.12, Math.sin(a) * q * 0.84), spin(r), [0.24, 0.06, 0.18]);
    }
    for (let i = 0; i < 22; i++) {
      const a = r() * 6.3, q = Math.sqrt(r()) * 0.8;
      b.add(cube, pick(r, ["#c92c1c", "#2f6f26", "#20201c"]), V(Math.cos(a) * q, 0.82 + r() * 0.08, Math.sin(a) * q * 0.84), spin(r), 0.09);
    }
    g.add(b.mesh());
    return g;
  },
};

// Half width of each dish, where the hands take hold.
const GRIP = { tacos: 1.98, fajita: 1.85, bowl: 1.55, nachos: 1.7 };

// ---------------------------------------------------------------- hands

/** A gloved hand and a sleeve. It reaches along -z; the grip is at the origin. */
function arm(side, sleeve, glove) {
  const g = new THREE.Group();
  const rubber = new THREE.MeshPhysicalMaterial({ color: glove, roughness: 0.6, clearcoat: 0.12 });
  const cloth = new THREE.MeshStandardMaterial({ color: sleeve, roughness: 0.95 });
  const put = (geometry, material, p, rot, s = [1, 1, 1]) => {
    const m = new THREE.Mesh(geometry, material);
    m.position.set(...p);
    m.rotation.set(...rot);
    m.scale.set(...s);
    m.castShadow = m.receiveShadow = true;
    g.add(m);
  };
  put(new THREE.SphereGeometry(0.5, 24, 18), rubber, [side * 0.34, 0.36, 0.52], [0.25, side * 0.25, 0], [0.92, 0.5, 1.15]);
  for (let i = 0; i < 4; i++) {
    const z = 0.02 + i * 0.23;
    put(new THREE.CapsuleGeometry(0.115, 0.42, 6, 12), rubber, [side * 0.02, 0.3 - i * 0.012, z], [0.15, 0, side * 1.05]);
    put(new THREE.CapsuleGeometry(0.105, 0.24, 6, 12), rubber, [side * -0.13, 0.06, z], [0.1, 0, side * 0.12]);
  }
  put(new THREE.CapsuleGeometry(0.13, 0.4, 6, 12), rubber, [side * -0.1, 0.52, 0.5], [0.9, 0, side * 1.0]);
  put(new THREE.CylinderGeometry(0.33, 0.4, 0.9, 24), rubber, [side * 0.46, 0.42, 1.28], [Math.PI / 2 - 0.1, 0, -side * 0.12]);
  put(new THREE.CylinderGeometry(0.47, 0.66, 7, 28, 6), cloth, [side * 0.92, 0.95, 4.9], [Math.PI / 2 - 0.12, 0, -side * 0.12]);
  put(new THREE.TorusGeometry(0.46, 0.055, 10, 28), cloth, [side * 0.52, 0.54, 1.5], [-0.12, 0, 0]);
  g.scale.setScalar(1.12);
  return g;
}

// ---------------------------------------------------------------- the pass

const ease = (x) => ((x = Math.min(1, Math.max(0, x))), x * x * (3 - 2 * x));
export const CARRY_IN = 1.1, CARRY_OUT = 1.1, REACH = 0.9, LET_GO = 1.0;

let renderer, scene, camera, script, actors;

export function setup(data, width, height) {
  script = data;
  const r = random(data.seed);
  const canvas = document.querySelector("canvas");
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(width, height, false);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = data.light.exposure;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  scene = new THREE.Scene();
  scene.background = new THREE.Color("#191d1c");
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.03).texture;
  scene.environmentIntensity = data.light.ambient;
  camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 100);
  camera.position.set(...data.camera);
  camera.lookAt(0, 0, 0.1);

  const key = new THREE.SpotLight(data.light.color, data.light.key, 0, 0.85, 0.8, 1.6);
  key.position.set(-6, 15, -7);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.radius = 2.5;
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.02;
  key.shadow.camera.near = 4;
  key.shadow.camera.far = 30;
  const fill = new THREE.DirectionalLight("#fff6ea", data.light.fill);
  fill.position.set(6, 10, 7);
  scene.add(key, key.target, fill);

  const grain = brushed(r);
  const steel = new THREE.MeshStandardMaterial({ color: "#a9aeb0", metalness: 0.7, roughness: 0.95, roughnessMap: grain, bumpMap: grain, bumpScale: 0.12 });
  const top = new THREE.Mesh(new RoundedBoxGeometry(26, 0.5, 11.6, 3, 0.12), steel);
  top.position.set(0, -0.25, 0.5);
  top.receiveShadow = true;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(80, 60), new THREE.MeshStandardMaterial({ color: "#33261f", roughness: 0.95 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -8;
  scene.add(top, floor);

  const cook = [arm(-1, "#23262b", "#17181a"), arm(1, "#23262b", "#17181a")];
  const server = [arm(-1, "#ece9e2", "#d9a27c"), arm(1, "#ece9e2", "#d9a27c")];
  const towel = new THREE.Mesh(new THREE.PlaneGeometry(4.4, 3.4, 40, 30), new THREE.MeshStandardMaterial({ color: "#e9e6de", roughness: 1, side: THREE.DoubleSide }));
  const p = towel.geometry.attributes.position;
  for (let i = 0; i < p.count; i++) p.setZ(i, 0.1 * Math.sin(p.getX(i) * 2.6) + 0.08 * Math.sin(p.getY(i) * 3.4 + p.getX(i)));
  towel.geometry.computeVertexNormals();
  towel.rotation.x = -Math.PI / 2;
  towel.castShadow = towel.receiveShadow = true;
  scene.add(...cook, ...server, towel);

  const dishes = data.dishes.map((d, i) => {
    const m = DISHES[d.kind](random(data.seed * 100 + i));
    m.rotation.y = d.turn ?? 0;
    scene.add(m);
    return m;
  });
  actors = { cook, server, towel, dishes };
}

function hold(hands, x, y, z, width, open, away) {
  hands.forEach((h, i) => {
    const side = i ? 1 : -1;
    h.visible = true;
    h.position.set(x + side * (width + open * 0.45), y + 0.12 + open * 0.3, z);
    // The server stands on the far side, so the arms come from there.
    h.rotation.set(0, away ? Math.PI : 0, 0);
    if (away) h.position.x = x - side * (width + open * 0.45);
  });
}

/** True while something in the picture moves at time t. */
export function moving(t) {
  return (
    script.dishes.some((d) => (t >= d.placed - CARRY_IN && t <= d.placed + LET_GO) || (t >= d.taken - REACH && t <= d.taken + CARRY_OUT)) ||
    script.covers.some((c) => t >= c.from - 0.7 && t <= c.to + 0.7)
  );
}

export function draw(t) {
  const { cook, server, towel, dishes } = actors;
  for (const h of [...cook, ...server]) h.visible = false;
  towel.visible = false;

  script.dishes.forEach((d, i) => {
    const m = dishes[i], [sx, sz] = d.at, grip = GRIP[d.kind];
    m.visible = t >= d.placed - CARRY_IN && t <= d.taken + CARRY_OUT;
    let x = sx, y = 0, z = sz;
    if (t < d.placed) {
      const k = 1 - ease((t - d.placed + CARRY_IN) / CARRY_IN);
      [x, y, z] = [sx * (1 - 0.15 * k), 1.5 * Math.sqrt(k) * (k > 0 ? 1 : 0), sz + 9.5 * k];
      hold(cook, x, y, z, grip, 0, false);
    } else if (t <= d.placed + LET_GO) {
      const k = (t - d.placed) / LET_GO;
      hold(cook, x, 1.2 * ease(k * 1.4 - 0.4), z + 8.5 * ease(k * 1.3 - 0.3), grip, ease(k * 5), false);
    }
    if (t >= d.taken - REACH && t < d.taken) {
      const k = 1 - (t - d.taken + REACH) / REACH;
      hold(server, x, 1.2 * ease(k * 1.3 - 0.3), z - 8.5 * ease(k * 1.3 - 0.3), grip, ease(k * 5), true);
    } else if (t >= d.taken && t <= d.taken + CARRY_OUT) {
      const k = ease((t - d.taken) / CARRY_OUT);
      [y, z] = [1.7 * Math.sqrt(k), sz - 10.5 * k];
      hold(server, x, y, z, grip, 0, true);
    }
    m.position.set(x, y, z);
  });

  // A cook leaning over the pass with a towel hides a dish completely.
  for (const c of script.covers) {
    if (t < c.from - 0.7 || t > c.to + 0.7) continue;
    const k = 1 - Math.min(ease((t - c.from + 0.7) / 0.7), ease((c.to + 0.7 - t) / 0.7));
    const sway = 0.18 * Math.sin((t - c.from) * 5);
    towel.visible = true;
    towel.position.set(c.at[0] + sway, 1.75, c.at[1] + 0.75 + 10 * k);
    hold(cook, c.at[0] + sway, 1.6, c.at[1] + 1.3 + 10 * k, 1.5, 0, false);
  }
  renderer.render(scene, camera);
}

/** The dish as the camera sees it, 0..1, ignoring whatever is in front of it. */
export function boxes() {
  scene.updateMatrixWorld();
  const v = V(0, 0, 0);
  return actors.dishes.flatMap((m, i) => {
    if (!m.visible) return [];
    let [a, b, c, d] = [1, 1, 0, 0];
    m.traverse((o) => {
      if (!o.isMesh) return;
      const p = o.geometry.attributes.position, step = Math.max(1, Math.floor(p.count / 400));
      for (let k = 0; k < p.count; k += step) {
        v.fromBufferAttribute(p, k).applyMatrix4(o.matrixWorld).project(camera);
        const x = (v.x + 1) / 2, y = (1 - v.y) / 2;
        a = Math.min(a, x);
        b = Math.min(b, y);
        c = Math.max(c, x);
        d = Math.max(d, y);
      }
    });
    return [{ dish: i, box: [a, b, c, d] }];
  });
}

export const jpeg = (q = 0.94) => document.querySelector("canvas").toDataURL("image/jpeg", q);
