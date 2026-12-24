import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const DATA = window.VIEWER_DATA;
const $ = (id) => document.getElementById(id);

if (!DATA) {
  document.body.innerHTML = '<p style="padding:40px;color:#fff">Données absentes : lancer d\'abord <code>python demo_main.py</code>.</p>';
  throw new Error('VIEWER_DATA manquant');
}

/* ------------------------------------------------------------------ */
/* Constantes de mise en scène (monde : 1 unité ≈ 0.9 m)              */
/* ------------------------------------------------------------------ */
const N = DATA.n_frames;
const FPS = DATA.fps || 15;
const PX = 0.011;                    // échelle pixels -> unités pour le bac et la zone
const CONV_PX = 0.0165;              // échelle pixels -> unités pour le convoyeur
const BIN_WORLD = { x: -2.8, z: 2.0 };
const ZONE_WORLD = { x: 2.85, z: 2.0 };
const CONV_Z = -2.85;

/* ------------------------------------------------------------------ */
/* Rendu                                                              */
/* ------------------------------------------------------------------ */
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x060c17);
scene.fog = new THREE.FogExp2(0x060c17, 0.026);

const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 120);
camera.position.set(9.0, 6.6, 9.6);

const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0.7, 0.3);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 2.2;
controls.maxDistance = 24;
controls.maxPolarAngle = Math.PI * 0.495;
controls.update();

/* ------------------------------------------------------------------ */
/* Lumières                                                           */
/* ------------------------------------------------------------------ */
scene.add(new THREE.HemisphereLight(0x9fc3ff, 0x18213a, 1.05));
const sun = new THREE.DirectionalLight(0xfff1dc, 2.1);
sun.position.set(6, 11, 8);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -10; sun.shadow.camera.right = 10;
sun.shadow.camera.top = 10; sun.shadow.camera.bottom = -10;
sun.shadow.bias = -0.0015;
scene.add(sun);
const fill = new THREE.DirectionalLight(0x4d8bff, 0.55);
fill.position.set(-7, 5, -6);
scene.add(fill);
const pBin = new THREE.PointLight(0x60e8ff, 26, 7, 2); pBin.position.set(-2.8, 2.4, 2.0); scene.add(pBin);
const pConv = new THREE.PointLight(0xffc46b, 22, 8, 2); pConv.position.set(0, 3.0, -2.4); scene.add(pConv);
const pZone = new THREE.PointLight(0xff4d5a, 16, 7, 2); pZone.position.set(2.9, 1.8, 2.0); scene.add(pZone);

/* ------------------------------------------------------------------ */
/* Utilitaires                                                        */
/* ------------------------------------------------------------------ */
const texLoader = new THREE.TextureLoader();
function loadTex(url) {
  const t = texLoader.load(url);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function roundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function makeLabel(lines, opts = {}) {
  const fs = opts.fontSize || 26;
  const pad = opts.pad || 16;
  const canvasEl = document.createElement('canvas');
  const ctx = canvasEl.getContext('2d');
  const font = `${opts.weight || 600} ${fs}px Inter, "Segoe UI", sans-serif`;
  ctx.font = font;
  let maxW = 0;
  for (const l of lines) maxW = Math.max(maxW, ctx.measureText(l.text).width);
  canvasEl.width = Math.ceil(maxW + pad * 2);
  canvasEl.height = Math.ceil(lines.length * fs * 1.28 + pad * 2);
  ctx.font = font;
  ctx.fillStyle = opts.bg || 'rgba(7, 14, 27, 0.84)';
  roundedRect(ctx, 0, 0, canvasEl.width, canvasEl.height, 16);
  ctx.fill();
  ctx.strokeStyle = opts.border || 'rgba(110, 175, 255, 0.35)';
  ctx.lineWidth = 2;
  roundedRect(ctx, 1.5, 1.5, canvasEl.width - 3, canvasEl.height - 3, 15);
  ctx.stroke();
  if (opts.accent) {
    ctx.fillStyle = opts.accent;
    roundedRect(ctx, 0, 0, 7, canvasEl.height, 3);
    ctx.fill();
  }
  lines.forEach((l, i) => {
    ctx.font = l.font || font;
    ctx.fillStyle = l.color || '#e8f1ff';
    ctx.textBaseline = 'top';
    ctx.fillText(l.text, pad, pad + i * fs * 1.28 + 2);
  });
  const tex = new THREE.CanvasTexture(canvasEl);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false });
  const sp = new THREE.Sprite(mat);
  const k = opts.scale || 0.0030;
  sp.scale.set(canvasEl.width * k, canvasEl.height * k, 1);
  sp.renderOrder = 20;
  sp.userData.isLabel = true;
  return sp;
}

function setLabelText(sprite, lines) {
  // recrée la texture d'une étiquette (utilisé rarement)
  const old = sprite.material.map;
  const tmp = makeLabel(lines, sprite.userData.opts || {});
  sprite.material.map = tmp.material.map;
  sprite.scale.copy(tmp.scale);
  if (old) old.dispose();
  tmp.material.dispose();
}

/* ------------------------------------------------------------------ */
/* Sol & grille                                                       */
/* ------------------------------------------------------------------ */
const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(34, 24),
  new THREE.MeshStandardMaterial({ color: 0x0d1727, roughness: 0.94, metalness: 0.06 })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
const grid = new THREE.GridHelper(34, 68, 0x22406b, 0x152a47);
grid.position.y = 0.006;
grid.material.transparent = true;
grid.material.opacity = 0.55;
scene.add(grid);

/* Groupes par couche */
const layers = {
  agv: new THREE.Group(),
  conveyor: new THREE.Group(),
  bin: new THREE.Group(),
  safety: new THREE.Group(),
  labels: new THREE.Group(),
};
Object.values(layers).forEach((g) => scene.add(g));

/* ------------------------------------------------------------------ */
/* Chemin de guidage (M1/M3) + ruban jaune + AGV                      */
/* ------------------------------------------------------------------ */
const pathPts = DATA.guide_path.map(([px, py]) => ({
  x: (px - 320) * 0.03,
  z: -3.6 + (py - 152) * (7.2 / (400 - 152)),
}));

function buildRibbon(points, width, y) {
  const pos = [], idx = [], uvs = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const a = points[Math.max(0, i - 1)], b = points[Math.min(points.length - 1, i + 1)];
    let tx = b.x - a.x, tz = b.z - a.z;
    const len = Math.hypot(tx, tz) || 1;
    tx /= len; tz /= len;
    const nx = -tz, nz = tx;
    pos.push(p.x + nx * width / 2, y, p.z + nz * width / 2, p.x - nx * width / 2, y, p.z - nz * width / 2);
    uvs.push(0, i / points.length, 1, i / points.length);
    if (i < points.length - 1) {
      const k = i * 2;
      idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

const ribbon = new THREE.Mesh(
  buildRibbon(pathPts, 0.62, 0.022),
  new THREE.MeshStandardMaterial({ color: 0xf5c518, emissive: 0x6e5200, emissiveIntensity: 0.8, roughness: 0.5, side: THREE.DoubleSide })
);
ribbon.receiveShadow = true;
layers.agv.add(ribbon);
const ribbonEdge = new THREE.LineSegments(
  new THREE.EdgesGeometry(buildRibbon(pathPts, 0.62, 0.026)),
  new THREE.LineBasicMaterial({ color: 0xfff2a8, transparent: true, opacity: 0.65 })
);
layers.agv.add(ribbonEdge);

// ligne centrale (Hough fit) en pointillés magenta
const centerLinePts = pathPts.map((p) => new THREE.Vector3(p.x, 0.04, p.z));
const centerLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints(centerLinePts),
  new THREE.LineDashedMaterial({ color: 0xff5df0, dashSize: 0.22, gapSize: 0.16 })
);
centerLine.computeLineDistances();
layers.agv.add(centerLine);

// segments HoughLinesP (trame de référence 180) projetés au sol
const houghGroup = new THREE.Group();
for (const seg of DATA.hough_segments.slice(0, 10)) {
  const x1 = (seg.p1[0] - 320) * 0.03, z1 = -3.6 + (seg.p1[1] - 152) * (7.2 / 248);
  const x2 = (seg.p2[0] - 320) * 0.03, z2 = -3.6 + (seg.p2[1] - 152) * (7.2 / 248);
  const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x1, 0.05, z1), new THREE.Vector3(x2, 0.05, z2)]);
  houghGroup.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0x39f2ff, transparent: true, opacity: 0.8 })));
}
layers.agv.add(houghGroup);

// --- AGV ---
const agv = new THREE.Group();
const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.78, 0.22, 1.08),
  new THREE.MeshStandardMaterial({ color: 0xf2a900, roughness: 0.45, metalness: 0.35 }));
chassis.position.y = 0.3; chassis.castShadow = true; agv.add(chassis);
const deck = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.07, 0.92),
  new THREE.MeshStandardMaterial({ color: 0x1b2638, roughness: 0.6, metalness: 0.4 }));
deck.position.y = 0.445; agv.add(deck);
const turret = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.15, 0.16, 24),
  new THREE.MeshStandardMaterial({ color: 0xdfe8f5, roughness: 0.35, metalness: 0.5 }));
turret.position.set(0, 0.56, -0.22); agv.add(turret);
const lidar = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.05, 20),
  new THREE.MeshStandardMaterial({ color: 0x10202f, emissive: 0x0b6cff, emissiveIntensity: 1.2 }));
lidar.position.set(0, 0.67, -0.22); agv.add(lidar);
const wheels = [];
const wheelGeo = new THREE.CylinderGeometry(0.125, 0.125, 0.09, 20);
const wheelMat = new THREE.MeshStandardMaterial({ color: 0x11151d, roughness: 0.85 });
[[-0.42, 0.34], [0.42, 0.34], [-0.42, -0.34], [0.42, -0.34]].forEach(([x, z]) => {
  const w = new THREE.Mesh(wheelGeo, wheelMat);
  w.rotation.z = Math.PI / 2; w.position.set(x, 0.125, z); w.castShadow = true;
  agv.add(w); wheels.push(w);
});
// bandeau LED avant / arrière
const ledFront = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.045, 0.03),
  new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x3df2ff, emissiveIntensity: 2.2 }));
ledFront.position.set(0, 0.32, 0.55); agv.add(ledFront);
const ledBack = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.04, 0.03),
  new THREE.MeshStandardMaterial({ color: 0xff5555, emissive: 0xff3030, emissiveIntensity: 1.8 }));
ledBack.position.set(0, 0.32, -0.55); agv.add(ledBack);
layers.agv.add(agv);

agv.scale.setScalar(1.22);
const agvLabel = makeLabel([{ text: 'AGV — Guidage Hough', color: '#ffd23d' }],
  { fontSize: 22, accent: '#ffb300', scale: 0.0032 });
agvLabel.position.set(0, 1.18, 0);
agv.add(agvLabel);

/* ------------------------------------------------------------------ */
/* Convoyeur + colis + étiquettes QR                                  */
/* ------------------------------------------------------------------ */
const conveyorGroup = new THREE.Group();
const convBase = new THREE.Mesh(new THREE.BoxGeometry(11.4, 0.62, 1.3),
  new THREE.MeshStandardMaterial({ color: 0x1a2333, roughness: 0.7, metalness: 0.35 }));
convBase.position.set(0, 0.38, CONV_Z); convBase.castShadow = true; convBase.receiveShadow = true;
conveyorGroup.add(convBase);
const belt = new THREE.Mesh(new THREE.BoxGeometry(11.4, 0.08, 1.04),
  new THREE.MeshStandardMaterial({ color: 0x2c3444, roughness: 0.85 }));
belt.position.set(0, 0.74, CONV_Z); belt.receiveShadow = true;
conveyorGroup.add(belt);
for (let i = -5; i <= 5; i++) {
  const roller = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 1.0, 16),
    new THREE.MeshStandardMaterial({ color: 0x4a5568, roughness: 0.4, metalness: 0.7 }));
  roller.rotation.x = Math.PI / 2; roller.position.set(i * 1.05, 0.80, CONV_Z);
  conveyorGroup.add(roller);
}
layers.conveyor.add(conveyorGroup);

const cartons = [];
DATA.qr.payloads.forEach((payload, i) => {
  const g = new THREE.Group();
  const box = new THREE.Mesh(new THREE.BoxGeometry(1.08, 0.86, 1.02),
    new THREE.MeshStandardMaterial({ color: 0xbe8a4e, roughness: 0.85 }));
  box.position.y = 0.43; box.castShadow = true; box.receiveShadow = true; g.add(box);
  const tape = new THREE.Mesh(new THREE.BoxGeometry(1.09, 0.015, 0.16),
    new THREE.MeshStandardMaterial({ color: 0xe8c98f, roughness: 0.6 }));
  tape.position.set(0, 0.865, 0); g.add(tape);
  const labelBack = new THREE.Mesh(new THREE.PlaneGeometry(0.78, 0.78),
    new THREE.MeshBasicMaterial({ color: 0xf5f5f5 }));
  labelBack.position.set(0, 0.44, 0.515); g.add(labelBack);
  const qrMat = new THREE.MeshBasicMaterial({ map: loadTex(DATA.qr.images[payload]), transparent: true });
  const qrPlane = new THREE.Mesh(new THREE.PlaneGeometry(0.68, 0.68), qrMat);
  qrPlane.position.set(0, 0.44, 0.522); g.add(qrPlane);
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16),
    new THREE.MeshStandardMaterial({ color: 0x222222, emissive: 0x1c1c1c, emissiveIntensity: 1 }));
  led.position.set(0.42, 0.9, 0.42); g.add(led);
  const lab = makeLabel([
    { text: payload, color: '#6dff9b' },
    { text: 'QR en attente…', color: '#9fb6d8', font: '500 19px Inter, sans-serif' },
  ], { fontSize: 23, accent: '#2bd4ff', scale: 0.0034 });
  lab.position.set(0, 1.42, 0.2); g.add(lab);
  g.userData = { payload, led, lab, box };
  layers.conveyor.add(g);
  cartons.push(g);
});

/* ------------------------------------------------------------------ */
/* Bac de tri (Bin-Picking) : objets COIL-100 + boîtes + pince        */
/* ------------------------------------------------------------------ */
const binGroup = new THREE.Group();
const tray = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.18, 1.16),
  new THREE.MeshStandardMaterial({ color: 0x23252d, roughness: 0.8, metalness: 0.25 }));
tray.position.set(BIN_WORLD.x, 0.09, BIN_WORLD.z); tray.castShadow = true; tray.receiveShadow = true;
binGroup.add(tray);
const rimMat = new THREE.MeshStandardMaterial({ color: 0x5c6478, roughness: 0.4, metalness: 0.65 });
[[2.7, 0.06, 0.07, 0, 0.22, -0.585], [2.7, 0.06, 0.07, 0, 0.22, 0.585],
 [0.07, 0.06, 1.24, -1.315, 0.22, 0], [0.07, 0.06, 1.24, 1.315, 0.22, 0]].forEach(([w, h, d, x, y, z]) => {
  const rim = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), rimMat);
  rim.position.set(BIN_WORLD.x + x, y, BIN_WORLD.z + z); rim.castShadow = true; binGroup.add(rim);
});
layers.bin.add(binGroup);

const binObjects = [];
const priorityObj = DATA.bin.objects.find((o) => o.priority) || DATA.bin.objects[0];
DATA.bin.objects.forEach((o, idx) => {
  const wx = BIN_WORLD.x + (o.cx - 140) * PX;
  const wz = BIN_WORLD.z + (o.cy - 343) * PX;
  const g = new THREE.Group();
  g.position.set(wx, 0.18, wz);
  const spriteTex = loadTex(o.sprite);
  const topMat = new THREE.MeshStandardMaterial({ map: spriteTex, roughness: 0.65, metalness: 0.05 });
  const sideMat = new THREE.MeshStandardMaterial({ color: o.priority ? 0x143b46 : 0x1a2233, roughness: 0.5, metalness: 0.45 });
  const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.33, 0.34, 0.16, 48), [sideMat, topMat, sideMat]);
  disc.position.y = 0.08; disc.castShadow = true; disc.receiveShadow = true;
  g.add(disc);
  // boîte orientée (minAreaRect) autour de l'objet
  const longS = Math.max(o.rect_w, o.rect_h) * PX + 0.10;
  const shortS = Math.min(o.rect_w, o.rect_h) * PX + 0.10;
  const boxGeo = new THREE.BoxGeometry(longS, 0.24, shortS);
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(boxGeo),
    new THREE.LineBasicMaterial({ color: o.priority ? 0x3df2ff : 0x74ff9a })
  );
  edges.position.y = 0.1;
  const orient = new THREE.Group();
  orient.rotation.y = -o.theta_rad;
  orient.add(edges); g.add(orient);
  // axe d'inertie principal (theta)
  const axisPts = [new THREE.Vector3(-longS * 0.55, 0.25, 0), new THREE.Vector3(longS * 0.55, 0.25, 0)];
  const axis = new THREE.Line(new THREE.BufferGeometry().setFromPoints(axisPts),
    new THREE.LineBasicMaterial({ color: 0xff5df0 }));
  orient.add(axis);
  // marqueur de priorité
  let ring = null;
  if (o.priority) {
    ring = new THREE.Mesh(new THREE.TorusGeometry(0.4, 0.024, 12, 56),
      new THREE.MeshBasicMaterial({ color: 0x3df2ff }));
    ring.rotation.x = Math.PI / 2; ring.position.y = 0.3; g.add(ring);
  }
  // étiquette 3D
  const hogOk = o.class_hog === o.gt_class;
  const bovwOk = o.class_bovw === o.gt_class;
  const lines = [
    { text: `obj${o.gt_class} réel${o.priority ? ' ★ priorité NMS' : ''}`, color: o.priority ? '#3df2ff' : '#ffffff' },
    { text: `HOG→obj${o.class_hog} ${(o.conf_hog * 100).toFixed(0)}% ${hogOk ? '✓' : '✗'} · BoVW→obj${o.class_bovw} ${(o.conf_bovw * 100).toFixed(0)}% ${bovwOk ? '✓' : '✗'}`, color: (hogOk && bovwOk) ? '#6dff9b' : '#ffd23d', font: '500 19px Inter, sans-serif' },
    { text: `(cx,cy)=(${o.cx.toFixed(0)},${o.cy.toFixed(0)}) · θ=${o.theta_deg.toFixed(0)}°`, color: '#9fb6d8', font: '500 18px Inter, sans-serif' },
  ];
  const lab = makeLabel(lines, { fontSize: 21, accent: o.priority ? '#3df2ff' : '#74ff9a', scale: 0.0025 });
  // étiquettes empilées en colonne au-dessus du bac (pas de chevauchement en vue globale)
  lab.position.set(BIN_WORLD.x - 1.55, 1.12 + idx * 0.52, BIN_WORLD.z + 0.15);
  layers.labels.add(lab);
  layers.bin.add(g);
  binObjects.push({ group: g, ring, label: lab, data: o, baseY: 0.18 });
});

// --- Pince (gripper) au-dessus de l'objet prioritaire ---
const prioWX = BIN_WORLD.x + (priorityObj.cx - 140) * PX;
const prioWZ = BIN_WORLD.z + (priorityObj.cy - 343) * PX;
const gripperRoot = new THREE.Group();
gripperRoot.position.set(prioWX, 0, prioWZ);
const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 2.7, 14),
  new THREE.MeshStandardMaterial({ color: 0x8b97ab, roughness: 0.35, metalness: 0.8 }));
rail.position.set(0, 1.35, -0.5); gripperRoot.add(rail);
const railFoot = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.24, 0.08, 20),
  new THREE.MeshStandardMaterial({ color: 0x394356, roughness: 0.5, metalness: 0.6 }));
railFoot.position.set(0, 0.04, -0.5); gripperRoot.add(railFoot);

const gripper = new THREE.Group();
const armMat = new THREE.MeshStandardMaterial({ color: 0xcfd9e8, roughness: 0.32, metalness: 0.7 });
const palm = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.18, 0.3), armMat);
palm.castShadow = true; gripper.add(palm);
const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.56), armMat);
bridge.position.set(0, 0.06, -0.25); gripper.add(bridge);
const fingerGeo = new THREE.BoxGeometry(0.075, 0.46, 0.15);
const fingerL = new THREE.Mesh(fingerGeo, armMat);
const fingerR = new THREE.Mesh(fingerGeo, armMat);
fingerL.position.set(-0.2, -0.3, 0); fingerR.position.set(0.2, -0.3, 0);
fingerL.castShadow = true; fingerR.castShadow = true;
gripper.add(fingerL, fingerR);
const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.06, 16, 16),
  new THREE.MeshStandardMaterial({ color: 0x330000, emissive: 0xff2030, emissiveIntensity: 0.2 }));
beacon.position.set(0, 0.16, 0); gripper.add(beacon);
gripper.rotation.y = -priorityObj.theta_rad;
gripperRoot.add(gripper);
layers.bin.add(gripperRoot);
const gripLabel = makeLabel([
  { text: 'Pince Pick-and-Place', color: '#ffffff' },
  { text: `Pose : (${priorityObj.cx.toFixed(0)}, ${priorityObj.cy.toFixed(0)}) · θ=${priorityObj.theta_deg.toFixed(0)}°`, color: '#3df2ff', font: '500 20px Inter, sans-serif' },
], { fontSize: 21, accent: '#3df2ff', scale: 0.0027 });
gripLabel.position.set(prioWX + 1.35, 2.5, prioWZ - 0.25);
layers.labels.add(gripLabel);

/* ------------------------------------------------------------------ */
/* Zone d'exclusion + opérateur (MOG2 / Tripwire)                     */
/* ------------------------------------------------------------------ */
const ZW = 2.62, ZD = 1.18;
function hatchTexture() {
  const c = document.createElement('canvas'); c.width = 256; c.height = 256;
  const x = c.getContext('2d');
  x.fillStyle = 'rgba(255, 50, 70, 0.16)'; x.fillRect(0, 0, 256, 256);
  x.strokeStyle = 'rgba(255, 70, 90, 0.75)'; x.lineWidth = 14;
  for (let i = -256; i < 512; i += 64) { x.beginPath(); x.moveTo(i, 0); x.lineTo(i + 256, 256); x.stroke(); }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(2, 1.2);
  t.colorSpace = THREE.SRGBColorSpace; return t;
}
const zoneFloor = new THREE.Mesh(new THREE.PlaneGeometry(ZW, ZD),
  new THREE.MeshBasicMaterial({ map: hatchTexture(), transparent: true, opacity: 0.95 }));
zoneFloor.rotation.x = -Math.PI / 2;
zoneFloor.position.set(ZONE_WORLD.x, 0.03, ZONE_WORLD.z);
layers.safety.add(zoneFloor);
const zoneVolMat = new THREE.MeshBasicMaterial({ color: 0xff3048, transparent: true, opacity: 0.07, depthWrite: false, side: THREE.DoubleSide });
const zoneVol = new THREE.Mesh(new THREE.BoxGeometry(ZW, 1.25, ZD), zoneVolMat);
zoneVol.position.set(ZONE_WORLD.x, 0.66, ZONE_WORLD.z);
layers.safety.add(zoneVol);
const zoneEdges = new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(ZW, 1.25, ZD)),
  new THREE.LineBasicMaterial({ color: 0xff4d5a, transparent: true, opacity: 0.9 })
);
zoneEdges.position.copy(zoneVol.position);
layers.safety.add(zoneEdges);
const postMat = new THREE.MeshStandardMaterial({ color: 0xb01824, roughness: 0.4, metalness: 0.5, emissive: 0x4a0008, emissiveIntensity: 0.6 });
const posts = [];
[[-ZW / 2, -ZD / 2], [ZW / 2, -ZD / 2], [-ZW / 2, ZD / 2], [ZW / 2, ZD / 2]].forEach(([dx, dz]) => {
  const post = new THREE.Mesh(new THREE.BoxGeometry(0.07, 1.3, 0.07), postMat);
  post.position.set(ZONE_WORLD.x + dx, 0.65, ZONE_WORLD.z + dz);
  post.castShadow = true; layers.safety.add(post); posts.push(post);
});
const zoneLabel = makeLabel([
  { text: 'ZONE D\'EXCLUSION (MOG2)', color: '#ff8b95' },
  { text: 'Tripwire — arrêt d\'urgence virtuel', color: '#9fb6d8', font: '500 19px Inter, sans-serif' },
], { fontSize: 22, accent: '#ff4d5a', scale: 0.0028 });
zoneLabel.position.set(ZONE_WORLD.x, 1.62, ZONE_WORLD.z - 0.2);
layers.labels.add(zoneLabel);

// --- Opérateur ---
const operator = new THREE.Group();
{
  const dark = new THREE.MeshStandardMaterial({ color: 0x2a3448, roughness: 0.8 });
  const vest = new THREE.MeshStandardMaterial({ color: 0xff8a1f, emissive: 0x4a2200, emissiveIntensity: 0.6, roughness: 0.6 });
  const stripe = new THREE.MeshStandardMaterial({ color: 0xf4f7ff, emissive: 0x555555, emissiveIntensity: 0.5 });
  const legL = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.46, 0.16), dark); legL.position.set(-0.11, 0.23, 0); operator.add(legL);
  const legR = legL.clone(); legR.position.x = 0.11; operator.add(legR);
  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.5, 0.24), vest); torso.position.y = 0.72; torso.castShadow = true; operator.add(torso);
  const band = new THREE.Mesh(new THREE.BoxGeometry(0.41, 0.07, 0.25), stripe); band.position.y = 0.78; operator.add(band);
  const armL = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.46, 0.14), dark); armL.position.set(-0.27, 0.72, 0); operator.add(armL);
  const armR = armL.clone(); armR.position.x = 0.27; operator.add(armR);
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 16), new THREE.MeshStandardMaterial({ color: 0xd6a27c, roughness: 0.7 }));
  head.position.y = 1.08; operator.add(head);
  const helmet = new THREE.Mesh(new THREE.SphereGeometry(0.155, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0xffd020, roughness: 0.45, metalness: 0.2 }));
  helmet.position.y = 1.12; operator.add(helmet);
  operator.traverse((m) => { if (m.isMesh) m.castShadow = true; });
  operator.visible = false;
  layers.safety.add(operator);
}
const opLabel = makeLabel([
  { text: 'OPÉRATEUR DÉTECTÉ', color: '#ffb0b8' },
  { text: 'MOG2 fg_mask ∩ zone > seuil', color: '#9fb6d8', font: '500 18px Inter, sans-serif' },
], { fontSize: 21, accent: '#ff4d5a', scale: 0.0026 });
opLabel.position.set(0, 1.75, 0);
operator.add(opLabel);

/* ------------------------------------------------------------------ */
/* Textes de zone (couche labels)                                     */
/* ------------------------------------------------------------------ */
const convTitle = makeLabel([{ text: 'CONVOYEUR — ÉTIQUETTES QR (M2/M3/M4)', color: '#ffd23d' }], { fontSize: 22, accent: '#ffd23d', scale: 0.0032 });
convTitle.position.set(3.7, 2.3, CONV_Z - 0.35); layers.labels.add(convTitle);
const binTitle = makeLabel([{ text: 'BAC DE TRI — BIN-PICKING (M4/M5)', color: '#6dff9b' }], { fontSize: 22, accent: '#6dff9b', scale: 0.0032 });
binTitle.position.set(BIN_WORLD.x - 0.4, 2.85, BIN_WORLD.z - 0.5); layers.labels.add(binTitle);

/* ------------------------------------------------------------------ */
/* Interface : panneaux                                              */
/* ------------------------------------------------------------------ */
const MODULE_NAMES = {
  M1: 'Couleurs / ROI', M2: 'CLAHE / morpho', M3: 'Hough / ORB', M4: 'Otsu / watershed',
  M5: 'HOG / BoVW / SVM', M6: 'MOG2 / flot',
};
function buildPanels() {
  $('title').textContent = DATA.title;
  $('subtitle').textContent = DATA.subtitle;
  $('totalMs').textContent = DATA.avg_total_ms.toFixed(1);
  $('avgFps').textContent = DATA.avg_fps.toFixed(1);
  $('frameCount').textContent = N;
  const bars = $('timingBars');
  const maxMs = Math.max(...Object.values(DATA.avg_module_ms));
  Object.entries(DATA.avg_module_ms).forEach(([k, v]) => {
    const row = document.createElement('div');
    row.className = 'barRow';
    row.innerHTML = `<span>${k}</span><div class="barTrack" title="${MODULE_NAMES[k] || ''}"><div class="barFill" style="width:${(v / maxMs * 100).toFixed(1)}%"></div></div><em>${v.toFixed(1)} ms</em>`;
    bars.appendChild(row);
  });
  const m5 = DATA.m5;
  $('m5Metrics').innerHTML = `
    <div class="metric"><b>HOG + LinearSVC</b><span>${(m5.hog.accuracy * 100).toFixed(1)} %</span><small>F1 macro ${(m5.hog.f1 * 100).toFixed(1)} %</small></div>
    <div class="metric"><b>BoVW + HSV + SVM</b><span>${(m5.bovw.accuracy * 100).toFixed(1)} %</span><small>F1 macro ${(m5.bovw.f1 * 100).toFixed(1)} %</small></div>
    <div class="metric" style="grid-column:1/3"><b>Protocole COIL-100</b><span style="color:#9fb6d8;font-size:12px">${m5.n_train} train (angles pairs) · ${m5.n_test} test (angles impairs) · 10 classes</span></div>`;
  const list = $('binList');
  DATA.bin.objects.slice().sort((a, b) => (b.priority ? 1 : 0) - (a.priority ? 1 : 0)).forEach((o) => {
    const hogOk = o.class_hog === o.gt_class, bovwOk = o.class_bovw === o.gt_class;
    const item = document.createElement('div');
    item.className = 'binItem' + (o.priority ? ' prio' : '');
    item.innerHTML = `
      <img src="${o.crop}" alt="objet obj${o.gt_class}" />
      <div>
        <div class="bTitle">Objet réel : obj${o.gt_class} ${o.priority ? '<span class="prioTag">★ priorité</span>' : ''}</div>
        <div class="bSub">(${o.cx.toFixed(0)}, ${o.cy.toFixed(0)}) px · θ = ${o.theta_deg.toFixed(0)}° · ${o.area} px</div>
      </div>
      <div class="bPred">
        <div class="${hogOk ? 'ok' : 'ko'}">HOG → obj${o.class_hog} · ${(o.conf_hog * 100).toFixed(0)}% ${hogOk ? '✓' : '✗'}</div>
        <div class="${bovwOk ? 'ok' : 'ko'}">BoVW → obj${o.class_bovw} · ${(o.conf_bovw * 100).toFixed(0)}% ${bovwOk ? '✓' : '✗'}</div>
      </div>`;
    list.appendChild(item);
  });
  const qm = DATA.qr.metrics;
  const sceneM = qm.scene_logistique, synth = qm.qr_synthetique;
  const synthH = makeLabel([
    { text: 'QR — jeu synthétique (36 images)', color: '#ffffff' },
    { text: `Otsu global : ${synth.total.otsu_global}/${synth.total.n} · adaptatif : ${synth.total.adaptatif}/${synth.total.n}`, color: '#9fb6d8', font: '500 19px Inter, sans-serif' },
    { text: `Ombres : Otsu ${synth.ombre.otsu_global}/${synth.ombre.n} · adaptatif ${synth.ombre.adaptatif}/${synth.ombre.n}`, color: '#9fb6d8', font: '500 19px Inter, sans-serif' },
  ], { fontSize: 20, accent: '#3df2ff', scale: 0.0028 });
  synthH.position.set(0.0, 3.15, CONV_Z + 0.4);
  layers.labels.add(synthH);
  if (DATA.tum) {
    const tumCard = document.createElement('div');
    tumCard.className = 'metric';
    tumCard.style.marginTop = '8px';
    tumCard.innerHTML = `<b>TUM RGB-D · ${DATA.tum.sequence}</b><span style="color:#9fb6d8;font-size:12px">${DATA.tum.frames_processed} trames · ORB moy. ${DATA.tum.mean_orb_keypoints} pts · H moy. ${DATA.tum.mean_entropy_bits} bits</span>`;
    $('m5Metrics').after(tumCard);
  }
  $('qrRaw').title = `Trame brute : ${sceneM.decodage_brut_sur_trame}/${sceneM.frames_avec_qr}`;
  $('qrRect').title = `Après redressement : ${sceneM.decodage_apres_redressement}/${sceneM.frames_avec_qr} · adaptatif : ${sceneM.decodage_redresse_adaptatif}/${sceneM.frames_avec_qr}`;
  return { sceneM, synth };
}
const qrPanel = buildPanels();

/* ------------------------------------------------------------------ */
/* Contrôles : lecture, couches, caméras, modales                     */
/* ------------------------------------------------------------------ */
let frameF = 140;               // démarrage sur la scène d'intrusion (démo)
let playing = true;
let speed = 1;
let autoRotate = false;
const slider = $('timeline');
slider.max = N - 1;
slider.value = Math.floor(frameF);
$('btnPlay').textContent = '⏸ Pause';

$('btnPlay').onclick = () => {
  playing = !playing;
  $('btnPlay').textContent = playing ? '⏸ Pause' : '▶ Lecture';
};
slider.oninput = () => { frameF = parseFloat(slider.value); playing = false; $('btnPlay').textContent = '▶ Lecture'; };
$('speed').onchange = (e) => { speed = parseFloat(e.target.value); };

document.querySelectorAll('.toggles input[data-layer]').forEach((cb) => {
  cb.onchange = () => { layers[cb.dataset.layer].visible = cb.checked; };
});

const CAM_PRESETS = {
  global: { pos: [9.0, 6.6, 9.6], target: [0, 0.7, 0.3] },
  agv: { pos: [2.6, 2.4, 6.4], target: [-0.1, 0.4, 2.2] },
  conveyor: { pos: [0.3, 3.2, 2.4], target: [0, 1.1, -2.8] },
  bin: { pos: [-2.5, 2.6, 5.6], target: [BIN_WORLD.x, 0.55, BIN_WORLD.z] },
  zone: { pos: [3.0, 2.9, 6.2], target: [ZONE_WORLD.x, 0.8, ZONE_WORLD.z] },
};
document.querySelectorAll('button[data-cam]').forEach((btn) => {
  btn.onclick = () => {
    const p = CAM_PRESETS[btn.dataset.cam];
    camera.position.set(...p.pos);
    controls.target.set(...p.target);
    controls.update();
  };
});
$('btnRotate').onclick = () => {
  autoRotate = !autoRotate;
  controls.autoRotate = autoRotate;
  controls.autoRotateSpeed = 0.8;
  $('btnRotate').style.borderColor = autoRotate ? 'var(--cyan)' : '';
};
$('btnPanels').onclick = () => {
  $('app').classList.toggle('panels-hidden');
  $('btnPanels').style.borderColor = $('app').classList.contains('panels-hidden') ? 'var(--cyan)' : '';
};
if (window.innerWidth < 700) {
  // sur un panneau etroit, on masque les panneaux pour laisser la scene 3D lisible
  $('app').classList.add('panels-hidden');
  $('btnPanels').style.borderColor = 'var(--cyan)';
}

const modal = $('modal');
function openModal(src, caption) {
  $('modalImg').src = src;
  $('modalCaption').textContent = caption;
  modal.classList.remove('hidden');
}
$('modalClose').onclick = () => modal.classList.add('hidden');
modal.onclick = (e) => { if (e.target === modal) modal.classList.add('hidden'); };
$('btnConfHog').onclick = () => openModal(DATA.m5.hog.confusion,
  `Matrice de confusion — HOG + LinearSVC (COIL-100, split angles pairs/impairs) : accuracy ${(DATA.m5.hog.accuracy * 100).toFixed(1)} %, F1 macro ${(DATA.m5.hog.f1 * 100).toFixed(1)} %`);
$('btnConfBovw').onclick = () => openModal(DATA.m5.bovw.confusion,
  `Matrice de confusion — BoVW (ORB + KMeans K=64) + histogramme HSV + LinearSVC : accuracy ${(DATA.m5.bovw.accuracy * 100).toFixed(1)} %, F1 macro ${(DATA.m5.bovw.f1 * 100).toFixed(1)} %`);
$('btnPlanche').onclick = () => openModal(DATA.images.planche,
  'Planche comparative M1 → M6 sur la trame 180 : masque HSV, histogramme/entropie, CLAHE, Black-Hat, Canny/Hough/ORB/QR, Otsu/adaptatif, distanceTransform, watershed, GrabCut, HOG+SVM, MOG2 et flot de Farneback.');
$('btnAnnot').onclick = () => openModal(DATA.images.annotated,
  `Image annotée (trame 180) — interception de zone : ${DATA.emergency.count} trames en arrêt d'urgence virtuel (trames ${DATA.emergency.start} à ${DATA.emergency.end}).`);

/* ------------------------------------------------------------------ */
/* Mise à jour de la scène à chaque trame                             */
/* ------------------------------------------------------------------ */
function samplePath(t) {
  const p = Math.min(0.99999, Math.max(0, t)) * (pathPts.length - 1);
  const i = Math.floor(p), f = p - i;
  const a = pathPts[i], b = pathPts[Math.min(pathPts.length - 1, i + 1)];
  return {
    x: a.x + (b.x - a.x) * f, z: a.z + (b.z - a.z) * f,
    tx: b.x - a.x, tz: b.z - a.z,
  };
}
function operatorPos(f) {
  const [f0, f1] = DATA.operator_frames;
  if (f < f0 || f > f1) return null;
  if (f < f0 + 32) return 680 + (520 - 680) * ((f - f0) / 32);
  if (f <= f1 - 32) return 520;
  return 520 + (700 - 520) * ((f - (f1 - 32)) / 32);
}

const live = {
  dx: $('liveDx'), dpsi: $('liveDpsi'), ent: $('liveEntropy'), flow: $('liveFlow'),
  qr: $('liveQr'), qrRaw: $('qrRaw'), qrRect: $('qrRect'),
  zoneState: $('liveZoneState'), zonePx: $('liveZonePx'), zoneFill: $('zoneBarFill'), zoneBox: $('zoneBox'),
  banner: $('emergencyBanner'), frameLabel: $('frameLabel'),
};
let lastQrLed = {};

function setTextGrow(el, text, extra) {
  if (el._v !== text) { el.textContent = text; el._v = text; }
  if (extra !== undefined && el._cls !== extra) { el.className = extra; el._cls = extra; }
}

function updateScene(f, frameTime) {
  const tl = DATA.timeline[f];
  const emerg = tl.emergency;

  // ---- AGV : suit le chemin, dérive latérale = Δx mesuré (M3) ----
  const t = f / (N - 1);
  const s = samplePath(t);
  const len = Math.hypot(s.tx, s.tz) || 1;
  const tx = s.tx / len, tz = s.tz / len;
  const nx = -tz, nz = tx;
  const lat = THREE.MathUtils.clamp(tl.delta_x * 0.0075, -0.55, 0.55);
  agv.position.set(s.x + nx * lat, 0.02, s.z + nz * lat);
  agv.rotation.y = Math.atan2(tx, tz) + THREE.MathUtils.degToRad(tl.delta_psi) * 0.45;
  const dist = frameTime * 2.2;
  wheels.forEach((w) => { w.rotation.x = dist; });
  agv.userData.lat = lat;

  // ---- Convoyeur + colis + étiquettes QR ----
  cartons.forEach((c, i) => {
    const px = ((f * 2.2 + i * 360 + 40) % 900) - 150 + 59;
    const wx = (px - 320) * CONV_PX;
    c.visible = wx > -6.2 && wx < 6.2;
    c.position.set(wx, 0.82, CONV_Z);
    const decoded = tl.qr_payload === c.userData.payload;
    const ledCol = decoded ? 0x35ff8a : 0x333a48;
    c.userData.led.material.color.setHex(ledCol);
    c.userData.led.material.emissive.setHex(decoded ? 0x1fbf62 : 0x111318);
    c.userData.led.material.emissiveIntensity = decoded ? 2.2 : 0.8;
    if (lastQrLed[c.userData.payload] !== decoded) {
      lastQrLed[c.userData.payload] = decoded;
      const tmpLines = [
        { text: c.userData.payload, color: decoded ? '#6dff9b' : '#ffd23d' },
        { text: decoded ? 'QR décodé ✓ (M3/M4)' : 'QR en attente de décodage…', color: decoded ? '#6dff9b' : '#9fb6d8', font: '500 19px Inter, sans-serif' },
      ];
      setLabelText(c.userData.lab, tmpLines);
    }
  });

  // ---- Bac : anneau prioritaire + pince ----
  const pulse = 1 + 0.08 * Math.sin(frameTime * 4.2);
  binObjects.forEach((b) => {
    if (b.ring) { b.ring.scale.setScalar(pulse); b.ring.material.color.setHex(emerg ? 0xff5d6a : 0x3df2ff); }
  });
  // cycle de préhension (120 trames)
  let gy = 1.78, finger = 0.2, carrying = false;
  const a = (f % 120) / 120;
  if (!emerg) {
    if (a < 0.22) gy = THREE.MathUtils.lerp(1.78, 0.92, a / 0.22);
    else if (a < 0.36) { gy = 0.92; finger = THREE.MathUtils.lerp(0.2, 0.115, (a - 0.22) / 0.14); }
    else if (a < 0.58) { gy = 0.92; finger = 0.115; }
    else if (a < 0.82) { gy = THREE.MathUtils.lerp(0.92, 1.62, (a - 0.58) / 0.24); finger = 0.115; carrying = true; }
    else { gy = THREE.MathUtils.lerp(1.62, 1.78, (a - 0.82) / 0.18); finger = THREE.MathUtils.lerp(0.115, 0.2, (a - 0.82) / 0.18); }
  }
  gripper.position.y = gy;
  fingerL.position.x = -finger; fingerR.position.x = finger;
  beacon.material.emissiveIntensity = emerg ? 1.5 + Math.sin(frameTime * 12) * 1.3 : 0.25;
  beacon.material.color.setHex(emerg ? 0xff2030 : 0x330000);
  // l'objet prioritaire est soulevé pendant la phase de transport
  const prioMesh = binObjects.find((b) => b.data.priority);
  if (prioMesh) {
    const lift = carrying ? Math.max(0, gy - 0.92) : 0;
    prioMesh.group.position.y = prioMesh.baseY + lift;
  }

  // ---- Zone d'exclusion + opérateur ----
  const opx = operatorPos(f);
  if (opx !== null && opx < 700) {
    operator.visible = true;
    operator.position.set(ZONE_WORLD.x + (opx - 520) * PX, 0, ZONE_WORLD.z + 0.02);
    operator.rotation.y = (f > DATA.operator_frames[0] && f < DATA.operator_frames[0] + 32) ? -Math.PI / 2 : (f > DATA.operator_frames[1] - 32 ? Math.PI / 2 : 0);
    operator.position.y = Math.abs(Math.sin(frameTime * 6)) * 0.025;
  } else {
    operator.visible = false;
  }
  const ePulse = 0.5 + 0.5 * Math.sin(frameTime * 7);
  zoneVolMat.opacity = emerg ? 0.14 + 0.12 * ePulse : 0.05;
  zoneVolMat.color.setHex(emerg ? 0xff1f35 : 0xff5060);
  zoneEdges.material.opacity = emerg ? 0.95 : 0.55;
  postMat.emissiveIntensity = emerg ? 1.4 + ePulse * 1.2 : 0.5;
  pZone.intensity = emerg ? 30 + ePulse * 22 : 10;

  // ---- HUD ----
  setTextGrow(live.dx, `${tl.delta_x >= 0 ? '+' : ''}${tl.delta_x.toFixed(1)} px`);
  setTextGrow(live.dpsi, `${tl.delta_psi >= 0 ? '+' : ''}${tl.delta_psi.toFixed(1)}°`);
  setTextGrow(live.ent, `${tl.entropy.toFixed(2)} bits`);
  setTextGrow(live.flow, `${tl.flow_mag.toFixed(2)} px`);
  setTextGrow(live.qr, tl.qr_payload || '—');
  if (tl.qr_payload) {
    setTextGrow(live.qrRaw, tl.qr_raw_ok ? 'brut ✓' : 'brut ✗', 'tag ' + (tl.qr_raw_ok ? 'good' : 'bad'));
    setTextGrow(live.qrRect, tl.qr_adapt_ok ? 'redressé + adaptatif ✓' : (tl.qr_rect_ok ? 'redressé ✓ (Otsu)' : 'redressé ✗'), 'tag ' + ((tl.qr_rect_ok || tl.qr_adapt_ok) ? 'good' : 'bad'));
  } else {
    setTextGrow(live.qrRaw, `brut ${qrPanel.sceneM.decodage_brut_sur_trame}/${qrPanel.sceneM.frames_avec_qr}`, 'tag');
    setTextGrow(live.qrRect, `redressé ${qrPanel.sceneM.decodage_apres_redressement}/${qrPanel.sceneM.frames_avec_qr}`, 'tag good');
  }
  setTextGrow(live.zoneState, emerg ? 'ARRÊT D\'URGENCE' : 'SÛR');
  setTextGrow(live.zonePx, `${tl.intruder_px} px dans la zone (seuil 450 px)`);
  live.zoneFill.style.width = `${Math.min(100, tl.intruder_px / 25).toFixed(0)}%`;
  live.zoneBox.classList.toggle('danger', !!emerg);
  live.banner.classList.toggle('show', !!emerg);
  live.frameLabel.textContent = `Trame ${String(f).padStart(3, '0')} / ${N - 1}`;
  if (slider.value !== String(f) && document.activeElement !== slider) slider.value = f;
}

/* ------------------------------------------------------------------ */
/* Boucle d'animation                                                 */
/* ------------------------------------------------------------------ */
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.1, clock.getDelta());
  if (playing) {
    frameF += dt * FPS * speed;
    if (frameF >= N) frameF = 0;
    slider.value = Math.floor(frameF);
  }
  const f = Math.min(N - 1, Math.floor(frameF));
  updateScene(f, frameF / FPS);
  controls.update();
  renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// état initial
updateScene(Math.floor(frameF), frameF / FPS);
animate();

// exposé pour debug
window.__viewer = { scene, camera, controls, DATA };
