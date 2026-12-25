"use strict";
const q = id => document.getElementById(id);
const CARD = q("result");
const VOXELS = 32 * 64 * 80;
const OVERLAY_MARKER_SIZE = 3;
const CAMERA_CUBE_EDGE = .02;
const OVERLAY_RED = [255, 58, 55];
const COLORS = [new THREE.Color(0x0), new THREE.Color(0x48ba99), new THREE.Color(0xf6a449)];
const SEMANTIC = [
  ["地面", [72, 186, 153]], ["墙与固定结构", [100, 172, 238]],
  ["家具与设备", [246, 164, 73]], ["散放物品", [224, 125, 202]]
];
const SEMANTIC_COLORS = SEMANTIC.map(([, rgb]) => new THREE.Color(`rgb(${rgb.join(",")})`));
const camera = new THREE.PerspectiveCamera(39, 1, .03, 30);
const cube = new THREE.BoxGeometry(.0285, .0285, .0285);
const material = new THREE.MeshLambertMaterial();
const transform = new THREE.Matrix4();
const defaultOrbit = {yaw: .55, pitch: .58, radius: 4.25};
let orbit = {...defaultOrbit};
let modelInfo, fov, rays, overlayProjection, leftCamera, packet, last = 0, playing = false, command = 0;
let baseProjection, activeProjection;
let cards = [], needsDraw = 0;
let recordings = [], cursor = 0, recordingTimer;
let recordingStatus = {}, statusTimer;
let recordingRequest = Promise.resolve(), liveCommand = Promise.resolve();

function decode(data) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(data);
  const bytes = atob(data);
  const output = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) output[i] = bytes.charCodeAt(i);
  return output;
}

async function api(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.message);
  return result;
}

function status(state, message) {
  q("status").dataset.state = state;
  q("status").textContent = message;
}

function chooseModels() {
  const value = q("models").value;
  return [value];
}

function useProjection(data) {
  const key = JSON.stringify(data.camera);
  if (activeProjection === key) return;
  fov = decode(data.fov);
  rays = buildLeftCameraRays(data.camera);
  overlayProjection = buildOverlayProjection(data.camera);
  leftCamera = makeLeftCamera(data.camera);
  activeProjection = key;
}

async function refreshInfo() {
  const data = await api("/api/info");
  baseProjection = {camera: data.camera, fov: data.fov};
  useProjection(baseProjection);
  q("device").textContent = data.device === "cuda" ? "本地 CUDA 推理" : "本地 CPU 推理";
  const current = q("models").value;
  modelInfo = data.models;
  const options = Object.entries(modelInfo).map(([key, info]) => {
    const option = new Option(info.label + (info.ready ? "" : "（缺少权重）"), key);
    option.disabled = !info.ready;
    return option;
  });
  q("models").replaceChildren(...options);
  if ([...q("models").options].some(option => option.value === current && !option.disabled)) {
    q("models").value = current;
  }
  updateControls();
}

function selectedRecording() {
  return recordings.find(item => item.id === q("recordings").value);
}

function recordingReady() {
  const keys = chooseModels();
  return keys.every(key => recordingStatus[key]?.state === "ready");
}

function updateControls() {
  const isRecording = q("source").value === "recording";
  const recording = selectedRecording();
  q("camera").disabled = q("source").value !== "camera";
  q("recording-controls").hidden = !isRecording;
  q("start").textContent = isRecording ? "播放录像" : "开始预览";
  q("stop").textContent = isRecording ? "暂停" : "停止";
  const ready = isRecording && recording && recordingReady();
  q("start").disabled = ![...q("models").options].some(option => !option.disabled) ||
    (isRecording && (!ready || playing));
  q("stop").disabled = isRecording && !playing;
  if (isRecording && recording) {
    q("recording-frame").max = recording.frames - 1;
    q("recording-frame").value = cursor;
    q("recording-prev").disabled = !ready || cursor === 0;
    q("recording-next").disabled = !ready || cursor >= recording.frames - 1;
    q("recording-frame").disabled = !ready;
    q("recording-position").textContent = `${cursor + 1} / ${recording.frames} 帧 · ${(cursor / recording.fps).toFixed(2)} 秒`;
    const statuses = chooseModels().map(key => ({...recordingStatus[key], label: modelInfo?.[key]?.label ?? key}));
    q("recording-prepare").disabled = !statuses.some(({state}) => state === "idle" || state === "error");
    q("recording-progress").textContent = statuses.map(({label, state, done, total}) => {
      const detail = {ready: "可播放", running: `推理 ${done}/${total}`, queued: "排队中",
        idle: "待推理", error: "推理失败"}[state] ?? "检查中";
      return `${label} · ${detail}`;
    }).join(" ｜ ");
  }
}

async function refreshRecordings() {
  const data = await api("/api/recordings");
  recordings = data.recordings;
  const options = recordings.map(item => new Option(item.label, item.id));
  q("recordings").replaceChildren(...options);
  q("source").querySelector('[value="recording"]').disabled = !recordings.length;
}

function draw() {
  if (needsDraw) return;
  needsDraw = requestAnimationFrame(() => {
    needsDraw = 0;
    for (const card of cards) {
      if (!card.renderer || !card.worldVisible) continue;
      const w = card.world.clientWidth, h = card.world.clientHeight;
      if (!w || !h) continue;
      const {yaw, pitch, radius} = orbit;
      camera.aspect = w / h;
      const dist = radius * Math.max(1, 1 / camera.aspect);
      camera.position.set(dist * Math.cos(pitch) * Math.sin(yaw), dist * Math.sin(pitch),
                          -.96 + dist * Math.cos(pitch) * Math.cos(yaw));
      camera.lookAt(0, 0, -.96);
      camera.updateProjectionMatrix();
      if (card.width !== w || card.height !== h) {
        card.renderer.setSize(w, h, false);
        card.width = w;
        card.height = h;
      }
      card.renderer.render(card.scene, camera);
    }
  });
}

const resize = new ResizeObserver(draw);
const worldVisibility = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const card = cards.find(item => item.world === entry.target);
    if (card) card.worldVisible = entry.isIntersecting;
  }
  draw();
});

function setupWorld(card) {
  try {
    card.renderer = new THREE.WebGLRenderer({antialias: true, powerPreference: "high-performance"});
  } catch {
    card.world.textContent = "WebGL 不可用，请查看右侧 BEV。";
    return;
  }
  card.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  const canvas = card.renderer.domElement;
  card.world.append(canvas);
  card.scene = new THREE.Scene();
  card.scene.background = new THREE.Color(0x172b28);
  card.scene.add(new THREE.HemisphereLight(0xffffff, 0x6c8076, 1.8));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(-2, 4, 3);
  card.scene.add(sun);
  const grid = new THREE.GridHelper(2.4, 8, 0x709189, 0x3b5d52);
  grid.position.set(0, -.48, -.96);
  grid.scale.z = .8;
  card.scene.add(grid);
  const edge = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(2.4, .96, 1.92)),
    new THREE.LineBasicMaterial({color: 0x5e8476})
  );
  edge.position.z = -.96;
  card.scene.add(edge);
  card.scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), new THREE.Vector3(0, 0, 0),
                                       .26, 0xd7eee4, .07, .036));
  let drag;
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    drag = [event.clientX, event.clientY];
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag) return;
    orbit.yaw -= (event.clientX - drag[0]) * .009;
    orbit.pitch = Math.max(.08, Math.min(1.56, orbit.pitch + (event.clientY - drag[1]) * .008));
    drag = [event.clientX, event.clientY];
    draw();
  });
  canvas.addEventListener("lostpointercapture", () => { drag = null; });
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    orbit.radius = Math.max(1.3, Math.min(8, orbit.radius * Math.exp(event.deltaY * .001)));
    draw();
  }, {passive: false});
  resize.observe(card.world);
  worldVisibility.observe(card.world);
}

function disposeCards() {
  for (const card of cards) {
    resize.unobserve(card.world);
    worldVisibility.unobserve(card.world);
    card.mesh?.dispose();
    card.renderer?.dispose();
    card.renderer?.forceContextLoss();
    card.cameraCubes?.mesh?.dispose();
    card.cameraCubes?.renderer.dispose();
    card.cameraCubes?.renderer.forceContextLoss();
  }
  q("results").replaceChildren();
  cards = [];
}

function makeCard(key) {
  const content = CARD.content.cloneNode(true);
  const section = content.querySelector("article");
  section.querySelector("h3").textContent = modelInfo[key].label;
  const legend = section.querySelector(".semantic-legend");
  if (modelInfo[key].semantic) {
    for (const [label, rgb] of SEMANTIC) {
      const item = document.createElement("span");
      const swatch = document.createElement("b");
      swatch.textContent = "■";
      swatch.style.color = `rgb(${rgb.join(",")})`;
      item.append(swatch, label);
      legend.append(item);
    }
  }
  const card = {
    key, world: section.querySelector(".world"), img: section.querySelector(".depth img"),
    probe: section.querySelector(".probe"), scale: section.querySelector(".depth-scale b:last-child"),
    bev: section.querySelector(".bev canvas"), info: section.querySelector(".model-head small"),
    count: section.querySelector(".voxel-count"), legend,
    cameraComparison: section.querySelector(".camera-comparison"),
    cameraOriginal: section.querySelector(".camera-original"),
    cameraBackground: section.querySelector(".camera-background"),
    overlay: section.querySelector(".camera-markers"),
    cubeCanvas: section.querySelector(".camera-cubes"),
    cubeError: section.querySelector(".camera-cubes-error")
  };
  card.img.addEventListener("pointermove", event => {
    const box = card.img.getBoundingClientRect();
    const x = Math.min(159, Math.max(0, Math.floor((event.clientX - box.left) / box.width * 160)));
    const y = Math.min(89, Math.max(0, Math.floor((event.clientY - box.top) / box.height * 90)));
    const depth = card.depth?.[y * 160 + x];
    card.probe.textContent = depth ? `${(depth / 1000).toFixed(2)} m` : "该位置无有效深度";
  });
  card.img.addEventListener("pointerleave", () => { card.probe.textContent = "移动鼠标查看距离"; });
  q("results").append(content);
  setupWorld(card);
  return card;
}

function showSemantic(card) {
  return card.semantic && q("semantic-color").checked && !q("uniform-color").checked;
}

function voxelComparison() {
  return q("view-mode").value === "voxels";
}

function makeLeftCamera({K_rectified, image_size}) {
  const [[fx, , cx], [, fy, cy]] = K_rectified;
  const [width, height] = image_size;
  const near = .01, far = 3;
  // Three.js 镜头朝 -Z，主点由标定决定，使用非对称视锥。
  const view = new THREE.PerspectiveCamera();
  view.projectionMatrix.makePerspective(-cx * near / fx, (width - cx) * near / fx,
    cy * near / fy, -(height - cy) * near / fy, near, far);
  view.projectionMatrixInverse.copy(view.projectionMatrix).invert();
  return view;
}

const projectedCube = new THREE.BoxGeometry(CAMERA_CUBE_EDGE, CAMERA_CUBE_EDGE, CAMERA_CUBE_EDGE);
const faceNormals = projectedCube.getAttribute("normal");
const faceColors = new Float32Array(faceNormals.count * 3);
const faceColor = new THREE.Color();
for (let i = 0; i < faceNormals.count; i++) {
  const side = faceNormals.getX(i);
  const up = faceNormals.getY(i);
  const rgb = up > 0 ? 0xff6653 : up < 0 ? 0xb71c14 :
    side > 0 ? 0xcc281e : side < 0 ? 0xe6372a : 0xff3527;
  faceColor.setHex(rgb).toArray(faceColors, i * 3);
}
projectedCube.setAttribute("color", new THREE.BufferAttribute(faceColors, 3));
const projectedMaterial = new THREE.MeshBasicMaterial({vertexColors: true});

function setVoxelTranslation(index) {
  const lateral = index % 80;
  const forward = Math.floor(index / 80) % 64;
  const height = Math.floor(index / 5120);
  transform.makeTranslation(1.2 - (lateral + .5) * .03, (height + .5) * .03 - .48, -(forward + .5) * .03);
}

function renderCameraCubes(card, hits, showFloor, onlyVisible) {
  if (!card.cameraCubes && !card.cubeError.hidden) return;
  if (!card.cameraCubes) {
    try {
      const renderer = new THREE.WebGLRenderer({canvas: card.cubeCanvas, alpha: true, antialias: true});
      renderer.setSize(card.cubeCanvas.width, card.cubeCanvas.height, false);
      card.cameraCubes = {renderer, scene: new THREE.Scene(), mesh: null};
    } catch {
      card.cubeError.hidden = false;
      return;
    }
  }
  const layer = card.cameraCubes;
  if (!layer.mesh) {
    // 每条可见射线最多提供一个实例，GPU 深度测试处理方块遮挡。
    layer.mesh = new THREE.InstancedMesh(projectedCube, projectedMaterial, hits.length);
    layer.mesh.frustumCulled = false;
    layer.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    layer.scene.add(layer.mesh);
  }
  const surface = card.surface ??= visibleSurface(card.voxels, hits);
  let count = 0;
  for (let index = 0; index < surface.length; index++) {
    if (!surface[index] || (onlyVisible && !fov[index]) || (!showFloor && card.voxels[index] === 1)) continue;
    setVoxelTranslation(index);
    layer.mesh.setMatrixAt(count++, transform);
  }
  layer.mesh.count = count;
  layer.mesh.instanceMatrix.needsUpdate = true;
  layer.renderer.render(layer.scene, leftCamera);
}

function updateCameraOverlay(card) {
  const comparison = voxelComparison();
  const enabled = comparison || q("camera-overlay").checked;
  card.cameraComparison.hidden = !enabled;
  card.overlay.hidden = comparison;
  card.cubeCanvas.hidden = !comparison;
  if (!comparison) card.cubeError.hidden = true;
  if (!enabled || !packet || !card.voxels) return;
  for (const img of [card.cameraOriginal, card.cameraBackground]) {
    if (img.getAttribute("src") !== packet.left) img.src = packet.left;
  }
  const hits = card.rayHits ??= firstOccupiedAlongRays(card.voxels, rays);
  const showFloor = q("floor").checked, onlyVisible = q("visible").checked;
  if (comparison) {
    renderCameraCubes(card, hits, showFloor, onlyVisible);
    return;
  }
  const markers = card.markers ??= visibleOverlayMarkers(hits, overlayProjection);
  const semanticColor = showSemantic(card);
  const markerSize = OVERLAY_MARKER_SIZE;
  const {width, height} = card.overlay;
  const ctx = card.overlay.getContext("2d");
  const image = ctx.createImageData(width, height);
  for (const {index, x, y} of markers) {
    if ((onlyVisible && !fov[index]) || (!showFloor && card.voxels[index] === 1)) continue;
    const color = semanticColor ? SEMANTIC[card.semantic[index]][1] : OVERLAY_RED;
    const left = Math.round(x - (markerSize - 1) / 2);
    const top = Math.round(y - (markerSize - 1) / 2);
    for (let row = Math.max(0, top); row < Math.min(height, top + markerSize); row++) {
      for (let col = Math.max(0, left); col < Math.min(width, left + markerSize); col++) {
        const pixel = (row * width + col) * 4;
        image.data.set(color, pixel);
        image.data[pixel + 3] = 153;
      }
    }
  }
  ctx.putImageData(image, 0, 0);
}

function updateOccupancy(card) {
  const data = card.voxels;
  if (voxelComparison() || !data) return;
  const showFloor = q("floor").checked, onlyVisible = q("visible").checked;
  const uniformColor = q("uniform-color").checked;
  const semanticColor = showSemantic(card);
  card.legend.hidden = !semanticColor;
  const surface = q("surface").checked ?
    (card.surface ??= visibleSurface(data, card.rayHits ??= firstOccupiedAlongRays(data, rays))) : null;
  const plane = new Uint8Array(64 * 80), hits = [];
  const semanticPlane = semanticColor ? new Uint8Array(plane.length) : null;
  let occupied = 0;
  for (let i = 0; i < VOXELS; i++) {
    if (onlyVisible && !fov[i]) continue;
    const c = data[i];
    if (c === 1 && !showFloor) continue;
    if (c) {
      occupied++;
      if (surface && !surface[i]) continue;
      hits.push(i);
    }
    const col = i % 5120;
    if (c + 1 >= plane[col]) {
      plane[col] = c + 1;
      if (semanticPlane && c) semanticPlane[col] = card.semantic[i];
    }
  }
  card.count.textContent = `3D OCC · 显示 ${hits.length.toLocaleString()} / ${occupied.toLocaleString()} 个体素`;
  const colors = [[28,49,44], [94,126,113], [72,186,153], [246,164,73]];
  if (uniformColor) colors[2] = colors[3];
  const ctx = card.bev.getContext("2d");
  const bg = ctx.createImageData(80, 64);
  for (let i = 0; i < 5120; i++) {
    const dst = (5119 - i) * 4;
    bg.data.set(semanticPlane && plane[i] > 1 ? SEMANTIC[semanticPlane[i]][1] : colors[plane[i]], dst);
    bg.data[dst + 3] = 255;
  }
  ctx.putImageData(bg, 0, 0);
  if (!card.renderer) return;
  if (!card.mesh || card.capacity < hits.length) {
    if (card.mesh) {
      card.scene.remove(card.mesh);
      card.mesh.dispose();
    }
    card.capacity = Math.max(8192, hits.length * 2);
    card.mesh = new THREE.InstancedMesh(cube, material, card.capacity);
    card.mesh.frustumCulled = false;
    card.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    card.scene.add(card.mesh);
  }
  card.mesh.count = hits.length;
  hits.forEach((i, slot) => {
    setVoxelTranslation(i);
    card.mesh.setMatrixAt(slot, transform);
    const color = semanticColor ? SEMANTIC_COLORS[card.semantic[i]] : COLORS[uniformColor ? 2 : data[i]];
    card.mesh.setColorAt(slot, color);
  });
  card.mesh.instanceMatrix.needsUpdate = true;
  if (card.mesh.instanceColor) card.mesh.instanceColor.needsUpdate = true;
}

function updateDepth() {
  if (voxelComparison() || !packet) return;
  const mode = q("depth-mode").value;
  for (const [i, card] of cards.entries()) {
    const model = packet.models[i];
    const selected = model[mode] ? mode : "depth";
    card.img.src = model[selected];
    card.depth = new Uint16Array(decode(model[selected + "_mm"]).buffer);
    card.scale.textContent = selected === "depth" ? "4 m" : "1.92 m";
    card.probe.textContent = selected !== mode ? "32 桶模型显示双目深度" : "移动鼠标查看距离";
  }
}

function updateVoxelVolume(card) {
  card.voxels = q("filter-isolated").checked ?
    (card.filteredVoxels ??= removeIsolatedObstacles(card.rawVoxels)) : card.rawVoxels;
  // 首次命中、可见表面和投影都必须基于当前过滤设置重新计算。
  card.rayHits = null;
  card.markers = null;
  card.surface = null;
}

function render(data, updatesPerSecond) {
  useProjection(data.camera ? data : baseProjection);
  packet = data;
  if (cards.map(card => card.key).join() !== packet.models.map(model => model.key).join()) {
    disposeCards();
    cards = packet.models.map(model => makeCard(model.key));
  }
  q("left").src = packet.left;
  q("right").src = packet.right;
  if (packet.recording) {
    const {frame, frames, fps} = packet.recording;
    const rate = updatesPerSecond ? ` · 播放 ${updatesPerSecond.toFixed(1)} FPS` : "";
    q("fps").textContent = `同步录像 · 第 ${frame + 1} / ${frames} 帧 · 源 ${Number(fps.toFixed(2))} FPS${rate}`;
  } else {
    q("fps").textContent = packet.source === "sample" ? "本地实拍样例 · 静态" :
      (packet.fps ? `${packet.fps} FPS · ` : "") + "实时 · 640 × 360 / 眼";
  }
  packet.models.forEach((model, i) => {
    const card = cards[i];
    card.rawVoxels = decode(model.occ);
    card.filteredVoxels = null;
    card.semantic = model.semantic ? decode(model.semantic) : null;
    updateVoxelVolume(card);
    updateOccupancy(card);
    updateCameraOverlay(card);
    card.info.textContent = `最佳权重 · 第 ${model.epoch} 轮 · ${model.ms} ms`;
  });
  q("semantic-option").hidden = !cards.some(card => card.semantic);
  q("semantic-color").disabled = q("uniform-color").checked;
  updateDepth();
  draw();
}

async function poll(token) {
  try {
    const data = await api(`/api/frame?after=${last}`);
    if (!playing || token !== command) return;
    status(data.state, data.message);
    if (data.packet) {
      last = data.packet.sequence;
      render(data.packet);
    }
    if (data.state !== "error" && data.state !== "idle" &&
        (data.state !== "sample" || !packet)) setTimeout(() => poll(token), 75);
  } catch (error) {
    if (token === command) status("error", error.message);
  }
}

function clearFrame() {
  packet = null;
  last = 0;
  disposeCards();
  q("semantic-option").hidden = true;
  q("left").removeAttribute("src");
  q("right").removeAttribute("src");
  q("fps").textContent = "等待画面";
}

async function checkRecording(token, prepare = false, autoplay = false) {
  const recording = selectedRecording();
  const models = chooseModels();
  const route = prepare ? "prepare" : "status";
  if (!recording || models.some(key => !modelInfo?.[key]?.ready)) return;
  try {
    const statusByModel = await api(`/api/recording/${route}`, {id: recording.id, models});
    if (token !== command) return;
    recordingStatus = statusByModel;
    updateControls();
    if (recordingReady()) {
      if (autoplay) await start();
      else await showRecordingFrame(token, cursor);
      return;
    }
    const jobs = Object.values(recordingStatus);
    const failure = jobs.find(job => job.state === "error");
    if (jobs.some(job => job.state === "running" || job.state === "queued")) {
      status("starting", "整段录像推理中");
      statusTimer = setTimeout(() => checkRecording(token, false, autoplay), 1000);
    } else {
      status(failure ? "error" : "idle", failure?.message ?? "推理完成后可播放整段录像");
    }
  } catch (error) {
    if (token === command) status("error", error.message);
  }
}

function cancelPlayback() {
  clearTimeout(recordingTimer);
  clearTimeout(statusTimer);
  playing = false;
  return ++command;
}

function submitLive(path, payload) {
  const request = liveCommand.then(() => api(path, payload));
  liveCommand = request.catch(() => {});
  return request;
}

function cachedFrame(recording, frame, models) {
  return api("/api/recording/frame", {id: recording.id, frame, models});
}

function showRecordingFrame(token, frame, playback = null) {
  const recording = selectedRecording();
  if (!recording) return;
  const previousRequest = recordingRequest;
  recordingRequest = (async () => {
    await previousRequest;
    await liveCommand;
    if (token !== command) return;
    const startTime = performance.now();
    if (playback && playback.startedAt !== null) {
      // 跟随录像时钟。读取同一帧号的左右图和预测，避免显示内容错位。
      const elapsed = startTime - playback.startedAt;
      const dueFrame = playback.anchorFrame + Math.floor(elapsed * recording.fps / 1000);
      frame = Math.min(recording.frames - 1, Math.max(frame, dueFrame));
    }
    try {
      const models = playback?.models ?? chooseModels();
      let pending;
      if (playback) {
        // 短预读队列只保存即将播放的帧，暂停后不再发出新请求。
        const buffer = playback.buffer;
        for (const previous of buffer.keys()) {
          if (previous < frame) buffer.delete(previous);
        }
        for (let next = frame; next < Math.min(frame + 8, recording.frames); next++) {
          if (!buffer.has(next)) {
            buffer.set(next, cachedFrame(recording, next, models).catch(error => ({error})));
          }
        }
        pending = buffer.get(frame);
      } else {
        pending = cachedFrame(recording, frame, models);
      }
      const data = await pending;
      if (data.error) throw data.error;
      if (token !== command) return;
      cursor = data.recording.frame;
      let updatesPerSecond;
      if (playback) {
        const now = performance.now();
        if (playback.startedAt === null) playback.startedAt = now;
        playback.updates.push(now);
        if (playback.updates.length > 12) playback.updates.shift();
        const elapsed = now - playback.updates[0];
        if (elapsed > 0) updatesPerSecond = (playback.updates.length - 1) * 1000 / elapsed;
      }
      render(data, updatesPerSecond);
      if (playing && cursor + 1 < recording.frames) {
        status("live", "录像播放中");
        const next = cursor + 1;
        const interval = 1000 / recording.fps;
        const dueTime = playback.startedAt + (next - playback.anchorFrame) * interval;
        recordingTimer = setTimeout(() => showRecordingFrame(token, next, playback),
          Math.max(0, dueTime - performance.now()));
      } else {
        status("idle", playing ? "录像已播放完毕" : "录像已暂停");
        playing = false;
      }
      updateControls();
    } catch (error) {
      if (token === command) {
        playing = false;
        updateControls();
        status("error", error.message);
      }
    }
  })();
  return recordingRequest;
}

function seekRecording(frame) {
  const token = cancelPlayback();
  cursor = Math.max(0, Math.min(selectedRecording().frames - 1, frame));
  updateControls();
  if (recordingReady()) showRecordingFrame(token, cursor);
}

async function changeSource(autoplay = false, resetCursor = true) {
  const token = cancelPlayback();
  clearFrame();
  recordingStatus = {};
  if (resetCursor) cursor = 0;
  updateControls();
  try {
    await submitLive("/api/stop", {});
    if (token !== command) return;
    if (q("source").value === "recording") await checkRecording(token, false, autoplay === true);
    else status("idle", "选择来源并开始预览");
  } catch (error) {
    if (token === command) status("error", error.message);
  }
}

async function start() {
  const token = ++command;
  if (q("source").value === "recording") {
    const recording = selectedRecording();
    if (!recording || !recordingReady()) return;
    playing = true;
    let frame = cursor;
    if (packet?.recording?.id === recording.id && packet.recording.frame === cursor &&
        packet.models.map(model => model.key).join() === chooseModels().join()) {
      frame = (cursor + 1) % recording.frames;
    }
    updateControls();
    await showRecordingFrame(token, frame, {
      models: chooseModels(),
      buffer: new Map(),
      anchorFrame: frame,
      startedAt: null,
      updates: []
    });
    return;
  }
  playing = false;
  q("start").disabled = true;
  clearFrame();
  status("starting", "正在加载模型");
  try {
    await recordingRequest;
    if (token !== command) return;
    await submitLive("/api/start", {source: q("source").value,
      index: Number(q("camera").value), models: chooseModels()});
    if (token !== command) return;
    playing = true;
    poll(token);
  } catch (error) {
    if (token === command) status("error", error.message);
  } finally {
    if (token === command) updateControls();
  }
}

q("start").addEventListener("click", start);
q("stop").addEventListener("click", async () => {
  const token = cancelPlayback();
  if (q("source").value === "recording") {
    updateControls();
    status("idle", "录像已暂停");
    return;
  }
  clearFrame();
  updateControls();
  try {
    const result = await submitLive("/api/stop", {});
    if (token === command) status(result.state, result.message);
  } catch (error) { if (token === command) status("error", error.message); }
});
q("depth-mode").addEventListener("change", updateDepth);
[q("floor"), q("visible"), q("surface")].forEach(input => input.addEventListener("change", () => {
  cards.forEach(updateOccupancy);
  cards.forEach(updateCameraOverlay);
  draw();
}));
q("camera-overlay").addEventListener("change", () => cards.forEach(updateCameraOverlay));
q("filter-isolated").addEventListener("change", () => {
  for (const card of cards) {
    updateVoxelVolume(card);
    updateOccupancy(card);
    updateCameraOverlay(card);
  }
  draw();
});
function applyView() {
  document.querySelector("main").dataset.view = q("view-mode").value;
  for (const card of cards) {
    updateOccupancy(card);
    updateCameraOverlay(card);
  }
  updateDepth();
  draw();
}
q("view-mode").addEventListener("change", applyView);
function updateColors() {
  cards.forEach(updateOccupancy);
  cards.forEach(updateCameraOverlay);
  draw();
}
q("semantic-color").addEventListener("change", updateColors);
q("uniform-color").addEventListener("change", event => {
  const uniformColor = event.target.checked;
  q("semantic-color").disabled = uniformColor;
  q("class-legend").hidden = uniformColor;
  q("uniform-legend").hidden = !uniformColor;
  updateColors();
});
q("top").addEventListener("click", () => { orbit = {...defaultOrbit, pitch: 1.56, yaw: 0}; draw(); });
q("reset").addEventListener("click", () => { orbit = {...defaultOrbit}; draw(); });
q("source").addEventListener("change", changeSource);
q("recordings").addEventListener("change", () => changeSource());
q("recording-prepare").addEventListener("click", () => {
  const token = cancelPlayback();
  q("recording-prepare").disabled = true;
  checkRecording(token, true);
});
q("recording-prev").addEventListener("click", () => seekRecording(cursor - 1));
q("recording-next").addEventListener("click", () => seekRecording(cursor + 1));
q("recording-frame").addEventListener("input", event => {
  cancelPlayback();
  cursor = Number(event.target.value);
  updateControls();
});
q("recording-frame").addEventListener("change", () => seekRecording(cursor));
q("models").addEventListener("change", () => {
  if (q("source").value === "recording") {
    changeSource(false, false);
  } else if (playing) start();
});
async function init() {
  await Promise.all([refreshInfo(), refreshRecordings().catch(error => {
    q("source").querySelector('[value="recording"]').title = error.message;
  })]);
  const params = new URLSearchParams(location.search);
  q("view-mode").value = params.get("view") === "voxels" ? "voxels" : "full";
  applyView();
  const source = params.get("source") ?? (recordings.length ? "recording" : "camera");
  if ([...q("source").options].some(option => option.value === source && !option.disabled))
    q("source").value = source;
  const modelChoice = params.get("models");
  if ([...q("models").options].some(option => option.value === modelChoice && !option.disabled))
    q("models").value = modelChoice;
  updateControls();
  status("idle", "选择来源并开始预览");
  if (q("source").value === "recording") await changeSource(params.get("autostart") === "1");
  else if (params.get("autostart") === "1" && !q("start").disabled) await start();
}
init().catch(error => status("error", error.message));
