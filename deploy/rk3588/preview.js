"use strict";

const leftImage = document.querySelector("#left");
const overlayImage = document.querySelector("#left-with-overlay");
const overlay = document.querySelector("#overlay");
const statusLabel = document.querySelector("#status");
const filterIsolated = document.querySelector("#filter-isolated");
const classColors = document.querySelector("#class-colors");
const showFloor = document.querySelector("#show-floor");
const classPalette = [0, 0x48ba99, 0x64acee, 0xf6a449, 0xe07dca];
const volumeSize = 32 * 64 * 80;

// 图例仅在网页上展示，录制只合成图像和 WebGL 方块。
const legend = document.querySelector(".legend");
const legendItems = [...legend.querySelectorAll("[data-voxel-class]")];
for (const item of legendItems) {
  item.style.setProperty("--swatch", "#" + classPalette[item.dataset.voxelClass].toString(16));
}
function updateLegend() {
  legend.hidden = !showFloor.checked && !classColors.checked;
  for (const item of legendItems) {
    item.hidden = item.dataset.voxelClass === "1" ? !showFloor.checked : !classColors.checked;
  }
}
classColors.addEventListener("change", updateLegend);
showFloor.addEventListener("change", updateLegend);
updateLegend();

function setupRecording(width, height) {
  const button = document.querySelector("#record");
  const download = document.querySelector("#recording-download");
  const status = document.querySelector("#recording-status");
  const video = document.createElement("canvas");
  if (!window.MediaRecorder || !video.captureStream) {
    status.textContent = "此浏览器不支持网页录制";
    return () => {};
  }

  video.width = 2 * width;
  video.height = height;
  const context = video.getContext("2d", {alpha: false});
  const mimeType = ["video/mp4;codecs=avc1.42001f", "video/webm;codecs=vp8", "video/webm"]
    .find(type => MediaRecorder.isTypeSupported(type));
  let requested = false;
  let recorder = null;
  let downloadUrl = "";

  function reset() {
    requested = false;
    recorder = null;
    button.disabled = false;
    button.removeAttribute("data-recording");
    button.textContent = "开始录制";
  }

  button.addEventListener("click", () => {
    if (recorder) {
      button.disabled = true;
      status.textContent = "正在生成视频";
      recorder.stop();
    } else if (requested) {
      reset();
      status.textContent = "录制已取消";
    } else {
      requested = true;
      button.setAttribute("data-recording", "");
      button.textContent = "停止录制";
      status.textContent = "等待下一帧";
    }
  });

  function start() {
    const stream = video.captureStream(30);
    let failed = false;
    const chunks = [];
    try {
      const active = new MediaRecorder(stream, mimeType ? {mimeType} : {});
      active.ondataavailable = event => {
        if (event.data.size) chunks.push(event.data);
      };
      active.onerror = () => {
        failed = true;
        status.textContent = "录制失败，请重试";
      };
      active.onstop = () => {
        for (const track of stream.getTracks()) track.stop();
        reset();
        if (failed || !chunks.length) {
          status.textContent = "录制失败，请重试";
          return;
        }
        const type = active.mimeType || chunks[0].type;
        const extension = type.startsWith("video/mp4") ? "mp4" : "webm";
        if (downloadUrl) URL.revokeObjectURL(downloadUrl);
        downloadUrl = URL.createObjectURL(new Blob(chunks, {type}));
        download.href = downloadUrl;
        const now = new Date();
        const local = new Date(now.getTime() - now.getTimezoneOffset() * 60000);
        download.download = "occ-" + local.toISOString().slice(0, 19).replaceAll(":", "-") + "." + extension;
        download.hidden = false;
        status.textContent = "录制完成";
      };
      active.start(1000);
      recorder = active;
      status.textContent = "录制中";
    } catch {
      for (const track of stream.getTracks()) track.stop();
      reset();
      status.textContent = "录制失败，请重试";
    }
  }

  // 在 WebGL 渲染完成的同一次回调里复制叠图，两侧共用已解码的左目帧。
  return image => {
    if (!requested) {
      button.disabled = false;
      return;
    }
    context.drawImage(image, 0, 0, width, height);
    context.drawImage(image, width, 0, width, height);
    context.drawImage(overlay, width, 0, width, height);
    if (!recorder) start();
  };
}

function makeOverlay(calibration, capacity) {
  const [[fx, , cx], [, fy, cy]] = calibration.K_rectified;
  const [width, height] = calibration.image_size;
  const near = .01;
  const camera = new THREE.PerspectiveCamera();
  camera.projectionMatrix.makePerspective(-cx * near / fx, (width - cx) * near / fx,
    cy * near / fy, -(height - cy) * near / fy, near, 3);
  const renderer = new THREE.WebGLRenderer({canvas: overlay, alpha: true, antialias: true});
  renderer.setSize(width, height, false);
  const scene = new THREE.Scene();
  const geometry = new THREE.BoxGeometry(.02, .02, .02);
  const normals = geometry.getAttribute("normal");
  const faceShades = new Float32Array(normals.count * 3);
  for (let i = 0; i < normals.count; i++) {
    const x = normals.getX(i), y = normals.getY(i);
    const shade = y > 0 ? .97 : y < 0 ? .48 : x > 0 ? .63 : x < 0 ? .82 : 1;
    faceShades.fill(shade, 3 * i, 3 * i + 3);
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(faceShades, 3));
  const material = new THREE.MeshBasicMaterial({vertexColors: true});
  const cubes = new THREE.InstancedMesh(geometry, material, capacity);
  cubes.frustumCulled = false;
  cubes.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  scene.add(cubes);
  const transform = new THREE.Matrix4();
  const colors = classPalette.map(hex => new THREE.Color(hex));
  const obstacleRed = new THREE.Color(0xff3527);

  // 左目坐标、边长和可见性沿用本机 OCC 网页的投影。
  return (volume, hits) => {
    const surface = visibleSurface(volume, hits);
    let count = 0;
    for (let index = 0; index < surface.length; index++) {
      const type = volume[index];
      if (!surface[index] || (type === 1 && !showFloor.checked)) continue;
      const lateral = index % 80;
      const forward = Math.floor(index / 80) % 64;
      const height = Math.floor(index / 5120);
      transform.makeTranslation(1.2 - (lateral + .5) * .03,
        (height + .5) * .03 - .48, -(forward + .5) * .03);
      cubes.setMatrixAt(count, transform);
      cubes.setColorAt(count, type === 1 || classColors.checked ? colors[type] : obstacleRed);
      count++;
    }
    cubes.count = count;
    cubes.instanceMatrix.needsUpdate = true;
    if (cubes.instanceColor) cubes.instanceColor.needsUpdate = true;
    renderer.render(scene, camera);
  };
}

// 地面始终参与射线遮挡。滤波在可见性计算之前执行。
async function showLive() {
  const calibration = await (await fetch("/camera.json")).json();
  const rays = buildLeftCameraRays(calibration);
  const render = makeOverlay(calibration, rays.offsets.length - 1);
  const recordFrame = setupRecording(...calibration.image_size);
  let sequence = "0";
  let previous = "";
  while (true) {
    try {
      const response = await fetch("/frame?after=" + sequence);
      if (response.status === 204) {
        statusLabel.textContent = "等待相机画面";
        statusLabel.hidden = false;
        continue;
      }
      if (!response.ok) throw new Error(response.status);
      const packet = await response.arrayBuffer();
      const prediction = new Uint8Array(packet, 0, volumeSize);
      const url = URL.createObjectURL(new Blob([packet.slice(volumeSize)], {type: "image/jpeg"}));
      const decoded = new Image();
      decoded.src = url;
      try {
        await decoded.decode();
        const volume = filterIsolated.checked ? removeIsolatedObstacles(prediction) : prediction;
        render(volume, firstOccupiedAlongRays(volume, rays));
        recordFrame(decoded);
        leftImage.src = url;
        overlayImage.src = url;
      } catch (error) {
        URL.revokeObjectURL(url);
        throw error;
      }
      leftImage.hidden = false;
      overlayImage.hidden = false;
      statusLabel.hidden = true;
      sequence = response.headers.get("X-Frame");
      if (previous) URL.revokeObjectURL(previous);
      previous = url;
    } catch {
      statusLabel.textContent = "正在重新连接";
      statusLabel.hidden = false;
      await new Promise(resolve => setTimeout(resolve, 600));
    }
  }
}

showLive().catch(() => { statusLabel.textContent = "无法初始化预览，请刷新页面并检查 WebGL"; });
