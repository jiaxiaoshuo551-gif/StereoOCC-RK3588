"use strict";

// 左目坐标在体素边界上的位置为 (前 0, 左 40, 上 16)。
// 沿校正图像的 1/4 采样射线预计算网格遍历顺序。
function buildLeftCameraRays(camera) {
  const [[fx, , cx], [, fy, cy]] = camera.K_rectified;
  const limits = [64, 80, 32];
  const origin = [0, 40, 16];
  const indices = [];
  const offsets = [0];
  for (let v = 0; v < camera.image_size[1]; v += 4) {
    for (let u = 0; u < camera.image_size[0]; u += 4) {
      const direction = [1, (cx - u) / fx, (cy - v) / fy];
      const step = direction.map(Math.sign);
      const cell = origin.map((value, axis) => value - Number(step[axis] < 0));
      const delta = direction.map(value => value === 0 ? Infinity : 1 / Math.abs(value));
      const next = delta.slice();
      while (cell.every((value, axis) => value >= 0 && value < limits[axis])) {
        const [x, y, z] = cell;
        indices.push((z * 64 + x) * 80 + y);
        const edge = Math.min(...next);
        for (let axis = 0; axis < 3; axis++) {
          if (next[axis] <= edge + 1e-9) {
            cell[axis] += step[axis];
            next[axis] += delta[axis];
          }
        }
      }
      offsets.push(indices.length);
    }
  }
  return {indices: Uint32Array.from(indices), offsets: Uint32Array.from(offsets)};
}

function removeIsolatedObstacles(volume) {
  const width = 80, depth = 64, height = 32;
  const plane = width * depth;
  const filtered = volume.slice();
  // 邻居统一从原始预测读取，避免过滤顺序影响结果。
  for (let index = 0; index < volume.length; index++) {
    if (volume[index] < 2 || volume[index] > 4) continue;
    const y = index % width;
    const x = Math.floor(index / width) % depth;
    const z = Math.floor(index / plane);
    let hasNeighbor = false;
    neighbors:
    for (let nz = Math.max(0, z - 1); nz <= Math.min(height - 1, z + 1); nz++) {
      for (let nx = Math.max(0, x - 1); nx <= Math.min(depth - 1, x + 1); nx++) {
        for (let ny = Math.max(0, y - 1); ny <= Math.min(width - 1, y + 1); ny++) {
          const neighbor = nz * plane + nx * width + ny;
          const type = volume[neighbor];
          if (neighbor !== index && type >= 2 && type <= 4) {
            hasNeighbor = true;
            break neighbors;
          }
        }
      }
    }
    if (!hasNeighbor) filtered[index] = 0;
  }
  return filtered;
}

function firstOccupiedAlongRays(volume, {indices, offsets}) {
  const hits = new Int32Array(offsets.length - 1).fill(-1);
  for (let ray = 0; ray < offsets.length - 1; ray++) {
    for (let i = offsets[ray]; i < offsets[ray + 1]; i++) {
      const index = indices[i];
      if (volume[index] >= 1 && volume[index] <= 4) {
        hits[ray] = index;
        break;
      }
    }
  }
  return hits;
}

function visibleSurface(volume, hits) {
  const visible = new Uint8Array(volume.length);
  for (const index of hits) {
    if (index >= 0) visible[index] = 1;
  }
  return visible;
}

// 预计算每个体素中心在左图上的位置。
function buildOverlayProjection(camera) {
  const [[fx, , cx], [, fy, cy]] = camera.K_rectified;
  const columns = 64 * 80;
  const u = new Float32Array(32 * columns);
  const v = new Float32Array(u.length);
  for (let index = 0; index < u.length; index++) {
    const x = (Math.floor(index / 80) % 64 + .5) * .03;
    const y = (index % 80 + .5) * .03 - 1.2;
    const z = (Math.floor(index / columns) + .5) * .03 - .48;
    u[index] = cx - fx * y / x;
    v[index] = cy - fy * z / x;
  }
  return {u, v, rayWidth: Math.ceil(camera.image_size[0] / 4)};
}

// 一个体素只画一次。中心被遮挡或出画时，使用最靠近中心的可见射线位置。
function visibleOverlayMarkers(hits, {u, v, rayWidth}) {
  const nearest = new Map();
  for (let ray = 0; ray < hits.length; ray++) {
    const index = hits[ray];
    if (index < 0) continue;
    const x = (ray % rayWidth) * 4;
    const y = Math.floor(ray / rayWidth) * 4;
    const distance = (x - u[index]) ** 2 + (y - v[index]) ** 2;
    const previous = nearest.get(index);
    if (!previous || distance < previous.distance) nearest.set(index, {index, x, y, distance});
  }
  return Array.from(nearest.values(), ({index, x, y, distance}) => ({
    index,
    x: distance <= 8 ? u[index] : x,
    y: distance <= 8 ? v[index] : y,
    depth: Math.floor(index / 80) % 64
  })).sort((a, b) => b.depth - a.depth);
}
