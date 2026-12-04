import * as THREE from "/three.js";

// Paint a football with twelve coloured panels and twenty light panels.
function football(color) {
  const geometry = new THREE.IcosahedronGeometry(1);
  const vertices = geometry.getAttribute("position");
  const panels = [];
  const seen = new Set();
  for (let i = 0; i < vertices.count; i += 3) {
    const normal = new THREE.Vector3();
    for (let j = i; j < i + 3; ++j) {
      const v = new THREE.Vector3().fromBufferAttribute(vertices, j);
      normal.add(v);
      const key = v.toArray().map(n => n.toFixed(4)).join(",");
      if (!seen.has(key)) {
        panels.push({ normal: v, color });
        seen.add(key);
      }
    }
    panels.push({ normal: normal.normalize(), color: [238, 236, 229] });
  }
  geometry.dispose();
  const width = 256, height = 128;
  const data = new Uint8Array(width * height * 4);
  const direction = new THREE.Vector3();
  for (let y = 0; y < height; ++y) {
    const theta = Math.PI * (1 - (y + 0.5) / height);
    for (let x = 0; x < width; ++x) {
      const phi = 2 * Math.PI * (x + 0.5) / width;
      direction.set(-Math.cos(phi) * Math.sin(theta), Math.cos(theta), Math.sin(phi) * Math.sin(theta));
      let nearest, best = -2, second = -2;
      for (const panel of panels) {
        const dot = direction.dot(panel.normal);
        if (dot > best) {
          second = best;
          best = dot;
          nearest = panel;
        } else if (dot > second) second = dot;
      }
      const seam = Math.min(1, 0.5 + (best - second) * 70);
      const offset = 4 * (y * width + x);
      nearest.color.forEach((channel, i) => { data[offset + i] = channel * seam; });
      data[offset + 3] = 255;
    }
  }
  const map = new THREE.DataTexture(data, width, height);
  map.colorSpace = THREE.SRGBColorSpace;
  map.magFilter = map.minFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return new THREE.Mesh(new THREE.SphereGeometry(0.075, 32, 24), new THREE.MeshLambertMaterial({ map }));
}

export function startVision(scene, onDetections) {
  document.querySelector("#vision").hidden = false;
  const link = document.querySelector("#vision-link");
  link.textContent = "关闭前视识别";
  link.href = "/";
  const status = document.querySelector("#vision-result");
  const image = document.querySelector("#eye").getContext("2d");
  const camera = new THREE.PerspectiveCamera(60, 320 / 240, 0.025, 10);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(320, 240, false);
  const balls = [football([172, 18, 32]), football([20, 46, 167])];
  scene.add(...balls);
  const socket = new WebSocket("ws://" + location.host + "/vision");
  let busy = false, hasResult = false, last = -Infinity, lastReset;
  socket.onclose = () => {
    onDetections([], performance.now());
    if (!status.dataset.error) status.textContent = "识别已断开，刷新页面可重新连接";
  };
  socket.onmessage = event => {
    const result = JSON.parse(event.data);
    if (result.error) {
      onDetections([], performance.now());
      status.dataset.error = "1";
      status.textContent = result.error;
      return;
    }
    const labels = [];
    onDetections(result.detections, last);
    hasResult = true;
    image.drawImage(renderer.domElement, 0, 0);
    image.fillStyle = "#ffffffb0";
    image.fillRect(159, 0, 2, 240);
    image.font = "bold 13px sans-serif";
    for (const {box, color, score, center_x} of result.detections) {
      const [x1, y1, x2, y2] = box;
      image.strokeStyle = "#192e26";
      image.lineWidth = 2;
      image.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = color + "球 " + Math.round(score * 100) + "%";
      image.fillStyle = "#192e26";
      const labelY = Math.max(16, y1);
      image.fillRect(x1, labelY - 16, image.measureText(label).width + 6, 16);
      image.fillStyle = "#fff";
      image.fillText(label, x1 + 3, labelY - 3);
      labels.push(color + "球 x=" + center_x);
    }
    status.textContent = labels.join("　") || "这一帧没有检测到球";
    busy = false;
  };
  const root = new THREE.Vector3(), rot = new THREE.Quaternion(), ahead = new THREE.Vector3();
  const left = new THREE.Vector3(), target = new THREE.Vector3();
  return function sample(now, pose, offset) {
    root.fromArray(pose, offset);
    rot.fromArray(pose, offset + 3);
    ahead.set(1, 0, 0).applyQuaternion(rot);
    ahead.z = 0;
    ahead.normalize();
    left.set(-ahead.y, ahead.x, 0);
    if (lastReset !== pose[1]) {
      lastReset = pose[1];
      balls.forEach((ball, i) => {
        ball.position.copy(root).addScaledVector(ahead, 0.76 + 0.12 * i)
          .addScaledVector(left, i === 0 ? 0.21 : -0.20);
        ball.position.z = 0.075;
      });
    }
    if (busy || now - last < 250 || socket.readyState !== WebSocket.OPEN) return;
    last = now;
    busy = true;
    camera.position.copy(root).addScaledVector(ahead, 0.10);
    camera.position.z += 0.105;
    target.copy(camera.position).add(ahead);
    target.z -= 0.22;
    camera.lookAt(target);
    renderer.render(scene, camera);
    if (!hasResult) image.drawImage(renderer.domElement, 0, 0);
    renderer.domElement.toBlob(blob => {
      if (blob && socket.readyState === WebSocket.OPEN) socket.send(blob);
      else busy = false;
    }, "image/jpeg", 0.92);
  };
}
