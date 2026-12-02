import * as THREE from "/three.js";

const status = document.querySelector("#status");
const meters = document.querySelector("#meters");
const keyBits = new Map([["w", 1], ["a", 2], ["d", 4], ["s", 8]]);
const poseHeader = 3;

async function start() {
  const response = await fetch("/model");
  if (!response.ok) throw Error("无法读取小鸭子模型");
  const { meshes, dt, demo } = await response.json();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdce6e9);
  scene.fog = new THREE.Fog(0xdce6e9, 4, 12);
  const camera = new THREE.PerspectiveCamera(31, 1, 0.02, 30);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  document.body.prepend(renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xf7fbff, 0xbab6a8, 2.1));
  const light = new THREE.DirectionalLight(0xfff4df, 2.5);
  light.position.set(1, -2, 4);
  scene.add(light);

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(28, 28), new THREE.MeshLambertMaterial({ color: 0xe6e9e2 }));
  floor.position.z = -0.006;
  scene.add(floor);
  const grid = new THREE.GridHelper(24, 120, 0x8caaa9, 0xbbcdca);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = -0.005;
  scene.add(grid);
  const shadowImage = document.createElement("canvas");
  shadowImage.width = shadowImage.height = 64;
  const pen = shadowImage.getContext("2d");
  const gradient = pen.createRadialGradient(32, 32, 2, 32, 32, 31);
  gradient.addColorStop(0, "#35444b55");
  gradient.addColorStop(1, "#35444b00");
  pen.fillStyle = gradient;
  pen.fillRect(0, 0, 64, 64);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(0.42, 0.34), new THREE.MeshBasicMaterial({
    map: new THREE.CanvasTexture(shadowImage), transparent: true, depthWrite: false,
  }));
  shadow.position.z = -0.004;
  scene.add(shadow);
  const material = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide });
  const links = meshes.map(({ positions, triangles, colors }) => {
    if (!triangles.length) return null;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    geometry.setIndex(triangles);
    geometry.computeVertexNormals();
    const link = new THREE.Mesh(geometry, material);
    link.visible = false;
    scene.add(link);
    return link;
  });
  function resize() {
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.25));
    renderer.setSize(innerWidth, innerHeight);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
  }
  addEventListener("resize", resize);
  resize();
  if (demo) document.querySelector("#controls").hidden = true;

  let previous;
  let latest;
  let updates = 0;
  let gear = "1";
  let phase;
  const socket = new WebSocket("ws://" + location.host + "/motion");
  socket.binaryType = "arraybuffer";
  function showStatus() {
    status.textContent = demo ? "自动演示"
      : phase === 1 ? "准备 Happy · 正在停车"
      : phase === 2 ? "正在表演 Happy"
      : gear === "1" ? "已连接 · 走路档" : "已连接 · 跑步档";
  }
  socket.onopen = showStatus;
  socket.onclose = () => { status.textContent = demo ? "演示已结束" : "仿真已断开，刷新可重连"; };
  socket.onmessage = ({ data }) => {
    const pose = new Float32Array(data);
    if (pose.length !== poseHeader + links.length * 7) return;
    if (phase !== pose[2]) {
      phase = pose[2];
      showStatus();
    }
    previous = latest;
    latest = { pose, arrival: performance.now() };
    if (!previous || latest.pose[1] !== previous.pose[1]) previous = latest;
    updates++;
  };

  const held = new Set();
  function sendKeys() {
    if (socket.readyState !== WebSocket.OPEN) return;
    let mask = gear === "1" ? 16 : 32;
    for (const key of held) mask |= keyBits.get(key);
    socket.send(Uint8Array.of(mask));
  }
  function clearKeys() {
    held.clear();
    sendKeys();
  }
  if (!demo) {
    addEventListener("keydown", event => {
      const key = event.key.toLowerCase();
      if (key === "h") {
        event.preventDefault();
        if (!event.repeat && socket.readyState === WebSocket.OPEN) socket.send(Uint8Array.of(64));
        return;
      }
      if (!keyBits.has(key) && key !== "1" && key !== "2") return;
      event.preventDefault();
      if (key === "1" || key === "2") {
        gear = key;
        if (socket.readyState === WebSocket.OPEN) showStatus();
      } else {
        held.add(key);
      }
      sendKeys();
    });
    addEventListener("keyup", event => {
      held.delete(event.key.toLowerCase());
      sendKeys();
    });
    addEventListener("blur", clearKeys);
    document.addEventListener("visibilitychange", () => { if (document.hidden) clearKeys(); });
    setInterval(sendKeys, 150);
  }

  const nextPosition = new THREE.Vector3();
  const nextRotation = new THREE.Quaternion();
  const focus = new THREE.Vector3();
  let lastHud = performance.now();
  let lastHudSim;
  let frames = 0;
  function render(now) {
    if (latest) {
      const interval = Math.max(dt * 1000, latest.arrival - previous.arrival);
      const alpha = Math.min(1, Math.max(0, (now - latest.arrival) / interval));
      for (let i = 0; i < links.length; i++) {
        const link = links[i];
        if (!link) continue;
        const offset = poseHeader + i * 7;
        link.position.fromArray(previous.pose, offset).lerp(nextPosition.fromArray(latest.pose, offset), alpha);
        link.quaternion.fromArray(previous.pose, offset + 3).slerp(nextRotation.fromArray(latest.pose, offset + 3), alpha);
        link.visible = true;
      }
      focus.set(
        THREE.MathUtils.lerp(previous.pose[poseHeader], latest.pose[poseHeader], alpha),
        THREE.MathUtils.lerp(previous.pose[poseHeader + 1], latest.pose[poseHeader + 1], alpha),
        0.15,
      );
      shadow.position.set(focus.x, focus.y, -0.004);
      floor.position.set(focus.x, focus.y, -0.006);
      grid.position.set(Math.round(focus.x / 0.2) * 0.2, Math.round(focus.y / 0.2) * 0.2, -0.005);
      camera.position.set(focus.x + 0.90, focus.y + 0.70, 0.51);
      camera.lookAt(focus);
    }
    renderer.render(scene, camera);
    frames++;
    if (now - lastHud >= 1000 && latest) {
      const seconds = (now - lastHud) / 1000;
      const simTime = latest.pose[0];
      const ratio = lastHudSim === undefined ? 0 : (simTime - lastHudSim) / seconds;
      meters.textContent = `画面 ${Math.round(frames / seconds)} FPS · 姿态 ${Math.round(updates / seconds)} Hz · ${ratio.toFixed(2)}× 实时`;
      lastHud = now;
      lastHudSim = simTime;
      frames = updates = 0;
    }
    requestAnimationFrame(render);
  }
  camera.position.set(0.90, 0.70, 0.51);
  camera.lookAt(0, 0, 0.15);
  requestAnimationFrame(render);
}

start().catch(error => {
  status.textContent = error.message;
  console.error(error);
});
