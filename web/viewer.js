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
  socket.onclose = () => {
    invalidateInstruction();
    cancelAim("仿真已断开");
    status.textContent = demo ? "演示已结束" : "仿真已断开，刷新可重连";
  };
  socket.onmessage = ({ data }) => {
    if (data === "released") {
      clearKeys();
      aimStatus.textContent = "另一页面已接管";
      return;
    }
    const pose = new Float32Array(data);
    if (pose.length !== poseHeader + links.length * 7) return;
    if (phase !== pose[2]) {
      phase = pose[2];
      showStatus();
    }
    if (latest && latest.pose[1] !== pose[1]) {
      invalidateInstruction();
      cancelAim("仿真已重置");
    }
    previous = latest;
    latest = { pose, arrival: performance.now() };
    if (!previous || latest.pose[1] !== previous.pose[1]) previous = latest;
    updates++;
  };

  const held = new Set();
  const aimStatus = document.querySelector("#aim-status");
  let aimColor = null, aimStarted = 0, lastCapture = -Infinity;
  let aimTurn = 0, centeredFrames = 0;
  let sameSideSince = 0;
  const languageStatus = document.querySelector("#language-result");
  let pendingLanguage = null;

  function invalidateInstruction() {
    if (!pendingLanguage) return;
    const old = pendingLanguage;
    pendingLanguage = null;
    old.close();
    languageStatus.textContent = "上一条指令已取消";
  }

  function claimControl() {
    if (socket.readyState === WebSocket.OPEN) socket.send("claim");
  }

  function cancelAim(message = "键盘控制") {
    aimColor = null;
    aimTurn = centeredFrames = 0;
    aimStatus.textContent = message;
  }

  function steerFromDetection(detections, capturedAt) {
    if (!aimColor || capturedAt < aimStarted) return;
    lastCapture = capturedAt;
    if (performance.now() - capturedAt > 500) {
      aimTurn = centeredFrames = 0;
      aimStatus.textContent = "等待新画面 · 停车";
      sendKeys();
      return;
    }
    const ball = detections.find(item => item.color === aimColor);
    if (!ball) {
      aimTurn = centeredFrames = 0;
      aimStatus.textContent = "等待" + aimColor + "球进入视野 · 停车";
    } else {
      const error = 160 - ball.center_x;
      if (Math.abs(error) <= 12) {
        aimTurn = 0;
        centeredFrames++;
        aimStatus.textContent = "保持站立 · 确认对准";
        if (centeredFrames >= 3) cancelAim("已对准" + aimColor + "球 · x=" + ball.center_x + " · 停车");
      } else {
        centeredFrames = 0;
        if (Math.sign(error) !== Math.sign(aimTurn)) sameSideSince = capturedAt;
        // A small constant yaw command can leave the feet planted. Increase it
        // gently while the target stays on the same side of the centre line.
        const minimumTurn = Math.min(0.72, 0.34 + (capturedAt - sameSideSince) / 4000);
        const magnitude = Math.min(1, Math.max(minimumTurn, Math.abs(error) / 90));
        aimTurn = Math.round(100 * Math.sign(error) * magnitude);
        const rate = (0.86 * aimTurn / 100).toFixed(2);
        aimStatus.textContent = aimColor + "球 · 偏差 " + error + " px · "
          + (error > 0 ? "左转 " : "右转 ") + rate + " rad/s";
      }
    }
    sendKeys();
  }

  function sendKeys() {
    if (socket.readyState !== WebSocket.OPEN) return;
    if (aimColor) {
      const now = performance.now();
      if (now - lastCapture > 500 || !latest || now - latest.arrival > 350) {
        if (aimTurn || centeredFrames) aimStatus.textContent = "等待新画面 · 停车";
        aimTurn = centeredFrames = 0;
      }
      socket.send(new Uint8Array([128, aimTurn]));
      return;
    }
    let mask = gear === "1" ? 16 : 32;
    for (const key of held) mask |= keyBits.get(key);
    socket.send(Uint8Array.of(mask));
  }
  function clearKeys() {
    invalidateInstruction();
    held.clear();
    cancelAim();
    sendKeys();
  }
  const vision = new URLSearchParams(location.search).has("vision")
    ? (await import("/vision.js")).startVision(scene, steerFromDetection) : null;
  if (vision && !demo) {
    document.querySelector("#aim-controls").hidden = false;
    function startAim(color) {
      clearKeys();
      if (socket.readyState !== WebSocket.OPEN || phase !== 0) {
        aimStatus.textContent = "等待仿真进入运动控制";
        return;
      }
      claimControl();
      aimColor = color;
      aimStarted = performance.now();
      aimTurn = centeredFrames = 0;
      aimStatus.textContent = "正在找" + color + "球";
      sendKeys();
    }
    for (const button of document.querySelectorAll("[data-target]")) {
      button.onclick = () => startAim(button.dataset.target);
    }
    document.querySelector("#aim-cancel").onclick = () => { claimControl(); clearKeys(); };
    document.querySelector("#language").onsubmit = event => {
      event.preventDefault();
      const text = document.querySelector("#instruction").value.trim();
      if (!text) return;
      clearKeys();
      if (socket.readyState !== WebSocket.OPEN || phase !== 0) {
        languageStatus.textContent = "请等待运动控制就绪";
        return;
      }
      claimControl();
      sendKeys();
      languageStatus.textContent = "Qwen 正在理解指令，首次加载需要稍等";
      const request = new WebSocket("ws://" + location.host + "/language");
      pendingLanguage = request;
      request.onopen = () => { if (request === pendingLanguage) request.send(text); };
      request.onclose = () => {
        if (request !== pendingLanguage) return;
        pendingLanguage = null;
        languageStatus.textContent = "语言服务已断开，可以再次提交";
      };
      request.onmessage = event => {
        if (request !== pendingLanguage) return;
        pendingLanguage = null;
        request.close();
        const result = JSON.parse(event.data);
        if (result.error) { languageStatus.textContent = result.error; return; }
        languageStatus.textContent = "Qwen → " + JSON.stringify(result);
        if (socket.readyState !== WebSocket.OPEN || phase !== 0) return;
        if (result.intent === "look_at" && ["红", "蓝"].includes(result.color)) startAim(result.color);
        else if (result.intent === "happy") socket.send(Uint8Array.of(64));
        else if (result.intent === "stop") { clearKeys(); aimStatus.textContent = "已停车"; }
        else aimStatus.textContent = "没有匹配的动作 · 保持站立";
      };
    };
  }
  if (!demo) {
    addEventListener("keydown", event => {
      if (event.target instanceof HTMLInputElement) return;
      const key = event.key.toLowerCase();
      if (key === "h") {
        event.preventDefault();
        claimControl();
        clearKeys();
        if (!event.repeat && socket.readyState === WebSocket.OPEN) socket.send(Uint8Array.of(64));
        return;
      }
      if (!keyBits.has(key) && key !== "1" && key !== "2") return;
      if (!event.repeat) claimControl();
      invalidateInstruction();
      cancelAim();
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
      if (event.target instanceof HTMLInputElement) return;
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
      if (vision && now - latest.arrival < 350) vision(now, latest.pose, poseHeader);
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
