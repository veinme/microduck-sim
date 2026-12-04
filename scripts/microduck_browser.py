"""Stream Newton's live link poses to a localhost WebGL viewer."""

import asyncio
from concurrent.futures import Future, ProcessPoolExecutor
import gzip
from http import HTTPStatus
import json
from multiprocessing import get_context
from pathlib import Path
from struct import pack
from threading import Event, Thread
from time import monotonic

import numpy as np
from newton import ShapeFlags
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response


WEB_DIR = Path(__file__).resolve().parents[1] / "web"
PORT = 8765
KEYS = {key: 1 << i for i, key in enumerate(("w", "a", "d", "s", "1", "2"))}


def interpret_instruction(text):
    from microduck_language import interpret
    return interpret(text)


def browser_meshes(model, body_names):
    """Build a lightweight display mesh for each physics link, in metres."""
    body_index = {name: index for index, name in enumerate(body_names)}
    pieces = [[] for _ in body_names]
    shape_colors = model.shape_color
    colors = shape_colors.numpy() if hasattr(shape_colors, "numpy") else shape_colors
    for index, (flag, parent, transform, scale) in enumerate(zip(
        model.shape_flags.numpy(), model.shape_body.numpy(),
        model.shape_transform.numpy(), model.shape_scale.numpy(), strict=True,
    )):
        if parent < 0 or not flag & int(ShapeFlags.VISIBLE):
            continue
        label = model.shape_label[index].rsplit("/", 1)[-1].lower()
        if any(name in label for name in ("seeed_bearing", "pcb", "lens_holder", "speaker", "motor_support")):
            continue
        mesh = model.shape_source[index]
        vertices = np.asarray(mesh.vertices) * scale
        # Cluster vertices in a 1 mm grid and remove collapsed or duplicate triangles.
        cells = np.rint(vertices * 1000).astype(np.int32)
        _, kept, mapping = np.unique(cells, axis=0, return_index=True, return_inverse=True)
        faces = mapping[np.asarray(mesh.indices).reshape(-1, 3)]
        sorted_faces = np.sort(faces, axis=1)
        valid = (sorted_faces[:, 0] != sorted_faces[:, 1]) & (sorted_faces[:, 1] != sorted_faces[:, 2])
        _, unique = np.unique(sorted_faces[valid], axis=0, return_index=True)
        offset, vector, scalar = transform[:3], transform[3:6], transform[6]
        vertices = vertices[kept]
        cross = np.cross(vector, vertices)
        points = vertices + 2 * (scalar * cross + np.cross(vector, cross)) + offset
        link = model.body_label[parent].rsplit("/", 1)[-1]
        color = np.asarray(colors[index])[:3].tolist() if colors is not None else [0.83, 0.86, 0.9]
        pieces[body_index[link]].append((points, faces[valid][unique], color))

    output = []
    for parts in pieces:
        vertices, triangles, rgb = [], [], []
        for points, faces, color in parts:
            triangles.extend((faces + len(vertices) // 3).ravel().tolist())
            vertices.extend(np.round(points.astype(np.float64), 5).ravel().tolist())
            rgb.extend(color * len(points))
        output.append({"positions": vertices, "triangles": triangles, "colors": rgb})
    return output


class BrowserViewer:
    def __init__(self, driver, demo=False):
        self.driver = driver
        base = driver.env.unwrapped
        model = base.sim.backend_manager.backend.model
        meshes = browser_meshes(model, driver.robot.body_names)
        self.assets = {
            "/": ("text/html; charset=utf-8", (WEB_DIR / "index.html").read_bytes(), None),
            "/viewer.js": ("text/javascript; charset=utf-8", (WEB_DIR / "viewer.js").read_bytes(), None),
            "/vision.js": ("text/javascript; charset=utf-8", (WEB_DIR / "vision.js").read_bytes(), None),
            "/three.js": ("text/javascript; charset=utf-8",
                          gzip.compress((WEB_DIR / "vendor" / "three.module.min.js").read_bytes()), "gzip"),
            "/model": ("application/json", gzip.compress(json.dumps({
                "meshes": meshes, "dt": driver.dt, "demo": demo,
            }, separators=(",", ":")).encode()), "gzip"),
        }
        self.dt = driver.dt
        self.connected = Event()
        self.started = Future()
        self._client = None
        self._vision_pool = None
        self._language_pool = None
        self._keys = 0
        self._vision_turn = None
        self._last_input = 0.0
        self._happy_requested = Event()
        self._ticks = 0
        self._resets = 0
        self._frame = self._link_pose(0)
        self._thread = Thread(target=self._run, name="microduck-browser", daemon=True)

    def _link_pose(self, phase):
        link_pose = self.driver.robot.data.body_link_pose_w.torch[0].cpu().numpy()
        return pack("<fff", self._ticks * self.dt, self._resets, phase) + np.asarray(link_pose, dtype="<f4").tobytes()

    def publish(self, reset, phase=0):
        self._ticks += 1
        self._resets += int(reset)
        self._frame = self._link_pose(phase)

    def is_key_down(self, key):
        return monotonic() - self._last_input < 0.65 and bool(self._keys & KEYS[key])

    def vision_turn(self):
        if monotonic() - self._last_input < 0.65:
            return self._vision_turn
        return None

    def consume_happy_request(self):
        requested = self._happy_requested.is_set()
        if requested:
            self._happy_requested.clear()
        return requested

    async def _send_frames(self, socket):
        previous = None
        while True:
            current = self._frame
            if current is not previous:
                await socket.send(current)
                previous = current
            await asyncio.sleep(0.004)

    async def _handle(self, socket):
        if socket.request.path == "/vision":
            await self._vision(socket)
            return
        if socket.request.path == "/language":
            await self._language(socket)
            return
        if self._client is None:
            self._client = socket
        self.connected.set()
        sender = asyncio.create_task(self._send_frames(socket))
        try:
            async for message in socket:
                if message == "claim":
                    previous = self._client
                    self._client = socket
                    if previous is not socket:
                        self._keys = 0
                        self._vision_turn = None
                        self._happy_requested.clear()
                        if previous is not None:
                            try:
                                await previous.send("released")
                            except ConnectionClosed:
                                pass
                    continue
                if socket is not self._client:
                    continue
                if isinstance(message, bytes) and len(message) == 1:
                    if message[0] == 64:
                        self._happy_requested.set()
                    else:
                        self._vision_turn = None
                        self._keys = message[0] & 63
                        self._last_input = monotonic()
                elif isinstance(message, bytes) and len(message) == 2 and message[0] == 128:
                    turn = int.from_bytes(message[1:], "little", signed=True)
                    self._keys = 0
                    self._vision_turn = max(-1.0, min(1.0, turn / 100))
                    self._last_input = monotonic()
        except ConnectionClosed:
            pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
            if self._client is socket:
                self._keys = 0
                self._vision_turn = None
                self._happy_requested.clear()
                self._client = None

    async def _language(self, socket):
        async for text in socket:
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= 120:
                await socket.send(json.dumps({"error": "请输入不超过 120 个字的一条指令"}, ensure_ascii=False))
                continue
            if self._language_pool is None:
                self._language_pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
            try:
                result = await asyncio.get_running_loop().run_in_executor(
                    self._language_pool, interpret_instruction, text.strip()
                )
            except Exception as exc:
                print(f"[LANGUAGE] {exc}", flush=True)
                result = {"error": "语言模型加载或推理失败，请查看仿真终端"}
            try:
                await socket.send(json.dumps(result, ensure_ascii=False))
            except ConnectionClosed:
                return

    async def _vision(self, socket):
        try:
            from microduck_vision import detect_camera_frame
            # Give vision its own CUDA context while Newton captures physics graphs.
            if self._vision_pool is None:
                self._vision_pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
            async for frame in socket:
                if not isinstance(frame, bytes):
                    await socket.close(code=1003, reason="Expected JPEG")
                    return
                detections = await asyncio.get_running_loop().run_in_executor(
                    self._vision_pool, detect_camera_frame, frame
                )
                await socket.send(json.dumps({"detections": detections}, ensure_ascii=False))
        except ConnectionClosed:
            pass
        except Exception as exc:
            print(f"[VISION] {exc}", flush=True)
            await socket.send(json.dumps({"error": str(exc)}))

    def _http(self, socket, request):
        path = request.path.split("?", 1)[0]
        if path in ("/motion", "/vision", "/language"):
            return None
        if path not in self.assets:
            return socket.respond(HTTPStatus.NOT_FOUND, "Not found")
        mime, content, encoding = self.assets[path]
        headers = Headers({"Content-Type": mime, "Content-Length": str(len(content)), "Cache-Control": "no-store"})
        if encoding:
            headers["Content-Encoding"] = encoding
        return Response(200, "OK", headers, content)

    async def _serve(self):
        self._stopping = asyncio.Event()
        async with serve(
            self._handle, "127.0.0.1", PORT, process_request=self._http,
            origins=[f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"],
            compression=None, close_timeout=1, max_size=128 * 1024,
        ):
            self.started.set_result(asyncio.get_running_loop())
            await self._stopping.wait()

    def _run(self):
        try:
            asyncio.run(self._serve())
        except Exception as exc:
            if self.started.done():
                raise
            self.started.set_exception(exc)

    def __enter__(self):
        self._thread.start()
        self._loop = self.started.result(timeout=10)
        return self

    def wait_for_client(self):
        print(f"[BROWSER] Open http://localhost:{PORT} in your Windows browser.", flush=True)
        while not self.connected.wait(0.10):
            pass

    def __exit__(self, *_):
        self._loop.call_soon_threadsafe(self._stopping.set)
        self._thread.join(timeout=3)
        if self._vision_pool is not None:
            self._vision_pool.shutdown(cancel_futures=True)
        if self._language_pool is not None:
            self._language_pool.shutdown(cancel_futures=True)
