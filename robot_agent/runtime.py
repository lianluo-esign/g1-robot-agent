"""运行时：主线程按实时推进仿真（含窗口和录像），其他线程通过 call()/wait() 安全访问。

大模型思考期间仿真不会暂停，机器人始终保持平衡。
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from concurrent.futures import Future

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # 相机离屏渲染用 EGL，与窗口互不干扰；须先于 mujoco 导入

import mujoco
import numpy as np

from .controller import Controller
from .sim import DECIMATION, DT, G1Sim

FPS = 30


class SkillError(Exception):
    """技能执行失败，信息会返回给大模型。"""


class Runtime:
    def __init__(self, viewer=True, record: str | None = None, realtime=True, scene="basic", skin="default"):
        self.ctl = Controller(G1Sim(scene, skin))
        self.sim = self.ctl.sim
        self.use_viewer, self.record, self.realtime = viewer, record, realtime
        self.cancel = threading.Event()
        self.closing = threading.Event()
        self._jobs: queue.Queue[tuple] = queue.Queue()
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    # ---- 供其他线程调用 ----
    def call(self, fn):
        """在仿真线程中执行 fn() 并返回结果。"""
        fut: Future = Future()
        self._jobs.put((fn, fut))
        while True:
            try:
                return fut.result(timeout=0.5)
            except TimeoutError:
                if fut.done():
                    raise
                if self.closing.is_set():
                    raise SkillError("仿真已关闭") from None

    def wait(self, done, timeout: float) -> bool:
        """等待 done() 为真，timeout 按仿真时间计。超时返回 False；摔倒或被取消则抛 SkillError。"""
        def check():
            return self.ctl.fallen, bool(done()), self.sim.time
        end = self.call(lambda: self.sim.time) + timeout
        while True:
            fallen, ok, now = self.call(check)
            if self.cancel.is_set():
                self.call(self.ctl.stop)
                raise SkillError("用户要求停止，机器人已原地站住")
            if fallen:
                raise SkillError("机器人摔倒了，请调用 get_up 爬起来")
            if ok or now >= end:
                return ok
            time.sleep(0.02 if self.realtime else 0.001)

    def sleep(self, seconds: float):
        self.wait(lambda: False, seconds)

    def snapshot(self, camera="head", size=(640, 480)) -> np.ndarray:
        return self.call(lambda: self._render(camera, size))

    # ---- 仿真线程 ----
    def _render(self, camera, size) -> np.ndarray:
        if size not in self._renderers:
            self._renderers[size] = mujoco.Renderer(self.sim.model, size[1], size[0])
        r = self._renderers[size]
        r.update_scene(self.sim.data, camera)
        return r.render()

    def _chase_camera(self) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [*self.sim.pos[:2], self.sim.pos[2] - self.sim.altitude + 0.8]
        cam.distance, cam.azimuth, cam.elevation = 4.0, 130, -18
        return cam

    def _run_jobs(self):
        while True:
            try:
                fn, fut = self._jobs.get_nowait()
            except queue.Empty:
                return
            try:
                fut.set_result(fn())
            except Exception as e:  # 异常交给调用方线程
                fut.set_exception(e)

    def run(self):
        """在主线程中运行，直到窗口关闭或 closing 被设置。"""
        viewer = writer = None
        viewer_threads: set[threading.Thread] = set()
        try:
            self._render("head", (640, 480))  # 提前初始化，避免首次拍照时卡顿
            if self.use_viewer:
                import mujoco.viewer
                before = set(threading.enumerate())
                viewer = mujoco.viewer.launch_passive(self.sim.model, self.sim.data,
                                                      show_left_ui=False, show_right_ui=False)
                viewer_threads = set(threading.enumerate()) - before
                viewer.cam.lookat[:] = [0, 0, 0.8]
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5.0, 130, -18
            if self.record:
                import imageio
                writer = imageio.get_writer(self.record, fps=FPS, macro_block_size=8)
            next_frame = self.sim.time
            wall0, sim0 = time.perf_counter(), self.sim.time
            while not self.closing.is_set() and (viewer is None or viewer.is_running()):
                self._run_jobs()
                if self.sim.time < next_frame - 1.0:  # 刚重置过
                    next_frame = self.sim.time
                    wall0, sim0 = time.perf_counter(), self.sim.time
                for _ in range(DECIMATION):
                    self.ctl.step()
                if self.sim.time >= next_frame:
                    next_frame += 1 / FPS
                    if viewer:
                        viewer.cam.lookat[:2] += 0.1 * (self.sim.pos[:2] - viewer.cam.lookat[:2])
                        viewer.sync()
                    if writer:
                        writer.append_data(self._render(self._chase_camera(), (1280, 720)))
                if self.realtime:
                    lag = (self.sim.time - sim0) - (time.perf_counter() - wall0)
                    if lag > 0:
                        time.sleep(lag)
                    elif lag < -0.5:  # 跟不上时不追赶
                        wall0, sim0 = time.perf_counter(), self.sim.time
        finally:
            self.closing.set()
            if writer:
                writer.close()
            for r in self._renderers.values():
                r.close()
            if viewer:
                viewer.close()
                for t in viewer_threads:  # close() 不等待窗口线程，直接退出会段错误
                    t.join(timeout=3)
