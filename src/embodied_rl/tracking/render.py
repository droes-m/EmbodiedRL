"""Lightweight 2D (PIL) and 3D (headless MuJoCo) GIF renderer for EmbodiedRL rollouts."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from embodied_rl.eval.evaluator import RewardMode, compute_episode_reward
from embodied_rl.sandbox import SandboxedControllerClient, SandboxError, extract_code, validate_controller_code
from embodied_rl.sim import make_env
from embodied_rl.tasks.spec import TaskSpec


class _SafeCGLContext:
    """macOS headless OpenGL context allowing Apple Software Renderer without WindowServer.

    MuJoCo's default macOS CGLContext requests CGLPFAAccelerated + CGLPFAMultisample,
    which fails with CGLError when no WindowServer display is attached (e.g. SSH / daemon).
    Dropping hardware acceleration and setting CGLPFAAllowOfflineRenderers binds the
    offline software renderer cleanly.
    """

    def __init__(self) -> None:
        from mujoco.cgl import cgl

        self._cgl = cgl
        attrib = cgl.CGLPixelFormatAttribute
        profile = cgl.CGLOpenGLProfile
        attrib_values = (
            attrib.CGLPFAOpenGLProfile,
            profile.CGLOGLPVersion_Legacy,
            attrib.CGLPFAColorSize,
            24,
            attrib.CGLPFAAlphaSize,
            8,
            attrib.CGLPFADepthSize,
            24,
            attrib.CGLPFAStencilSize,
            8,
            attrib.CGLPFAAllowOfflineRenderers,
            0,
        )
        attribs = (ctypes.c_int * len(attrib_values))(*attrib_values)
        self._pix = cgl.CGLPixelFormatObj()
        npix = cgl.GLint()
        cgl.CGLChoosePixelFormat(attribs, ctypes.byref(self._pix), ctypes.byref(npix))
        self._ctx = cgl.CGLContextObj()
        cgl.CGLCreateContext(self._pix, 0, ctypes.byref(self._ctx))
        cgl.CGLSetCurrentContext(self._ctx)
        cgl.CGLLockContext(self._ctx)

    def make_current(self) -> None:
        if self._ctx:
            self._cgl.CGLSetCurrentContext(self._ctx)

    def free(self) -> None:
        try:
            if self._ctx:
                self._cgl.CGLUnlockContext(self._ctx)
                self._cgl.CGLSetCurrentContext(None)
                self._cgl.CGLReleaseContext(self._ctx)
            self._ctx = None
            if self._pix:
                self._cgl.CGLReleasePixelFormat(self._pix)
            self._pix = None
        except Exception:
            pass


class OffscreenMuJoCoRenderer:
    """3-tier headless 3D MuJoCo renderer (native Renderer -> macOS SafeCGL -> error)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        width: int = 320,
        height: int = 240,
        camera: str = "iso",
    ) -> None:
        self.model = model
        self.width = width
        self.height = height
        self.camera = camera
        self.backend = "none"
        self._renderer: mujoco.Renderer | None = None
        self._cgl_ctx: _SafeCGLContext | None = None
        self._mjr_ctx: mujoco.MjrContext | None = None
        self._scene: mujoco.MjvScene | None = None
        self._opt: mujoco.MjvOption | None = None
        self._cam: mujoco.MjvCamera | None = None
        self._viewport: mujoco.MjrRect | None = None
        self._rgb_buf: np.ndarray | None = None

        # Tier 1: standard MuJoCo Renderer (fast hardware CGL in Terminal, EGL/OSMesa on Linux)
        try:
            self._renderer = mujoco.Renderer(model, height=height, width=width)
            self.backend = "mujoco_renderer"
            return
        except Exception:
            self._renderer = None

        # Tier 2: macOS offline software CGL context (headless / no WindowServer)
        if sys.platform == "darwin":
            self._cgl_ctx = _SafeCGLContext()
            self._mjr_ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr_ctx)
            self._scene = mujoco.MjvScene(model, maxgeom=256)
            self._opt = mujoco.MjvOption()
            self._cam = mujoco.MjvCamera()
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cam_id >= 0:
                self._cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self._cam.fixedcamid = cam_id
            else:
                mujoco.mjv_defaultFreeCamera(model, self._cam)
            self._viewport = mujoco.MjrRect(0, 0, width, height)
            self._rgb_buf = np.empty((height, width, 3), dtype=np.uint8)
            self.backend = "macos_cgl_offline"
            return

        raise RuntimeError("No offscreen OpenGL backend available for 3D MuJoCo rendering.")

    def render(self, data: mujoco.MjData, *, camera: str | None = None) -> np.ndarray:
        cam_name = camera or self.camera
        if self._renderer is not None:
            self._renderer.update_scene(data, camera=cam_name)
            return self._renderer.render().copy()

        assert self._cgl_ctx is not None and self._mjr_ctx is not None
        assert self._scene is not None and self._opt is not None and self._cam is not None
        assert self._viewport is not None and self._rgb_buf is not None
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id >= 0:
            self._cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self._cam.fixedcamid = cam_id
        self._cgl_ctx.make_current()
        mujoco.mjv_updateScene(
            self.model,
            data,
            self._opt,
            None,
            self._cam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scene,
        )
        mujoco.mjr_render(self._viewport, self._scene, self._mjr_ctx)
        mujoco.mjr_readPixels(self._rgb_buf, None, self._viewport, self._mjr_ctx)
        return np.flipud(self._rgb_buf).copy()

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self._mjr_ctx is not None:
            try:
                self._mjr_ctx.free()
            except Exception:
                pass
            self._mjr_ctx = None
        if self._cgl_ctx is not None:
            self._cgl_ctx.free()
            self._cgl_ctx = None


def _render_arm3d_2d_fallback(
    *,
    family: str,
    obs: dict,
    dist: float,
    hold_count: int,
    in_goal: bool,
    title: str,
    width: int = 320,
    height: int = 240,
) -> Image.Image:
    """Zero-OpenGL fallback projection (top-down XY + Z bar) for arm3d_* tasks."""
    img = Image.new("RGB", (width, height), (15, 18, 26))
    draw = ImageDraw.Draw(img)
    ee = obs["ee_pos"]
    goal = obs["target"] if family == "arm3d_reach" else obs["hole_pos_est"]
    fz = float(obs["ee_force"][2])

    def _xy(x: float, y: float) -> tuple[float, float]:
        return 40.0 + (x + 0.1) * 260.0, height * 0.5 - y * 220.0

    gx, gy = _xy(goal[0], goal[1])
    ex, ey = _xy(ee[0], ee[1])
    _draw_circle(draw, gx, gy, 10, fill=(30, 120, 75) if in_goal else (22, 62, 46), outline=(74, 222, 128))
    _draw_circle(draw, ex, ey, 6, fill=(250, 204, 21), outline=(254, 249, 195))
    hud = f"{title} | s={obs.get('step', 0):3d} d={dist:.3f} z={ee[2]:.3f} Fz={fz:+.1f}N"
    draw.rectangle((0, 0, width, 20), fill=(15, 18, 26))
    draw.text((6, 4), hud, fill=(226, 232, 240))
    return img


def _overlay_3d_hud(
    rgb: np.ndarray,
    *,
    family: str,
    obs: dict,
    dist: float,
    hold_count: int,
    title: str,
) -> Image.Image:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    w = img.width
    draw.rectangle((0, 0, w, 20), fill=(15, 18, 26))
    step = int(obs.get("step", 0))
    fz = float(obs["ee_force"][2])
    if family == "arm3d_peg_in_hole":
        ez = float(obs["ee_pos"][2])
        hud = f"{title} | s={step:3d} z={ez:.3f} Fz={fz:+.1f}N h={hold_count}"
    else:
        hud = f"{title} | s={step:3d} d={dist:.3f} h={hold_count:2d}"
    draw.text((6, 4), hud, fill=(226, 232, 240))
    return img


def _world_to_px(x: float, y: float, size: int, margin: int = 24) -> tuple[float, float]:
    span = size - 2 * margin
    px = margin + ((x + 1.0) * 0.5) * span
    py = margin + ((1.0 - y) * 0.5) * span
    return px, py


def _radius_px(r_world: float, size: int, margin: int = 24) -> float:
    span = size - 2 * margin
    return r_world * 0.5 * span


def _draw_circle(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    *,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: int = 2,
) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=width)


def _render_frame(
    *,
    family: str,
    obs: dict,
    success_threshold: float,
    dist: float,
    hold_count: int,
    in_goal: bool,
    agent_trail: list[tuple[float, float]],
    puck_trail: list[tuple[float, float]],
    title: str,
    size: int = 360,
) -> Image.Image:
    img = Image.new("RGB", (size, size), (15, 18, 26))
    draw = ImageDraw.Draw(img)
    margin = 28

    # Workspace border & subtle grid
    draw.rectangle((margin, margin, size - margin, size - margin), outline=(52, 60, 78), width=2)
    for g in (-0.5, 0.0, 0.5):
        gx, _ = _world_to_px(g, 0.0, size, margin)
        _, gy = _world_to_px(0.0, g, size, margin)
        draw.line((gx, margin, gx, size - margin), fill=(28, 33, 46), width=1)
        draw.line((margin, gy, size - margin, gy), fill=(28, 33, 46), width=1)

    # Target zone
    tx, ty = obs["target"]
    tcx, tcy = _world_to_px(tx, ty, size, margin)
    tr = _radius_px(success_threshold, size, margin)
    goal_fill = (30, 120, 75) if in_goal else (22, 62, 46)
    goal_outline = (74, 222, 128) if in_goal else (52, 168, 108)
    _draw_circle(draw, tcx, tcy, tr, fill=goal_fill, outline=goal_outline, width=2)
    draw.line((tcx - 5, tcy, tcx + 5, tcy), fill=goal_outline, width=1)
    draw.line((tcx, tcy - 5, tcx, tcy + 5), fill=goal_outline, width=1)

    # Trails
    if len(agent_trail) > 1:
        pts = [_world_to_px(x, y, size, margin) for x, y in agent_trail[-80:]]
        draw.line(pts, fill=(56, 130, 210), width=2)
    if len(puck_trail) > 1:
        pts = [_world_to_px(x, y, size, margin) for x, y in puck_trail[-80:]]
        draw.line(pts, fill=(217, 119, 6), width=2)

    if family == "planar_reach":
        ax, ay = obs["pos"]
        acx, acy = _world_to_px(ax, ay, size, margin)
        ar = _radius_px(0.05, size, margin)
        _draw_circle(draw, acx, acy, ar, fill=(59, 130, 246), outline=(191, 219, 254), width=2)
    elif family == "two_link_arm":
        bx, by = _world_to_px(0.0, 0.0, size, margin)
        elx, ely = _world_to_px(obs["elbow_pos"][0], obs["elbow_pos"][1], size, margin)
        eex, eey = _world_to_px(obs["ee_pos"][0], obs["ee_pos"][1], size, margin)
        # Arm segments
        draw.line((bx, by, elx, ely), fill=(96, 165, 250), width=7)
        draw.line((elx, ely, eex, eey), fill=(34, 211, 238), width=5)
        # Base, elbow, end-effector joints
        _draw_circle(draw, bx, by, 7, fill=(148, 163, 184), outline=(226, 232, 240), width=2)
        _draw_circle(draw, elx, ely, 6, fill=(59, 130, 246), outline=(219, 234, 254), width=2)
        _draw_circle(draw, eex, eey, 6, fill=(250, 204, 21), outline=(254, 249, 195), width=2)
    else:
        rx, ry = obs["pusher_pos"]
        rcx, rcy = _world_to_px(rx, ry, size, margin)
        rr = _radius_px(0.06, size, margin)
        _draw_circle(draw, rcx, rcy, rr, fill=(59, 130, 246), outline=(191, 219, 254), width=2)

        px, py = obs["puck_pos"]
        pcx, pcy = _world_to_px(px, py, size, margin)
        pr = _radius_px(0.07, size, margin)
        _draw_circle(draw, pcx, pcy, pr, fill=(245, 158, 11), outline=(254, 243, 199), width=2)

    # Top HUD
    step = obs.get("step", 0)
    hud = f"{title} | s={step:3d} d={dist:.2f} hold={hold_count:2d}"
    draw.text((10, 6), hud, fill=(226, 232, 240))
    return img


def record_and_render_gif(
    raw_code: str,
    spec: TaskSpec,
    seed: int,
    out_path: Path,
    *,
    title: str = "",
    reward_mode: RewardMode = "shaped",
    frame_stride: int = 2,
    size: int = 360,
    use_seatbelt: bool = True,
) -> dict:
    """Safely execute a controller on one seed and save a 2D (PIL) or 3D (MuJoCo) rollout GIF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    code = extract_code(raw_code)
    is_valid, err_type, err_msg = validate_controller_code(code)
    if not is_valid:
        return {
            "valid": False,
            "success": False,
            "reward": -1.0,
            "error_type": err_type,
            "error_message": err_msg,
            "gif": None,
        }

    is_3d = spec.family.startswith("arm3d_")
    eff_stride = 4 if (is_3d and frame_stride == 2) else frame_stride
    env = make_env(spec)
    frames: list[Image.Image] = []
    agent_trail: list[tuple[float, float]] = []
    puck_trail: list[tuple[float, float]] = []
    action_norms: list[float] = []
    action_jerks: list[float] = []
    prev_action: np.ndarray | None = None
    label = title or spec.family

    renderer_3d: OffscreenMuJoCoRenderer | None = None
    render_backend = "pil_2d"
    if is_3d:
        width_3d = min(size, 320)
        height_3d = int(round(width_3d * 0.75))
        try:
            renderer_3d = OffscreenMuJoCoRenderer(
                env.model,
                width=width_3d,
                height=height_3d,
                camera="iso",
            )
            render_backend = renderer_3d.backend
        except Exception:
            renderer_3d = None
            render_backend = "pil_3d_fallback"

    try:
        with SandboxedControllerClient(
            code=code,
            action_dim=spec.action_dim,
            use_seatbelt=use_seatbelt,
        ) as client:
            obs, task_info = env.reset(seed)
            client.reset(task_info)
            last_info = {
                "distance": env.initial_distance,
                "hold_count": 0,
                "in_goal": False,
                "success": False,
            }

            def _capture(cur_obs: dict, info: dict) -> None:
                if is_3d:
                    if renderer_3d is not None:
                        rgb = renderer_3d.render(env.data)
                        frames.append(
                            _overlay_3d_hud(
                                rgb,
                                family=spec.family,
                                obs=cur_obs,
                                dist=float(info["distance"]),
                                hold_count=int(info["hold_count"]),
                                title=label,
                            )
                        )
                    else:
                        frames.append(
                            _render_arm3d_2d_fallback(
                                family=spec.family,
                                obs=cur_obs,
                                dist=float(info["distance"]),
                                hold_count=int(info["hold_count"]),
                                in_goal=bool(info["in_goal"]),
                                title=label,
                                width=min(size, 320),
                                height=int(round(min(size, 320) * 0.75)),
                            )
                        )
                    return

                if spec.family == "planar_reach":
                    agent_trail.append((cur_obs["pos"][0], cur_obs["pos"][1]))
                elif spec.family == "two_link_arm":
                    agent_trail.append((cur_obs["ee_pos"][0], cur_obs["ee_pos"][1]))
                else:
                    agent_trail.append((cur_obs["pusher_pos"][0], cur_obs["pusher_pos"][1]))
                    puck_trail.append((cur_obs["puck_pos"][0], cur_obs["puck_pos"][1]))
                frames.append(
                    _render_frame(
                        family=spec.family,
                        obs=cur_obs,
                        success_threshold=spec.success_threshold,
                        dist=float(info["distance"]),
                        hold_count=int(info["hold_count"]),
                        in_goal=bool(info["in_goal"]),
                        agent_trail=agent_trail,
                        puck_trail=puck_trail,
                        title=label,
                        size=size,
                    )
                )

            _capture(obs, last_info)
            done = False
            while not done:
                action = client.act(obs)
                act_arr = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
                if prev_action is not None:
                    diff = act_arr - prev_action
                    action_jerks.append(float(np.mean(diff * diff)))
                prev_action = act_arr
                obs, done, last_info = env.step(act_arr)
                action_norms.append(last_info["action_norm"])
                if done or (env.step_count % eff_stride == 0):
                    _capture(obs, last_info)

    except SandboxError as exc:
        return {
            "valid": False,
            "success": False,
            "reward": -1.0,
            "error_type": exc.error_type,
            "error_message": exc.message,
            "gif": None,
        }
    finally:
        if renderer_3d is not None:
            renderer_3d.close()

    mean_norm = float(np.mean(action_norms)) if action_norms else 0.0
    mean_jerk = float(np.mean(action_jerks)) if action_jerks else 0.0
    reward = compute_episode_reward(
        valid=True,
        success=bool(last_info["success"]),
        initial_distance=env.initial_distance,
        final_distance=float(last_info["distance"]),
        steps_taken=env.step_count,
        max_steps=spec.max_steps,
        mean_action_norm=mean_norm,
        mean_action_jerk=mean_jerk,
        mode=reward_mode,
    )

    if frames:
        # Hold final frame briefly so outcome is easy to see
        frames.extend([frames[-1]] * 6)
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(20 * eff_stride),
            loop=0,
            optimize=True,
        )

    return {
        "valid": True,
        "success": bool(last_info["success"]),
        "reward": reward,
        "steps": env.step_count,
        "final_distance": round(float(last_info["distance"]), 4),
        "gif": out_path.name if frames else None,
        "render_backend": render_backend,
    }
