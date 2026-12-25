"""HDR OpenGL renderer: planar ice reflection, filmic bloom, procedural detail."""
from __future__ import annotations

import math

import moderngl
import numpy as np

from .core import (CAMERA_HOME_TARGET, STAR_POS, camera_effective_distance,
                   clamp_camera_target, look_at, mat_bytes, perspective)
from . import shaders as S

EFFECTS = ("stars", "galaxy", "moon", "aurora", "glows", "magic",
           "snowfall", "fireworks", "lasers", "reflection")

BLOOM_LEVELS = 5
BLOOM_THRESHOLD = 0.95
BLOOM_STRENGTH = 0.42
EXPOSURE = 1.05
REFLECTION_CLIP = 0.018


def _mat(prog, name, matrix):
    if name in prog:
        prog[name].write(mat_bytes(matrix))


def _set(prog, name, value):
    if name in prog:
        prog[name].value = value


class Renderer:
    def __init__(self, ctx, world, width, height, progress=None):
        self.ctx = ctx
        self.effects = {name: True for name in EFFECTS}
        self._progress = progress
        self._first_frame = True
        self._pump_count = 0
        self.resources = []
        self.fbo_resources = []
        self.width = max(1, width)
        self.height = max(1, height)
        self.scene_tex = self.scene_fbo = self.refl_tex = self.refl_fbo = None
        self.bloom_a = []
        self.bloom_b = []
        self.bloom_sizes = []

        # Only three GL programs are used; merging them cuts the driver's
        # per-program compile/pipeline overhead dramatically at startup.
        self.surface = self._program(S.SURFACE_VS, S.SURFACE_FS)
        if progress is not None:
            progress(0.25, "编译场景着色器")
        self.particles_prog = self._program(S.PARTICLE_VS, S.PARTICLE_FS)
        if progress is not None:
            progress(0.50, "编译粒子着色器")
        self.screen = self._program(S.FULLSCREEN_VS, S.SCREEN_FS)
        if progress is not None:
            progress(0.75, "编译天空与后期着色器")

        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self.fs_screen = self._vao(self.screen, quad, "2f", "in_pos")

        # ---- world meshes: key -> (vao, mesh_mode, reflect, snow_mode) -----
        self.meshes = {}
        self._mesh("terrain", world["terrain_pos"], "3f 3f", ("in_pos", "in_normal"),
                   indices=world["terrain_idx"], mode=0, snow_mode=0, reflect=True)
        self._mesh("mountains", world["mountains"], "3f 3f", ("in_pos", "in_normal"),
                   mode=0, snow_mode=1, reflect=True)
        self._mesh("snow_near", world["snow_near"], "3f 3f", ("in_pos", "in_normal"),
                   mode=0, snow_mode=2, reflect=True)
        self._mesh("snow_patches", world["snow_patches"], "3f 3f", ("in_pos", "in_normal"),
                   mode=0, snow_mode=3, reflect=False)
        self._mesh("foliage", world["foliage"], "3f 3f 3f 1f",
                   ("in_pos", "in_normal", "in_color", "in_frost"), mode=1, reflect=True)
        self._mesh("ornaments", world["ornaments"], "3f 3f 1f 3f 1f 3f 1f 1f",
                   ("in_pos", "in_normal", "in_part", "in_center", "in_radius",
                    "in_color", "in_seed", "in_style"), mode=2, reflect=True)
        self._mesh("gifts", world["gifts"], "3f 3f 3f 1f",
                   ("in_pos", "in_normal", "in_color", "in_kind"), mode=3, reflect=True)
        self._mesh("ribbons", world["ribbons"], "3f 3f 2f",
                   ("in_pos", "in_normal", "in_uv"), mode=4, reflect=True)
        self._mesh("star", world["star"], "3f 3f", ("in_pos", "in_normal"),
                   mode=5, reflect=True)
        self._mesh("bulbs", world["bulbs"], "3f 3f 3f 1f",
                   ("in_pos", "in_normal", "in_color", "in_phase"), mode=6, reflect=True)
        self._mesh("ice_solids", world["ice_solids"], "3f 3f 3f 1f",
                   ("in_pos", "in_normal", "in_tint", "in_rough"), mode=7, reflect=True)
        for key in ("cat_orange", "cat_tabby", "cat_toy"):
            self._mesh(key, world[key], "3f 3f 3f 1f",
                       ("in_pos", "in_normal", "in_color", "in_kind"), mode=9, reflect=True)
        self.show = {"cat_orange": True, "cat_tabby": True, "cat_toy": True}

        self.lake_vao = self._vao(
            self.surface,
            np.array([[-31, 0.012, -27], [31, 0.012, -27], [31, 0.012, 33],
                      [-31, 0.012, -27], [31, 0.012, 33], [-31, 0.012, 33]], dtype="f4"),
            "3f", "in_pos")

        # ---- additive particle systems: (effect name, part_mode, vao) ------
        self.particles = []
        self._particle("glows", 0, world["glows"], "2f 3f 3f 1f 1f 1f",
                       ("corner", "center", "tint", "size", "phase", "kind"))
        self._particle("laser_glows", 0, world["laser_glows"], "2f 3f 3f 1f 1f 1f",
                       ("corner", "center", "tint", "size", "phase", "kind"))
        self._particle("magic", 1, world["magic"], "2f 4f 4f 3f",
                       ("corner", "p0", "p1", "tint"))
        self._particle("snowfall", 2, world["snowfall"], "2f 4f 4f",
                       ("corner", "p0", "p1"))
        self._particle("fireworks", 3, world["fireworks"], "2f 3f 3f 3f 3f 4f 1f",
                       ("corner", "center", "col_a", "col_b", "timing", "direction", "size"))
        self._particle("lasers", 4, world["lasers"], "2f 3f 3f 4f 4f 1f",
                       ("corner", "center", "tint", "motion", "laser_timing", "phase"))

        self.resize(width, height)

    def _pump(self):
        if self._first_frame and self._progress is not None:
            self._pump_count += 1
            fraction = 0.75 + min(0.24, 0.02 * self._pump_count)
            self._progress(fraction, "pump")

    # ------------------------------------------------------------------ setup
    def _program(self, vertex, fragment):
        prog = self.ctx.program(vertex_shader=vertex, fragment_shader=fragment)
        self.resources.append(prog)
        return prog

    def _vao(self, program, data, fmt, *attrs, indices=None):
        buffer = self.ctx.buffer(np.ascontiguousarray(data).tobytes())
        self.resources.append(buffer)
        index_buffer = None
        if indices is not None:
            index_buffer = self.ctx.buffer(np.ascontiguousarray(indices).tobytes())
            self.resources.append(index_buffer)
        vao = self.ctx.vertex_array(program, [(buffer, fmt, *attrs)],
                                    index_buffer=index_buffer, index_element_size=4)
        self.resources.append(vao)
        return vao

    def _mesh(self, key, data, fmt, attrs, indices=None, mode=0, snow_mode=0, reflect=True):
        vao = self._vao(self.surface, data, fmt, *attrs, indices=indices)
        self.meshes[key] = (vao, mode, reflect, snow_mode)

    def _particle(self, name, mode, data, fmt, attrs):
        vao = self._vao(self.particles_prog, data, fmt, *attrs)
        self.particles.append((name, mode, vao))

    def _make_fbo(self, size, dtype="f2", depth=True, filter_=moderngl.LINEAR):
        ctx = self.ctx
        tex = ctx.texture(size, 4, dtype=dtype)
        tex.filter = (filter_, filter_)
        tex.repeat_x = False
        tex.repeat_y = False
        depth_rb = ctx.depth_renderbuffer(size) if depth else None
        fbo = ctx.framebuffer(color_attachments=[tex], depth_attachment=depth_rb)
        self.fbo_resources += [tex, fbo] + ([depth_rb] if depth_rb is not None else [])
        return tex, fbo

    def _release_fbos(self):
        for res in reversed(self.fbo_resources):
            res.release()
        self.fbo_resources = []

    def resize(self, width, height):
        self.width, self.height = max(1, int(width)), max(1, int(height))
        self._release_fbos()
        self.scene_tex, self.scene_fbo = self._make_fbo((self.width, self.height), "f2", True)
        self.refl_tex, self.refl_fbo = self._make_fbo((max(1, self.width // 2), max(1, self.height // 2)), "f2", True)
        self.bloom_a, self.bloom_b, self.bloom_sizes = [], [], []
        size = (max(2, self.width // 2), max(2, self.height // 2))
        for _ in range(BLOOM_LEVELS):
            a_tex, a_fbo = self._make_fbo(size, "f2", False)
            b_tex, b_fbo = self._make_fbo(size, "f2", False)
            self.bloom_a.append((a_tex, a_fbo))
            self.bloom_b.append((b_tex, b_fbo))
            self.bloom_sizes.append(size)
            size = (max(2, size[0] // 2), max(2, size[1] // 2))

    # --------------------------------------------------------------- passes
    def _sky(self, vp, eye, time):
        ctx, p = self.ctx, self.screen
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        _set(p, "pass_mode", 0)
        _mat(p, "inv_vp", np.linalg.inv(vp))
        _set(p, "eye", tuple(float(v) for v in eye))
        _set(p, "time", float(time))
        for name in ("stars", "galaxy", "moon", "aurora"):
            _set(p, "show_" + name, bool(self.effects[name]))
        self.fs_screen.render(moderngl.TRIANGLE_STRIP)
        self._pump()

    def _draw_mesh(self, key, vp, eye, time, reflection):
        vao, mode, reflect, snow_mode = self.meshes[key]
        if not self.show.get(key, True):
            return
        if reflection and not reflect:
            return
        p = self.surface
        _mat(p, "vp", vp)
        _set(p, "eye", tuple(float(v) for v in eye))
        _set(p, "time", float(time))
        _set(p, "clip_y", REFLECTION_CLIP if reflection else -1000.0)
        _set(p, "mesh_mode", mode)
        if mode == 0:
            _set(p, "snow_mode", snow_mode)
        if key == "star":
            _set(p, "star_pos", tuple(float(v) for v in STAR_POS))
            _set(p, "star_rot", 0.22 * math.sin(time * 0.55) - 0.10)
        vao.render()
        self._pump()

    def _draw_lake(self, vp, vp_r, eye, time):
        p = self.surface
        _mat(p, "vp", vp)
        _mat(p, "reflected_vp", vp_r)
        _set(p, "eye", tuple(float(v) for v in eye))
        _set(p, "time", float(time))
        _set(p, "mesh_mode", 8)
        _set(p, "show_reflection", bool(self.effects["reflection"]))
        self.refl_tex.use(0)
        _set(p, "reflection_tex", 0)
        self.lake_vao.render()
        self._pump()

    def _draw_particles(self, vp, view, eye, time, reflection):
        ctx = self.ctx
        p = self.particles_prog
        cr = tuple(float(v) for v in view[0, :3])
        cu = tuple(float(v) for v in view[1, :3])
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<="
        ctx.disable(moderngl.CULL_FACE)
        for name, mode, vao in self.particles:
            if name == "laser_glows":
                if not (self.effects["glows"] and self.effects["lasers"]):
                    continue
            elif name == "lasers":
                if not self.effects["lasers"]:
                    continue
            elif not self.effects[name]:
                continue
            _mat(p, "vp", vp)
            _set(p, "time", float(time))
            _set(p, "eye", tuple(float(v) for v in eye))
            _set(p, "cam_right", cr)
            _set(p, "cam_up", cu)
            _set(p, "part_mode", mode)
            vao.render()
            self._pump()
        ctx.disable(moderngl.BLEND)

    def _draw_sky_and_meshes(self, vp, view, eye, time, reflection, fbo, size):
        ctx = self.ctx
        fbo.use()
        ctx.viewport = (0, 0, *size)
        fbo.depth_mask = True
        fbo.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self._sky(vp, eye, time)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<="
        ctx.disable(moderngl.CULL_FACE)
        order = ["terrain", "mountains", "snow_near", "foliage", "ornaments",
                 "gifts", "cat_orange", "cat_tabby", "cat_toy", "ribbons", "star", "bulbs", "ice_solids"]
        for key in order:
            self._draw_mesh(key, vp, eye, time, reflection)

    def _draw_pass(self, reflection, vp, view, eye, time, fbo, size, vp_r=None):
        ctx = self.ctx
        if reflection:
            self._draw_sky_and_meshes(vp, view, eye, time, True, fbo, size)
            fbo.depth_mask = False
            self._draw_particles(vp, view, eye, time, True)
            fbo.depth_mask = True
            return
        # ---- main HDR pass ----
        self.scene_fbo.use()
        ctx.viewport = (0, 0, *size)
        self.scene_fbo.depth_mask = True
        self.scene_fbo.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self._sky(vp, eye, time)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<="
        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)
        for key in ("terrain", "mountains", "snow_near", "foliage", "ornaments",
                    "gifts", "cat_orange", "cat_tabby", "cat_toy", "ribbons", "star", "bulbs"):
            self._draw_mesh(key, vp, eye, time, False)
        self._draw_lake(vp, vp_r, eye, time)
        self._draw_mesh("ice_solids", vp, eye, time, False)
        # snow floes blend over the black ice with feathered wind-blown rims
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._draw_mesh("snow_patches", vp, eye, time, False)
        ctx.disable(moderngl.BLEND)
        # additive particles
        self.scene_fbo.depth_mask = False
        self._draw_particles(vp, view, eye, time, False)
        self.scene_fbo.depth_mask = True

    def _bloom(self, time):
        ctx, p = self.ctx, self.screen
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        # bright pass -> level 0 A
        tex, fbo = self.bloom_a[0]
        fbo.use()
        ctx.viewport = (0, 0, *self.bloom_sizes[0])
        self.scene_tex.use(0)
        _set(p, "pass_mode", 1)
        _set(p, "scene", 0)
        _set(p, "threshold", BLOOM_THRESHOLD)
        self.fs_screen.render(moderngl.TRIANGLE_STRIP)
        # blur chain
        for i in range(BLOOM_LEVELS):
            w, h = self.bloom_sizes[i]
            a_tex, a_fbo = self.bloom_a[i]
            b_tex, b_fbo = self.bloom_b[i]
            _set(p, "pass_mode", 2)
            _set(p, "tex", 0)
            if i > 0:
                prev_tex = self.bloom_a[i - 1][0]
                a_fbo.use()
                ctx.viewport = (0, 0, w, h)
                prev_tex.use(0)
                _set(p, "dir", (0.0, 0.0))
                self.fs_screen.render(moderngl.TRIANGLE_STRIP)
            b_fbo.use()
            ctx.viewport = (0, 0, w, h)
            a_tex.use(0)
            _set(p, "dir", (1.15 / w, 0.0))
            self.fs_screen.render(moderngl.TRIANGLE_STRIP)
            a_fbo.use()
            ctx.viewport = (0, 0, w, h)
            b_tex.use(0)
            _set(p, "dir", (0.0, 1.15 / h))
            self.fs_screen.render(moderngl.TRIANGLE_STRIP)

    def _composite(self, target, time):
        ctx, p = self.ctx, self.screen
        target.use()
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.scene_tex.use(0)
        _set(p, "pass_mode", 3)
        _set(p, "scene", 0)
        for i in range(BLOOM_LEVELS):
            self.bloom_a[i][0].use(i + 1)
            _set(p, f"b{i}", i + 1)
        _set(p, "exposure", EXPOSURE)
        _set(p, "bloom_strength", BLOOM_STRENGTH)
        _set(p, "time", float(time))
        self.fs_screen.render(moderngl.TRIANGLE_STRIP)
        self._pump()

    # ---------------------------------------------------------------- public
    def render(self, time, yaw, pitch, distance, target_buffer=None, target=None):
        ctx = self.ctx
        target_buffer = ctx.screen if target_buffer is None else target_buffer
        target = CAMERA_HOME_TARGET.copy() if target is None else clamp_camera_target(target)
        distance = camera_effective_distance(target, yaw, pitch, distance)
        eye = target + np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch),
                                 math.cos(yaw) * math.cos(pitch)]) * distance
        projection = perspective(48.0, self.width / self.height, 0.1, 250.0)
        view = look_at(eye, target)
        vp = projection @ view
        reflected_eye = eye.copy()
        reflected_eye[1] = 0.024 - reflected_eye[1]
        reflected_target = target.copy()
        reflected_target[1] = 0.024 - reflected_target[1]
        view_r = look_at(reflected_eye, reflected_target, (0.0, -1.0, 0.0))
        vp_r = projection @ view_r

        if self.effects["reflection"]:
            self._draw_pass(True, vp_r, view_r, reflected_eye, time,
                            self.refl_fbo, self.refl_fbo.size)
        self._draw_pass(False, vp, view, eye, time, self.scene_fbo,
                        (self.width, self.height), vp_r=vp_r)
        self._bloom(time)
        self._composite(target_buffer, time)
        self._first_frame = False

    def release(self):
        self._release_fbos()
        for res in reversed(self.resources):
            res.release()
        self.resources = []
