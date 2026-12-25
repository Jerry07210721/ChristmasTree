"""Launch the interactive procedural winter scene."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import moderngl
import numpy as np
import pygame

from .core import CAMERA_HOME_TARGET, clamp_camera_target
from .geometry import build_world
from .renderer import EFFECTS, Renderer

DEFAULT_OFF_EFFECTS = ("fireworks", "lasers")


class LoadingScreen:
    """Responsive OpenGL loading screen with a drawn progress bar and status text."""

    VS = """#version 330
in vec2 in_pos;
out vec2 uv;
void main() {
    uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""
    FS = """#version 330
in vec2 uv;
uniform sampler2D frame_tex;
out vec4 fragColor;
void main() {
    fragColor = vec4(texture(frame_tex, vec2(uv.x, 1.0 - uv.y)).rgb, 1.0);
}
"""

    def __init__(self, ctx, width, height):
        self.ctx = ctx
        self.width, self.height = max(1, width), max(1, height)
        self.program = ctx.program(vertex_shader=self.VS, fragment_shader=self.FS)
        self.buffer = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.vao = ctx.vertex_array(self.program, [(self.buffer, "2f", "in_pos")])
        self.texture = None
        self.bg = None
        self.closed = False
        self.last_draw = 0.0
        self.last_text = None
        self.last_frac = -1.0
        pygame.font.init()
        self._rebuild()

    def _font(self, size, bold=False):
        return pygame.font.SysFont("microsoftyahei,simhei,segoeui", size, bold=bold)

    def _rebuild(self):
        if self.texture is not None:
            self.texture.release()
        self.texture = self.ctx.texture((self.width, self.height), 3)
        self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        w, h = self.width, self.height
        # night gradient backdrop
        bg = pygame.Surface((w, h))
        top, bottom = (4, 9, 22), (13, 28, 55)
        for y in range(h):
            t = y / max(h - 1, 1)
            bg.fill((int(top[0] + (bottom[0] - top[0]) * t),
                     int(top[1] + (bottom[1] - top[1]) * t),
                     int(top[2] + (bottom[2] - top[2]) * t)), (0, y, w, 1))
        glow = pygame.Surface((w, h), pygame.SRCALPHA)
        for i in range(6):
            pygame.draw.ellipse(glow, (26, 190, 148, 5 + i * 4),
                                pygame.Rect(-int(w * 0.28) + i * 26, -int(h * 0.42) + i * 12,
                                            int(w * 0.95), int(h * 0.58)))
            pygame.draw.ellipse(glow, (40, 128, 228, 4 + i * 3),
                                pygame.Rect(int(w * 0.36) - i * 22, -int(h * 0.36) + i * 11,
                                            int(w * 0.88), int(h * 0.52)))
        for i in range(4):
            pygame.draw.ellipse(glow, (250, 170, 86, 4 + i * 4),
                                pygame.Rect(int(w * 0.24) - i * 36, int(h * 0.68) - i * 22,
                                            int(w * 0.52), int(h * 0.38)))
        if hasattr(pygame.transform, "gaussian_blur"):
            glow = pygame.transform.gaussian_blur(glow, max(6, int(h * 0.045)))
        bg.blit(glow, (0, 0))
        self.bg = bg
        s = min(w / 1280.0, h / 720.0)
        self.title_font = self._font(max(24, int(52 * s)), bold=True)
        self.sub_font = self._font(max(13, int(20 * s)))
        self.status_font = self._font(max(13, int(19 * s)))
        self.pct_font = self._font(max(13, int(18 * s)), bold=True)
        self.last_frac = -1.0
        self.last_text = None

    def _compose(self, frac, text):
        w, h = self.width, self.height
        s = min(w / 1280.0, h / 720.0)
        surface = self.bg.copy()
        cx = w // 2
        title = self.title_font.render("AURORA NOEL", True, (218, 238, 255))
        surface.blit(title, title.get_rect(center=(cx, int(h * 0.28))))
        sub = self.sub_font.render("圣诞冬夜 · 程序化 3D 雪景", True, (124, 178, 214))
        surface.blit(sub, sub.get_rect(center=(cx, int(h * 0.28) + int(64 * s))))
        status = self.status_font.render(text, True, (198, 218, 240))
        surface.blit(status, status.get_rect(center=(cx, int(h * 0.58))))
        bar_w = int(w * 0.44)
        bar_h = max(8, int(14 * s))
        bx, by = cx - bar_w // 2, int(h * 0.67)
        radius = bar_h // 2
        pygame.draw.rect(surface, (19, 33, 60), (bx - 3, by - 3, bar_w + 6, bar_h + 6),
                         border_radius=radius + 2)
        pygame.draw.rect(surface, (9, 18, 37), (bx, by, bar_w, bar_h), border_radius=radius)
        fill = int(bar_w * max(0.0, min(1.0, frac)))
        if fill > 0:
            pygame.draw.rect(surface, (92, 228, 186), (bx, by, fill, bar_h),
                             border_radius=min(radius, max(0, fill // 2)))
            if fill > 8:
                pygame.draw.rect(surface, (188, 255, 230),
                                 (bx + 4, by + 2, fill - 8, max(2, bar_h // 4)),
                                 border_radius=max(1, bar_h // 8))
            sweep = (time.perf_counter() * 0.45) % 1.0
            sx = bx + int((fill + 90) * sweep) - 90
            x0, x1 = max(bx, sx), min(bx + fill, sx + 46)
            if x1 - x0 > 2:
                pygame.draw.rect(surface, (206, 255, 236), (x0, by, x1 - x0, bar_h),
                                 border_radius=2)
        pct = self.pct_font.render(f"{int(frac * 100)}%", True, (150, 238, 210))
        surface.blit(pct, pct.get_rect(center=(cx, by + bar_h + int(28 * s))))
        hint = self.sub_font.render("正在生成雪景，窗口保持响应，请稍候", True, (94, 126, 156))
        surface.blit(hint, hint.get_rect(center=(cx, int(h * 0.92))))
        return surface

    def _present(self, frac, text):
        surface = self._compose(frac, text)
        if hasattr(pygame.image, "tobytes"):
            pixels = pygame.image.tobytes(surface, "RGB")
        else:
            pixels = pygame.image.tostring(surface, "RGB")
        self.texture.write(pixels)
        ctx = self.ctx
        ctx.screen.use()
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        self.program["frame_tex"].value = 0
        self.texture.use(0)
        self.vao.render(moderngl.TRIANGLE_STRIP)
        pygame.display.flip()
        self.last_draw = time.perf_counter()
        self.last_frac = frac
        self.last_text = text

    def update(self, frac, text, force=False):
        if self.closed:
            return
        resized = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit(0)
            if event.type == pygame.VIDEORESIZE:
                self.width, self.height = max(1, event.w), max(1, event.h)
                self._rebuild()
                resized = True
        frac = max(0.0, min(1.0, float(frac)))
        now = time.perf_counter()
        changed = text != self.last_text or abs(frac - self.last_frac) >= 0.01
        if not (force or resized) and (not changed or now - self.last_draw < 0.04):
            return
        self._present(frac, text)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for res in (self.vao, self.buffer, self.program, self.texture):
            if res is not None:
                res.release()
        self.texture = None
        self.bg = None


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def save_screenshot(framebuffer, path, size):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = framebuffer.read(viewport=(0, 0, *size), components=3, alignment=1)
    image = pygame.image.frombytes(pixels, size, "RGB", flipped=True)
    pygame.image.save(image, str(path))
    print(f"Screenshot saved: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aurora Noel: a procedural 3D winter scene")
    parser.add_argument("--width", type=positive_int, default=1280)
    parser.add_argument("--height", type=positive_int, default=720)
    parser.add_argument("--frames", type=positive_int, help="exit after this many frames")
    parser.add_argument("--screenshot", help="save the final frame to a PNG file")
    parser.add_argument("--time", type=float, default=None, help="render at a fixed animation time in seconds")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--4k", dest="wallpaper", action="store_true",
                        help="render the screenshot offscreen at 3840x2160")
    parser.add_argument("--no-effect", action="append", choices=EFFECTS, default=[],
                        metavar="EFFECT", help="disable an effect; repeat for multiple effects: " + ", ".join(EFFECTS))
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.time is not None and not math.isfinite(args.time):
        parser.error("--time must be finite")
    if args.wallpaper and not args.screenshot:
        parser.error("--4k requires --screenshot")
    if args.screenshot and args.frames is None:
        args.frames = 1

    pygame.init()
    renderer = None
    loader = None
    wallpaper_buffer = None
    wallpaper_color = None
    wallpaper_depth = None
    try:
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
        pygame.display.set_mode((args.width, args.height), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
        pygame.display.set_caption("Aurora Noel | loading...")
        ctx = moderngl.create_context(require=330)
        print("Generating the winter scene, please wait...", flush=True)
        loader = LoadingScreen(ctx, args.width, args.height)
        loader.update(0.03, "唤醒冬夜星空…", force=True)

        def on_build_progress(fraction, message):
            loader.update(0.03 + 0.42 * fraction, message)

        world = build_world(seed=args.seed, verbose=args.verbose, progress=on_build_progress)

        def on_render_progress(fraction, message):
            if message == "pump":
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        raise SystemExit(0)
                return
            loader.update(0.45 + 0.30 * fraction, message)

        renderer = Renderer(ctx, world, args.width, args.height, progress=on_render_progress)
        del world
        for effect in DEFAULT_OFF_EFFECTS:
            renderer.effects[effect] = False
        for effect in args.no_effect:
            renderer.effects[effect] = False
        if args.wallpaper:
            loader.update(0.74, "准备 4K 壁纸画布…", force=True)
            size = (3840, 2160)
            if max(size) > min(ctx.info["GL_MAX_TEXTURE_SIZE"], ctx.info["GL_MAX_RENDERBUFFER_SIZE"]):
                raise RuntimeError("The OpenGL device does not support a 3840x2160 render target")
            wallpaper_color = ctx.texture(size, 4)
            wallpaper_depth = ctx.depth_renderbuffer(size)
            wallpaper_buffer = ctx.framebuffer(wallpaper_color, wallpaper_depth)
            renderer.resize(*size)
        loader.update(0.78, "渲染首帧雪景，请稍候…", force=True)
        loader.close()
        loader = None
        pygame.display.set_caption("Aurora Noel | drag orbit · scroll zoom · WASD/arrows move · Q/E height · R reset · O/T/C cats · F12 save")
        print("Effects: " + ", ".join(f"{i % 10}={name}" for i, name in enumerate(EFFECTS, 1)), flush=True)
        print("Camera: drag=orbit, wheel=zoom, WASD/arrows=move, Q/E=down/up, R=reset, F12=save", flush=True)
        print("Cats: O=orange cat, T=tabby cat, C=all cats + bauble", flush=True)
        yaw, pitch, distance = 0.0, 0.18, 26.0
        target = CAMERA_HOME_TARGET.copy()
        clock = pygame.time.Clock()
        start = time.perf_counter()
        last_frame = start
        frame = 0
        running = True
        dragging = False
        screenshot_requested = False
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_F12, pygame.K_p):
                        screenshot_requested = True
                    elif event.key == pygame.K_r:
                        yaw, pitch, distance = 0.0, 0.18, 26.0
                        target = CAMERA_HOME_TARGET.copy()
                        print("camera: reset to home", flush=True)
                    elif event.key == pygame.K_o:
                        renderer.show["cat_orange"] = not renderer.show["cat_orange"]
                        print(f"orange cat: {'on' if renderer.show['cat_orange'] else 'off'}", flush=True)
                    elif event.key == pygame.K_t:
                        renderer.show["cat_tabby"] = not renderer.show["cat_tabby"]
                        print(f"tabby cat: {'on' if renderer.show['cat_tabby'] else 'off'}", flush=True)
                    elif event.key == pygame.K_c:
                        cats_on = not (renderer.show["cat_orange"] or renderer.show["cat_tabby"])
                        for cat_key in ("cat_orange", "cat_tabby", "cat_toy"):
                            renderer.show[cat_key] = cats_on
                        print(f"cats: {'on' if cats_on else 'off'}", flush=True)
                    elif pygame.K_0 <= event.key <= pygame.K_9:
                        index = (event.key - pygame.K_1) % 10
                        name = EFFECTS[index]
                        renderer.effects[name] = not renderer.effects[name]
                        print(f"{name}: {'on' if renderer.effects[name] else 'off'}", flush=True)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        dragging = True
                    elif event.button == 4:
                        distance = max(12.0, distance - 1.5)
                    elif event.button == 5:
                        distance = min(55.0, distance + 1.5)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging = False
                elif event.type == pygame.MOUSEMOTION and dragging:
                    yaw -= event.rel[0] * 0.005
                    pitch = max(-0.02, min(1.0, pitch + event.rel[1] * 0.005))
                elif event.type == pygame.VIDEORESIZE and not args.wallpaper:
                    renderer.resize(event.w, event.h)
            if not running:
                break
            now = time.perf_counter()
            dt = max(0.0, min(0.06, now - last_frame))
            last_frame = now
            keys = pygame.key.get_pressed()
            move = np.zeros(3, dtype=np.float64)
            fwd = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
            right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                move += fwd
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                move -= fwd
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                move -= right
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                move += right
            if keys[pygame.K_e] or keys[pygame.K_PAGEUP]:
                move[1] += 1.0
            if keys[pygame.K_q] or keys[pygame.K_PAGEDOWN]:
                move[1] -= 1.0
            if np.linalg.norm(move) > 1e-6 and dt > 0.0:
                horizontal = np.array([move[0], 0.0, move[2]])
                hl = np.linalg.norm(horizontal)
                if hl > 1.0:
                    horizontal /= hl
                h_speed = 4.5 + 0.10 * distance
                target = target + horizontal * (h_speed * dt)
                target[1] += np.clip(move[1], -1.0, 1.0) * 3.2 * dt
                target = clamp_camera_target(target)
            elapsed = args.time if args.time is not None else now - start
            renderer.render(elapsed, yaw, pitch, distance, wallpaper_buffer, target=target)
            frame += 1
            if screenshot_requested:
                save_screenshot(wallpaper_buffer if wallpaper_buffer is not None else ctx.screen, Path("screenshots") / time.strftime("aurora-noel-%Y%m%d-%H%M%S.png"), (renderer.width, renderer.height))
                screenshot_requested = False
            if args.frames is not None and frame >= args.frames:
                if args.screenshot:
                    save_screenshot(wallpaper_buffer if wallpaper_buffer is not None else ctx.screen, args.screenshot, (renderer.width, renderer.height))
                running = False
            pygame.display.flip()
            clock.tick(60)
    finally:
        if loader is not None:
            loader.close()
        if renderer is not None:
            renderer.release()
        if wallpaper_buffer is not None:
            wallpaper_buffer.release()
        if wallpaper_color is not None:
            wallpaper_color.release()
        if wallpaper_depth is not None:
            wallpaper_depth.release()
        pygame.quit()


if __name__ == "__main__":
    main()
