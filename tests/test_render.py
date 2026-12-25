"""End-to-end smoke tests; these require a desktop and OpenGL 3.3."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pygame
import moderngl

from winterland.geometry import build_world
from winterland.renderer import EFFECTS, Renderer


ROOT = Path(__file__).resolve().parents[1]


class RenderTest(unittest.TestCase):
    def test_screenshot_and_animation(self):
        with tempfile.TemporaryDirectory() as directory:
            images = []
            for moment in (3, 8):
                path = Path(directory) / f"frame-{moment}.png"
                result = subprocess.run(
                    [sys.executable, "-m", "winterland", "--width", "480",
                     "--height", "270", "--time", str(moment), "--screenshot", str(path)],
                    cwd=ROOT, capture_output=True, text=True, timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue(path.is_file())
                image = pygame.image.load(str(path))
                self.assertEqual(image.get_size(), (480, 270))
                images.append(pygame.surfarray.array3d(image).astype(np.int16))
            self.assertGreater(np.mean(np.abs(images[0] - images[1])), 0.1)
            self.assertGreater(np.std(images[0]), 10)

    def test_invalid_width_is_rejected(self):
        result = subprocess.run(
            [sys.executable, "-m", "winterland", "--width", "0"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be a positive integer", result.stderr)

    def test_4k_screenshot_is_independent_of_window_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wallpaper.png"
            result = subprocess.run(
                [sys.executable, "-m", "winterland", "--width", "480", "--height", "270",
                 "--4k", "--time", "1", "--no-effect", "lasers", "--screenshot", str(path)],
                cwd=ROOT, capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            image = pygame.image.load(str(path))
            self.assertEqual(image.get_size(), (3840, 2160))
            self.assertGreater(np.std(pygame.surfarray.array3d(image)), 10)

    def test_effects_can_be_toggled_individually(self):
        pygame.init()
        renderer = None
        try:
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
            pygame.display.set_mode((640, 360), pygame.OPENGL | pygame.DOUBLEBUF)
            ctx = moderngl.create_context(require=330)
            renderer = Renderer(ctx, build_world(), 640, 360)

            def render():
                renderer.render(1, 0, 0.18, 26)
                return np.frombuffer(ctx.screen.read(components=3, alignment=1), dtype=np.uint8).copy()

            original = render()
            for name in EFFECTS:
                with self.subTest(effect=name):
                    renderer.effects[name] = False
                    changed = render()
                    renderer.effects[name] = True
                    self.assertGreater(np.count_nonzero(original != changed), 0)
                    np.testing.assert_array_equal(render(), original)
        finally:
            if renderer is not None:
                renderer.release()
            pygame.quit()


if __name__ == "__main__":
    unittest.main()
