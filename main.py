"""Interactive ray tracing demo with static ceiling camera and a bouncing fireball.

Features:
	- Static ceiling camera (no spin) looking downward.
	- Click launches a glowing fireball that bounces up to 3 times then vanishes.
	- Emissive radial gradient + point light contribution + flicker/decay.
	- Dynamic internal resolution scaling (UP/DOWN keys) for performance.
	- Press 'f' to save a full 1280x720 frame to frame.png.
	- Optional Numba acceleration placeholder (vector path is typically fast already).
"""

from __future__ import annotations
import math, time
import pygame
import numpy as np

try:
		from numba import njit  # noqa: F401 (placeholder for future accelerated paths)
		NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - numba optional
		NUMBA_AVAILABLE = False

WIDTH, HEIGHT = 1280, 720
FOV = math.radians(70)
ROOM_SIZE = 6.0
BACKGROUND = np.array([8, 8, 12], dtype=np.float32)
AMBIENT = 0.07
SUN_DIR = np.array([1.0, -1.1, -0.7], dtype=np.float32)
SUN_DIR /= np.linalg.norm(SUN_DIR)
FIREBALL_RADIUS = 0.35
FIREBALL_SPEED = 7.0
FIREBALL_BOUNCES = 3
POINT_ATT_LINEAR = 0.32
POINT_ATT_QUAD = 0.38

CAMERA_POS = np.array([0.0, ROOM_SIZE - 0.5, 2.0], dtype=np.float32)
CAMERA_YAW_DEG = 0.0
CAMERA_PITCH_DEG = -58.0

PLANE_COLORS = np.array([
	[150, 140, 155],  # -X
	[160, 150, 150],  # +X
	[60, 60, 65],     # floor
	[120, 120, 130],  # ceiling
	[155, 150, 150],  # -Z
	[150, 160, 150],  # +Z
], dtype=np.float32)

class Sphere:
	def __init__(self, center, radius, color, emissive: bool = False):
		self.center = np.asarray(center, dtype=np.float32)
		self.radius = float(radius)
		self.color = np.asarray(color, dtype=np.float32)
		self.emissive = bool(emissive)

def build_primary_rays(w: int, h: int, fov: float) -> np.ndarray:
	aspect = w / h
	ys = np.linspace(0.5, h - 0.5, h, dtype=np.float32)
	xs = np.linspace(0.5, w - 0.5, w, dtype=np.float32)
	px, py = np.meshgrid(xs, ys)
	ndc_x = (2 * (px / w) - 1) * math.tan(fov / 2) * aspect
	ndc_y = (1 - 2 * (py / h)) * math.tan(fov / 2)
	dirs = np.dstack((ndc_x, ndc_y, -np.ones_like(ndc_x)))
	norms = np.linalg.norm(dirs, axis=2, keepdims=True)
	return (dirs / norms).astype(np.float32)

def apply_camera_orientation(vectors: np.ndarray, yaw_deg: float, pitch_deg: float) -> np.ndarray:
	yaw = math.radians(yaw_deg)
	pitch = math.radians(pitch_deg)
	cy, sy = math.cos(yaw), math.sin(yaw)
	cp, sp = math.cos(pitch), math.sin(pitch)
	x = vectors[..., 0] * cy + vectors[..., 2] * sy
	z = -vectors[..., 0] * sy + vectors[..., 2] * cy
	y = vectors[..., 1]
	y2 = y * cp - z * sp
	z2 = y * sp + z * cp
	out = vectors.copy()
	out[..., 0] = x
	out[..., 1] = y2
	out[..., 2] = z2
	out /= np.linalg.norm(out, axis=2, keepdims=True)
	return out

def intersect_spheres(camera: np.ndarray, dirs: np.ndarray, spheres: list[Sphere]):
	H, W, _ = dirs.shape
	t_min = np.full((H, W), np.inf, dtype=np.float32)
	hit_id = np.full((H, W), -1, dtype=np.int32)
	normals = np.zeros((H, W, 3), dtype=np.float32)
	base_col = np.zeros((H, W, 3), dtype=np.float32)
	flat_dirs = dirs.reshape(-1, 3)
	for i, s in enumerate(spheres):
		oc = camera - s.center
		oc_rep = np.broadcast_to(oc, flat_dirs.shape)
		b = 2 * np.einsum('ij,ij->i', oc_rep, flat_dirs)
		c = np.einsum('ij,ij->i', oc_rep, oc_rep) - s.radius * s.radius
		disc = b * b - 4 * c
		mask = disc > 0
		if not np.any(mask):
			continue
		sqrt_disc = np.zeros_like(disc)
		sqrt_disc[mask] = np.sqrt(disc[mask])
		t = (-b - sqrt_disc) * 0.5
		valid = (t > 0) & mask
		if not np.any(valid):
			continue
		t_img = t.reshape(H, W)
		update = valid.reshape(H, W) & (t_img < t_min)
		if not np.any(update):
			continue
		t_min[update] = t_img[update]
		hp = camera.reshape(1, 1, 3) + dirs * t_min[..., None]
		nrm = hp - s.center
		nrm /= (np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-6)
		normals[update] = nrm[update]
		base_col[update] = s.color
		hit_id[update] = i
	return t_min, hit_id, normals, base_col

def intersect_room(camera, dirs, t_min, hit_id, normals, base_col):
	H, W, _ = dirs.shape
	for axis in range(3):
		dv = dirs[..., axis]
		maskv = np.abs(dv) > 1e-5
		for sign, color_index in ((-1, axis * 2), (1, axis * 2 + 1)):
			t = (sign * ROOM_SIZE - camera[axis]) / (dv + (~maskv) * 1e9)
			hit = (t > 0) & maskv & (t < t_min)
			if not np.any(hit):
				continue
			hp = camera.reshape(1, 1, 3) + dirs * t[..., None]
			if axis == 0:
				inside = (np.abs(hp[..., 1]) <= ROOM_SIZE) & (np.abs(hp[..., 2]) <= ROOM_SIZE)
			elif axis == 1:
				inside = (np.abs(hp[..., 0]) <= ROOM_SIZE) & (np.abs(hp[..., 2]) <= ROOM_SIZE)
			else:
				inside = (np.abs(hp[..., 0]) <= ROOM_SIZE) & (np.abs(hp[..., 1]) <= ROOM_SIZE)
			update = hit & inside
			if not np.any(update):
				continue
			t_min[update] = t[update]
			n = np.zeros(3, dtype=np.float32); n[axis] = -sign
			normals[update] = n
			base_col[update] = PLANE_COLORS[color_index]
			hit_id[update] = -2
	return t_min, hit_id, normals, base_col

def shade(camera, dirs, t_min, hit_id, normals, base_col, spheres, fire_active, fire_pos, fire_color, fireball_index):
	H, W = hit_id.shape
	img = np.broadcast_to(BACKGROUND, (H, W, 3)).astype(np.float32).copy()
	hit_mask = np.isfinite(t_min)
	if not np.any(hit_mask):
		return img.astype(np.uint8)
	hp = camera.reshape(1, 1, 3) + dirs * t_min[..., None]
	ldot = np.clip(-(normals * SUN_DIR).sum(axis=2), 0, 1)
	diff = AMBIENT + 0.65 * ldot
	if fire_active:
		to_fire = fire_pos.reshape(1, 1, 3) - hp
		dist = np.linalg.norm(to_fire, axis=2)
		to_fire_n = to_fire / (dist[..., None] + 1e-6)
		fdot = np.clip((normals * to_fire_n).sum(axis=2), 0, 1)
		att = 1.0 / (1.0 + POINT_ATT_LINEAR * dist + POINT_ATT_QUAD * dist * dist)
		diff += fdot * att * 1.6
		base_col += fire_color * (fdot * att * 0.4)[..., None]
	img[hit_mask] = base_col[hit_mask] * diff[hit_mask, None]
	if fire_active and fireball_index is not None:
		fb_mask = hit_id == fireball_index
		if np.any(fb_mask):
			hp_fb = hp[fb_mask]
			center = spheres[fireball_index].center
			r = spheres[fireball_index].radius
			rel = (hp_fb - center) / r
			rlen = np.linalg.norm(rel, axis=1)
			f = np.clip(1.0 - rlen, 0, 1)
			f2 = f * f
			hot = np.array([255, 240, 200])
			mid = np.array([240, 160, 60])
			edge = np.array([120, 40, 10])
			mr = mid * (1 - rlen)[:, None] + edge * rlen[:, None]
			emissive = hot * f2[:, None] + mr * (1 - f2)[:, None]
			emissive *= 0.9
			img[fb_mask] += emissive
	return np.clip(img, 0, 255).astype(np.uint8)

def render_frame(camera, dirs, spheres, fire_active, fire_pos, fire_color, fireball_index):
	t_min, hit_id, normals, base_col = intersect_spheres(camera, dirs, spheres)
	t_min, hit_id, normals, base_col = intersect_room(camera, dirs, t_min, hit_id, normals, base_col)
	return shade(camera, dirs, t_min, hit_id, normals, base_col, spheres, fire_active, fire_pos, fire_color, fireball_index)

def full_resolution_frame(spheres, fire_active, fire_pos, fire_color, fireball_index):
	dirs = apply_camera_orientation(build_primary_rays(WIDTH, HEIGHT, FOV), CAMERA_YAW_DEG, CAMERA_PITCH_DEG)
	img = render_frame(CAMERA_POS, dirs, spheres, fire_active, fire_pos, fire_color, fireball_index)
	pygame.image.save(pygame.surfarray.make_surface(img.swapaxes(0, 1)), 'frame.png')
	return img

def upscale(img, size):
	return pygame.transform.smoothscale(pygame.surfarray.make_surface(img.swapaxes(0, 1)), size)

def main():
	pygame.init()
	screen = pygame.display.set_mode((WIDTH, HEIGHT))
	font = pygame.font.SysFont('consolas', 16)
	clock = pygame.time.Clock()
	pygame.display.set_caption('Raytracing Fireball (Ceiling Cam)')

	spheres = [
		Sphere([0, -0.2, -3], 1.0, [210, 60, 60]),
		Sphere([-2, 0.5, -2], 0.8, [60, 200, 90]),
		Sphere([1.8, 0.3, -4.0], 1.1, [80, 120, 230]),
	]

	internal_scale = 0.5
	dirs_cache = None
	cache_dims = (0, 0)
	last_full_ms = None

	fire_active = False
	fire_pos = np.array([0, ROOM_SIZE + 5, 0], dtype=np.float32)
	fire_vel = np.zeros(3, dtype=np.float32)
	fire_bounces = 0
	fire_color = np.array([0, 0, 0], dtype=np.float32)
	fireball_index = None

	running = True
	while running:
		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				running = False
			elif event.type == pygame.KEYDOWN:
				if event.key == pygame.K_ESCAPE:
					running = False
				elif event.key == pygame.K_UP:
					internal_scale = min(1.0, internal_scale + 0.05); dirs_cache = None
				elif event.key == pygame.K_DOWN:
					internal_scale = max(0.25, internal_scale - 0.05); dirs_cache = None
				elif event.key == pygame.K_f:
					t0 = time.time()
					full_resolution_frame(spheres + ([] if not fire_active else [Sphere(fire_pos, FIREBALL_RADIUS, [0, 0, 0], True)]), fire_active, fire_pos, fire_color, (len(spheres) if fire_active else None))
					last_full_ms = int((time.time() - t0) * 1000)
			elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
				mx, my = pygame.mouse.get_pos()
				ndc_x = (2 * (mx / WIDTH) - 1) * math.tan(FOV / 2) * (WIDTH / HEIGHT)
				ndc_y = (1 - 2 * (my / HEIGHT)) * math.tan(FOV / 2)
				dir_vec = np.array([ndc_x, ndc_y, -1.0], dtype=np.float32)
				dir_vec /= np.linalg.norm(dir_vec)
				world_dir = apply_camera_orientation(dir_vec.reshape(1, 1, 3), CAMERA_YAW_DEG, CAMERA_PITCH_DEG)[0, 0]
				fire_active = True
				fire_pos = CAMERA_POS + world_dir * 0.6
				fire_vel = world_dir * FIREBALL_SPEED
				fire_bounces = 0
				fire_color = np.array([255, 200, 120], dtype=np.float32)
				if fireball_index is None:
					fireball_index = len(spheres)

		iw = int(WIDTH * internal_scale); ih = int(HEIGHT * internal_scale)
		if dirs_cache is None or cache_dims != (iw, ih):
			dirs_cache = apply_camera_orientation(build_primary_rays(iw, ih, FOV), CAMERA_YAW_DEG, CAMERA_PITCH_DEG)
			cache_dims = (iw, ih)

		dt = clock.get_time() / 1000.0
		if fire_active:
			fire_pos += fire_vel * dt
			limit = ROOM_SIZE - FIREBALL_RADIUS
			for axis in range(3):
				if fire_pos[axis] > limit:
					fire_pos[axis] = limit; fire_vel[axis] *= -1; fire_bounces += 1
				elif fire_pos[axis] < -limit:
					fire_pos[axis] = -limit; fire_vel[axis] *= -1; fire_bounces += 1
			if fire_bounces >= FIREBALL_BOUNCES:
				fire_active = False; fire_color[:] = 0
			else:
				fire_color *= (0.92 + 0.18 * np.random.rand())
				fire_color = np.clip(fire_color, 0, 255)

		dynamic_spheres = spheres.copy()
		if fire_active:
			if fireball_index is None:
				fireball_index = len(dynamic_spheres)
			dynamic_spheres.append(Sphere(fire_pos, FIREBALL_RADIUS, [0, 0, 0], True))
		else:
			fireball_index = None

		t_start = time.time()
		img_small = render_frame(CAMERA_POS, dirs_cache, dynamic_spheres, fire_active, fire_pos, fire_color, fireball_index)
		trace_ms = (time.time() - t_start) * 1000

		screen.blit(upscale(img_small, (WIDTH, HEIGHT)), (0, 0))
		fps = clock.get_fps()
		hud = [
			f'FPS: {fps:5.1f}',
			f'Render: {iw}x{ih} ({internal_scale * 100:.0f}%)',
			f'Trace: {trace_ms:5.1f} ms',
			f'Fire: {"ON" if fire_active else "OFF"} b={fire_bounces}',
			'Camera: ceiling',
			'Click: fireball',
			'UP/DOWN: res scale',
			'f: full frame PNG'
		]
		if last_full_ms is not None:
			hud.append(f'Last full: {last_full_ms} ms')
		for i, line in enumerate(hud):
			screen.blit(font.render(line, True, (255, 255, 255)), (10, 10 + 18 * i))

		pygame.display.flip()
		clock.tick(60)
		pygame.display.set_caption(f'Raytracing Fireball (Ceiling) - {clock.get_fps():.1f} FPS')

	pygame.quit()


if __name__ == '__main__':
	main()
