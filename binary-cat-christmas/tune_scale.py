import io

p = 'scene.py'
s = io.open(p, encoding='utf-8').read()

# 1. Helpers accept canvas size
s = s.replace(
    "def _star_mask(cx: float, cy: float, r: float, inner: float = 0.42) -> np.ndarray:",
    "def _star_mask(cx: float, cy: float, r: float, inner: float = 0.42,\n               W: int = SCENE_W, H: int = SCENE_H) -> np.ndarray:")
s = s.replace("    return _poly(SCENE_W, SCENE_H, pts)", "    return _poly(W, H, pts)")
s = s.replace(
    "def _heart_mask(cx: float, cy: float, size: float) -> np.ndarray:",
    "def _heart_mask(cx: float, cy: float, size: float,\n                W: int = SCENE_W, H: int = SCENE_H) -> np.ndarray:")
s = s.replace("    m = _mask(SCENE_W, SCENE_H)\n    r = size * 0.30",
              "    m = _mask(W, H)\n    r = size * 0.30")
s = s.replace(
    "def _tapered_tube(points, widths) -> np.ndarray:\n    m = _mask(SCENE_W, SCENE_H)",
    "def _tapered_tube(points, widths, W: int = SCENE_W, H: int = SCENE_H) -> np.ndarray:\n    m = _mask(W, H)")

# 2. Rescale helper
anchor = "@dataclass\nclass SceneMasks:"
helper = '''def _rescale_masks(m: "SceneMasks", W: int, H: int) -> "SceneMasks":
    """Уменьшает все маски сцены, сохраняя композицию. Рендер глифов всё
    равно идёт в сетку 154x90, поэтому промежуточное разрешение можно снизить."""
    sx, sy = W / SCENE_W, H / SCENE_H
    out = {}
    for name in m.__dataclass_fields__:
        v = getattr(m, name)
        if isinstance(v, np.ndarray):
            out[name] = cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)
        elif name == "ornaments":
            out[name] = [(x * sx, y * sy, r * sx, c) for (x, y, r, c) in v]
        elif name == "bulbs":
            out[name] = [(x * sx, y * sy, i) for (x, y, i) in v]
        elif name == "tree_lights":
            out[name] = [(x * sx, y * sy) for (x, y) in v]
        elif name == "bokeh":
            out[name] = [(x * sx, y * sy, r * sx, c, b, p, s) for (x, y, r, c, b, p, s) in v]
        elif name == "hearts":
            out[name] = [(x * sx, y * sy, d, sc * sx) for (x, y, d, sc) in v]
        else:
            out[name] = v
    return SceneMasks(**out)


@dataclass
class SceneMasks:'''
# insert helper BEFORE class, but it references SceneMasks defined later: string annotation is fine,
# yet SceneMasks(**out) resolves at call time. So place helper after class instead.
idx = s.index(anchor)
# find end of dataclass fields: next "\n\n\ndef build_masks"
end = s.index("\n\n\ndef build_masks", idx)
helper_after = '''\n\n
def _rescale_masks(m, W: int, H: int):
    """Уменьшает все маски сцены, сохраняя композицию."""
    sx, sy = W / SCENE_W, H / SCENE_H
    out = {}
    for name in m.__dataclass_fields__:
        v = getattr(m, name)
        if isinstance(v, np.ndarray):
            out[name] = cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)
        elif name == "ornaments":
            out[name] = [(x * sx, y * sy, r * sx, c) for (x, y, r, c) in v]
        elif name == "bulbs":
            out[name] = [(x * sx, y * sy, i) for (x, y, i) in v]
        elif name == "tree_lights":
            out[name] = [(x * sx, y * sy) for (x, y) in v]
        elif name == "bokeh":
            out[name] = [(x * sx, y * sy, r * sx, c, b, p, sp) for (x, y, r, c, b, p, sp) in v]
        elif name == "hearts":
            out[name] = [(x * sx, y * sy, d, sc * sx) for (x, y, d, sc) in v]
        else:
            out[name] = v
    return SceneMasks(**out)'''
s = s[:end] + helper_after + s[end:]

# 3. ScenePainter init with render_scale
old_init = '''class ScenePainter:
    def __init__(self, seed: int = 42):
        self.m = build_masks(seed=seed)
        self.rng = np.random.default_rng(seed + 7)
        self.noise = self.rng.random((SCENE_H, SCENE_W), dtype=np.float32)
        self.fur = cv2.GaussianBlur(self.rng.random((SCENE_H, SCENE_W), dtype=np.float32), (0, 0), 2.0)
        self.lum = np.zeros((SCENE_H, SCENE_W), dtype=np.float32)
        self.col = np.zeros((SCENE_H, SCENE_W, 3), dtype=np.float32)
        yy, xx = np.mgrid[0:SCENE_H, 0:SCENE_W].astype(np.float32)
        self.yn = yy / SCENE_H
        self.xn = xx / SCENE_W
'''
new_init = '''class ScenePainter:
    def __init__(self, seed: int = 42, render_scale: float = 1.0):
        self.scale = float(render_scale)
        self.W = max(2, int(round(SCENE_W * self.scale)))
        self.H = max(2, int(round(SCENE_H * self.scale)))
        self.sx = self.W / SCENE_W
        self.sy = self.H / SCENE_H
        self.m = build_masks(seed=seed)
        if abs(self.scale - 1.0) > 1e-4:
            self.m = _rescale_masks(self.m, self.W, self.H)
        self.rng = np.random.default_rng(seed + 7)
        self.noise = self.rng.random((self.H, self.W), dtype=np.float32)
        self.fur = cv2.GaussianBlur(self.rng.random((self.H, self.W), dtype=np.float32), (0, 0), 2.0)
        self.lum = np.zeros((self.H, self.W), dtype=np.float32)
        self.col = np.zeros((self.H, self.W, 3), dtype=np.float32)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.yn = yy / self.H
        self.xn = xx / self.W
'''
if old_init not in s:
    raise SystemExit('init block not found')
s = s.replace(old_init, new_init)

# 4. bokeh patch bounds and paint bounds
s = s.replace("            x1 = min(SCENE_W, int(bx) + rr + 1)", "            x1 = min(self.W, int(bx) + rr + 1)")
s = s.replace("            y1 = min(SCENE_H, int(by) + rr + 1)", "            y1 = min(self.H, int(by) + rr + 1)")
s = s.replace("            gy0, gy1 = max(0, y0 - pad), min(SCENE_H, y1 + pad)",
              "            gy0, gy1 = max(0, y0 - pad), min(self.H, y1 + pad)")
s = s.replace("            gx0, gx1 = max(0, x0 - pad), min(SCENE_W, x1 + pad)",
              "            gx0, gx1 = max(0, x0 - pad), min(self.W, x1 + pad)")

# 5. render geometry: canvas size + scaled coordinates
repl = [
    ("moon = _scaled(_ellipse(SCENE_W, SCENE_H, 126, 444, 46, 46)) * wr",
     "moon = _scaled(_ellipse(self.W, self.H, 126 * self.sx, 444 * self.sy, 46 * self.sx, 46 * self.sx)) * wr"),
    ("dot = _scaled(_ellipse(SCENE_W, SCENE_H, mx, my, mr, mr)) * wr",
     "dot = _scaled(_ellipse(self.W, self.H, mx * self.sx, my * self.sy, mr * self.sx, mr * self.sx)) * wr"),
    ("om = _scaled(_ellipse(SCENE_W, SCENE_H, ox, oy, orr * 1.6, orr * 1.6)) * tr",
     "om = _scaled(_ellipse(self.W, self.H, ox, oy, orr * 1.6, orr * 1.6)) * tr"),
    ("lm = _scaled(_ellipse(SCENE_W, SCENE_H, lx, ly, 6, 6)) * tr",
     "lm = _scaled(_ellipse(self.W, self.H, lx, ly, 6 * self.sx, 6 * self.sx)) * tr"),
    ("cap = _scaled(_ellipse(SCENE_W, SCENE_H, 788 + sway, 762, 14, 9)) * br",
     "cap = _scaled(_ellipse(self.W, self.H, (788 + sway) * self.sx, 762 * self.sy, 14 * self.sx, 9 * self.sy)) * br"),
    ("hi = _scaled(_ellipse(SCENE_W, SCENE_H, 770 + sway, 792, 13, 18)) * br",
     "hi = _scaled(_ellipse(self.W, self.H, (770 + sway) * self.sx, 792 * self.sy, 13 * self.sx, 18 * self.sy)) * br"),
    ("bm = _scaled(_ellipse(SCENE_W, SCENE_H, bx, by, 13, 13)) * appear",
     "bm = _scaled(_ellipse(self.W, self.H, bx, by, 13 * self.sx, 13 * self.sx)) * appear"),
    ("paw = _scaled(_ellipse(SCENE_W, SCENE_H, 762, 792, 46, 40, 20))",
     "paw = _scaled(_ellipse(self.W, self.H, 762 * self.sx, 792 * self.sy, 46 * self.sx, 40 * self.sy, 20))"),
    ("toe = _scaled(_ellipse(SCENE_W, SCENE_H, 792 + k * 12, 770 + k * 14, 8, 8))",
     "toe = _scaled(_ellipse(self.W, self.H, (792 + k * 12) * self.sx, (770 + k * 14) * self.sy, 8 * self.sx, 8 * self.sx))"),
    ("hm = _heart_mask(xx, yy, 64 * scale) * life * fade",
     "hm = _heart_mask(xx, yy, 64 * scale, W=self.W, H=self.H) * life * fade"),
    ("spark = _scaled(_star_mask(800, 796, 46)) * contact",
     "spark = _scaled(_star_mask(800 * self.sx, 796 * self.sy, 46 * self.sx, W=self.W, H=self.H)) * contact"),
]
for a, b in repl:
    if a not in s:
        raise SystemExit('NOT FOUND ' + a[:60])
    s = s.replace(a, b)

# 6. raised arm geometry
old_arm = '''                arm = _tapered_tube(
                    _bezier((652, 880), (690, 840), (730, 800), (758, 792), n=40),
                    [34.0 * (1.0 - 0.45 * i / 40) for i in range(41)],
                )'''
new_arm = '''                sx, sy = self.sx, self.sy
                pts = [(x * sx, y * sy) for (x, y) in _bezier((652, 880), (690, 840), (730, 800), (758, 792), n=40)]
                arm = _tapered_tube(
                    pts,
                    [34.0 * sx * (1.0 - 0.45 * i / 40) for i in range(41)],
                    W=self.W, H=self.H,
                )'''
if old_arm not in s:
    raise SystemExit('arm not found')
s = s.replace(old_arm, new_arm)

# 7. sway roll on scaled image
s = s.replace("string = np.roll(m.ball_string, int(sway), axis=1)",
              "string = np.roll(m.ball_string, int(sway * self.sx), axis=1)")
s = s.replace("bm = np.roll(m.ball, int(sway), axis=1)",
              "bm = np.roll(m.ball, int(sway * self.sx), axis=1)")

# 8. mew roll scaled
s = s.replace("mm = np.roll(m.mew, int(6 * math.sin(t * 3.0)), axis=1) * mr",
              "mm = np.roll(m.mew, int(6 * self.sx * math.sin(t * 3.0)), axis=1) * mr")

io.open(p, 'w', encoding='utf-8').write(s)
print('scale refactor done')
