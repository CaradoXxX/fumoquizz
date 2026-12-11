import io

p = 'scene.py'
s = io.open(p, encoding='utf-8').read()

old_paint = '''    def _paint(self, mask: np.ndarray, rgb: RGB, level: float,
               glow: float = 0.0, glow_gain: float = 0.0) -> None:
        m = np.clip(mask, 0.0, 1.0)
        if not np.any(m > 0.002):
            return
        if glow_gain > 0.0 and glow > 0.0:
            g = cv2.GaussianBlur(m, (0, 0), glow)
            self.lum += g * glow_gain
            self.col += g[..., None] * np.array(rgb, dtype=np.float32) * glow_gain
        self.lum *= (1.0 - m)
        self.lum += m * level
        self.col *= (1.0 - m[..., None])
        self.col += m[..., None] * np.array(rgb, dtype=np.float32)
'''
new_paint = '''    def _paint(self, mask: np.ndarray, rgb: RGB, level: float,
               glow: float = 0.0, glow_gain: float = 0.0) -> None:
        m = np.clip(mask, 0.0, 1.0)
        ys, xs = np.nonzero(m > 0.002)
        if ys.size == 0:
            return
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        rgbv = np.array(rgb, dtype=np.float32)
        sl = (slice(y0, y1), slice(x0, x1))
        if glow_gain > 0.0 and glow > 0.0:
            pad = int(glow * 3.0) + 3
            gy0, gy1 = max(0, y0 - pad), min(SCENE_H, y1 + pad)
            gx0, gx1 = max(0, x0 - pad), min(SCENE_W, x1 + pad)
            g = cv2.GaussianBlur(self._sub(m, gy0, gy1, gx0, gx1), (0, 0), glow)
            self.lum[gy0:gy1, gx0:gx1] += g * glow_gain
            self.col[gy0:gy1, gx0:gx1] += g[..., None] * rgbv * glow_gain
        ms = m[sl]
        lum_s = self.lum[sl]
        lum_s *= (1.0 - ms)
        lum_s += ms * level
        col_s = self.col[sl]
        col_s *= (1.0 - ms[..., None])
        col_s += ms[..., None] * rgbv

    @staticmethod
    def _sub(m: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Маска с полями вокруг bbox, чтобы blur не обрезался на краю ROI."""
        pad = 0
        return m[max(0, y0 - pad):y1, max(0, x0 - pad):x1]
'''
if old_paint not in s:
    raise SystemExit('paint not found')
s = s.replace(old_paint, new_paint)

# bokeh patches precomputed in __init__
anchor = '''        self.yn = yy / SCENE_H
        self.xn = xx / SCENE_W
'''
add = '''        self.yn = yy / SCENE_H
        self.xn = xx / SCENE_W
        # Боке статично по геометрии: готовим размытые патчи один раз.
        self.bokeh_patches = []
        for (bx, by, br, rgb, base_i, phase, speed) in self.m.bokeh:
            rr = int(br + 34)
            x0 = max(0, int(bx) - rr)
            x1 = min(SCENE_W, int(bx) + rr + 1)
            y0 = max(0, int(by) - rr)
            y1 = min(SCENE_H, int(by) + rr + 1)
            patch = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            cv2.circle(patch, (int(bx) - x0, int(by) - y0), int(br), 1.0, -1,
                       lineType=cv2.LINE_AA)
            patch = cv2.GaussianBlur(patch, (0, 0), 10.0)
            self.bokeh_patches.append((x0, x1, y0, y1, patch, rgb, base_i, phase, speed))
'''
if anchor not in s:
    raise SystemExit('init anchor not found')
s = s.replace(anchor, add)

old_bokeh = '''        if bokeh_r > 0:
            layer = np.zeros((SCENE_H, SCENE_W), dtype=np.float32)
            layer_col = np.zeros((SCENE_H, SCENE_W, 3), dtype=np.float32)
            for (bx, by, br, rgb, base_i, phase, speed) in m.bokeh:
                tw = 0.65 + 0.35 * math.sin(t * speed + phase)
                rr = int(br)
                circle = np.zeros((SCENE_H, SCENE_W), dtype=np.uint8)
                cv2.circle(circle, (int(bx), int(by)), rr, 255, -1, lineType=cv2.LINE_AA)
                cf = _scaled(circle)
                layer = np.maximum(layer, cf * (base_i * tw))
                layer_col += cf[..., None] * np.array(rgb, dtype=np.float32) * (base_i * tw)
            layer = cv2.GaussianBlur(layer, (0, 0), 10.0) * bokeh_r
            layer_col = cv2.GaussianBlur(layer_col, (0, 0), 10.0) * bokeh_r
            self.lum = np.maximum(self.lum, layer * 0.92)
            self.col += layer_col * 0.92
'''
new_bokeh = '''        if bokeh_r > 0:
            for (x0, x1, y0, y1, patch, rgb, base_i, phase, speed) in self.bokeh_patches:
                tw = 0.65 + 0.35 * math.sin(t * speed + phase)
                v = base_i * tw * bokeh_r * 0.92
                reg = self.lum[y0:y1, x0:x1]
                np.maximum(reg, patch * v, out=reg)
                self.col[y0:y1, x0:x1] += patch[..., None] * np.array(rgb, dtype=np.float32) * v
'''
if old_bokeh not in s:
    raise SystemExit('bokeh block not found')
s = s.replace(old_bokeh, new_bokeh)

io.open(p, 'w', encoding='utf-8').write(s)
print('perf tuned')
