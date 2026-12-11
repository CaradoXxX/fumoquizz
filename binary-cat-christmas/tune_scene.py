import io

p = 'scene.py'
s = io.open(p, encoding='utf-8').read()
pairs = [
    ("            self.lum = np.maximum(self.lum, layer * 0.55)\n            self.col += layer_col * 0.55",
     "            self.lum = np.maximum(self.lum, layer * 0.82)\n            self.col += layer_col * 0.82"),
    ("            self._paint(wr, NIGHT, 0.16)",
     "            self._paint(wr, NIGHT, 0.30)"),
    ("            self._paint(wf, WINDOW_FRAME, 0.62, glow=4.0, glow_gain=0.10)",
     "            self._paint(wf, WINDOW_FRAME, 0.92, glow=5.0, glow_gain=0.18)"),
    ("            moon = _scaled(_ellipse(SCENE_W, SCENE_H, 126, 444, 30, 30)) * wr\n            self._paint(moon, (1.0, 0.88, 0.62), 0.95, glow=12.0, glow_gain=0.22)",
     "            moon = _scaled(_ellipse(SCENE_W, SCENE_H, 126, 444, 38, 38)) * wr\n            self._paint(moon, (1.0, 0.88, 0.62), 1.10, glow=16.0, glow_gain=0.32)"),
    ("            self._paint(tr, TREE_GREEN, 0.22)",
     "            self._paint(tr, TREE_GREEN, 0.46)"),
    ("            self._paint(_scaled(edge), TREE_LIGHT, 0.42)",
     "            self._paint(_scaled(edge), TREE_LIGHT, 0.80)"),
    ("            self._paint(m.star * tr, GOLD, 1.0, glow=14.0, glow_gain=0.35)",
     "            self._paint(m.star * tr, GOLD, 1.15, glow=16.0, glow_gain=0.50)"),
    ("                self._paint(om, oc, 0.95, glow=8.0, glow_gain=0.20)",
     "                self._paint(om, oc, 1.05, glow=9.0, glow_gain=0.28)"),
    ("                self._paint(lm, GOLD, 0.55 + 0.35 * tw, glow=5.0, glow_gain=0.10)",
     "                self._paint(lm, GOLD, 0.80 + 0.20 * tw, glow=5.0, glow_gain=0.14)"),
    ("            self._paint(fr, (0.55, 0.42, 0.30), 0.30)",
     "            self._paint(fr, (0.60, 0.46, 0.32), 0.42)"),
    ("                bm = _scaled(_ellipse(SCENE_W, SCENE_H, bx, by, 9, 9)) * appear\n                self._paint(bm, BULB_COLORS[idx % len(BULB_COLORS)],\n                            0.75 + 0.25 * tw, glow=7.0, glow_gain=0.22)",
     "                bm = _scaled(_ellipse(SCENE_W, SCENE_H, bx, by, 13, 13)) * appear\n                self._paint(bm, BULB_COLORS[idx % len(BULB_COLORS)],\n                            1.0, glow=9.0, glow_gain=0.30)"),
]
for a, b in pairs:
    if a not in s:
        raise SystemExit('NOT FOUND: ' + a[:60])
    s = s.replace(a, b)
io.open(p, 'w', encoding='utf-8').write(s)
print('tuned')
