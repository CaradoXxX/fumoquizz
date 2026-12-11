import io

# ---- scene.py ----
p = 'scene.py'
s = io.open(p, encoding='utf-8').read()
pairs = [
    ("NIGHT = (0.04, 0.05, 0.08)", "NIGHT = (0.07, 0.10, 0.18)"),
    ("TREE_GREEN = (0.10, 0.30, 0.18)", "TREE_GREEN = (0.18, 0.50, 0.30)"),
    ("TREE_LIGHT = (0.22, 0.55, 0.32)", "TREE_LIGHT = (0.35, 0.78, 0.46)"),
    ("    cv2.rectangle(window_frame, (wx0, wy0), (wx1, wy1), 255, 18, lineType=cv2.LINE_AA)",
     "    cv2.rectangle(window_frame, (wx0, wy0), (wx1, wy1), 255, 24, lineType=cv2.LINE_AA)"),
    ("    cv2.line(window_frame, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), 255, 9,",
     "    cv2.line(window_frame, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), 255, 12,"),
    ("    cv2.line(window_frame, (wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2), 255, 9,",
     "    cv2.line(window_frame, (wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2), 255, 12,"),
    ("            self.lum = np.maximum(self.lum, layer * 0.82)\n            self.col += layer_col * 0.82",
     "            self.lum = np.maximum(self.lum, layer * 0.92)\n            self.col += layer_col * 0.92"),
    ("        (938, 208, 112, (1.0, 0.80, 0.42), 0.55, 0.0, 1.6),",
     "        (938, 208, 112, (1.0, 0.80, 0.42), 0.95, 0.0, 1.6),"),
    ("            self._paint(wr, NIGHT, 0.30)", "            self._paint(wr, NIGHT, 0.45)"),
    ("            self._paint(wf, WINDOW_FRAME, 0.92, glow=5.0, glow_gain=0.18)",
     "            self._paint(wf, (0.72, 0.62, 0.46), 1.05, glow=6.0, glow_gain=0.24)"),
    ("            moon = _scaled(_ellipse(SCENE_W, SCENE_H, 126, 444, 38, 38)) * wr\n            self._paint(moon, (1.0, 0.88, 0.62), 1.10, glow=16.0, glow_gain=0.32)",
     "            moon = _scaled(_ellipse(SCENE_W, SCENE_H, 126, 444, 46, 46)) * wr\n            self._paint(moon, (1.0, 0.90, 0.66), 1.20, glow=18.0, glow_gain=0.40)"),
    ("            self._paint(tr, TREE_GREEN, 0.46)", "            self._paint(tr, TREE_GREEN, 0.60)"),
    ("            self._paint(_scaled(edge), TREE_LIGHT, 0.80)", "            self._paint(_scaled(edge), TREE_LIGHT, 0.95)"),
    ("            self._paint(m.star * tr, GOLD, 1.15, glow=16.0, glow_gain=0.50)",
     "            self._paint(m.star * tr_r, GOLD, 1.25, glow=18.0, glow_gain=0.60)"),
    ("                om = _scaled(_ellipse(SCENE_W, SCENE_H, ox, oy, orr, orr)) * tr",
     "                om = _scaled(_ellipse(SCENE_W, SCENE_H, ox, oy, orr * 1.6, orr * 1.6)) * tr"),
    ("                lm = _scaled(_ellipse(SCENE_W, SCENE_H, lx, ly, 4, 4)) * tr",
     "                lm = _scaled(_ellipse(SCENE_W, SCENE_H, lx, ly, 6, 6)) * tr"),
    ("            hm = _heart_mask(xx, yy, 44 * scale) * life * fade\n            self._paint(hm, PINK, 0.9, glow=7.0, glow_gain=0.20)",
     "            hm = _heart_mask(xx, yy, 64 * scale) * life * fade\n            self._paint(hm, PINK, 1.0, glow=9.0, glow_gain=0.28)"),
    ("    cv2.putText(mew_canvas, \"mew!\", (12, 150), cv2.FONT_HERSHEY_SCRIPT_COMPLEX,\n                2.2, 255, 4, lineType=cv2.LINE_AA)",
     "    cv2.putText(mew_canvas, \"mew!\", (12, 150), cv2.FONT_HERSHEY_SCRIPT_COMPLEX,\n                2.8, 255, 8, lineType=cv2.LINE_AA)"),
    ("    cv2.putText(title_merry, \"Merry\", (300, 150), cv2.FONT_HERSHEY_SCRIPT_COMPLEX,\n                3.0, 255, 6, lineType=cv2.LINE_AA)\n    (tw, _), _ = cv2.getTextSize(\"Christmas\", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 3.0, 6)\n    cv2.putText(title_christmas, \"Christmas\", (int(540 - tw / 2), 280),\n                cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 3.0, 255, 6, lineType=cv2.LINE_AA)",
     "    (mw, _), _ = cv2.getTextSize(\"Merry\", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4.6, 12)\n    cv2.putText(title_merry, \"Merry\", (int(540 - mw / 2), 140), cv2.FONT_HERSHEY_SCRIPT_COMPLEX,\n                4.6, 255, 12, lineType=cv2.LINE_AA)\n    (tw, _), _ = cv2.getTextSize(\"Christmas\", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4.6, 12)\n    cv2.putText(title_christmas, \"Christmas\", (int(540 - tw / 2), 270),\n                cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 4.6, 255, 12, lineType=cv2.LINE_AA)"),
    ("        # 10. Виньетка и мягкое свечение\n        self.lum *= m.vignette",
     "        # 10. Едва заметная цифровая пыль в фоне\n        self.lum += self.noise * 0.045\n        self.col += self.noise[..., None] * np.array((0.55, 0.58, 0.70), dtype=np.float32) * 0.045\n\n        # 11. Виньетка и мягкое свечение\n        self.lum *= m.vignette"),
]
for a, b in pairs:
    if a not in s:
        raise SystemExit('NOT FOUND: ' + a[:70])
    s = s.replace(a, b)
io.open(p, 'w', encoding='utf-8').write(s)
print('scene tuned')
