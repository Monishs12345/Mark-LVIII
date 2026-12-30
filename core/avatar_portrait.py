"""
The photo face for the HUD avatar — a hologram portrait instead of the mesh.

`core.avatar_portrait` holds the picture (`avatar_portrait.png`, framed on the
head and shoulders), turns its brightness into a light mask and paints that
mask tinted in the HUD's own colours. The portrait therefore follows the accent
colour and the state the same way the wireframe head does — green while
listening, amber while speaking — instead of always glowing blue.

No per-frame pixel work: the tinted pixmap is built once per colour pair and
blitted; the live motion is a slow float, an additive glow riding the voice
level, and a dim while the assistant sleeps.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# core.qt first: on a PySide6 install it wires `PyQt6.*` to PySide6, so the
# imports below resolve to the one Qt copy the app is running.
from core.qt import image_buffer

from PyQt6.QtCore import QRect, QRectF, Qt
from PyQt6.QtGui import (
    QBrush, QColor, QImage, QPainter, QPixmap, QRadialGradient,
)

_IMG = Path(__file__).resolve().parent / "avatar_portrait.png"


def _a(col: QColor, a: float) -> QColor:
    """Copy of `col` at alpha `a` (0-255, clamped)."""
    q = QColor(col)
    q.setAlpha(int(max(0.0, min(255.0, a))))
    return q


class HoloPortrait:
    """The picture face. One instance per HoloAvatar, built the first time it
    is chosen."""

    # Height of the picture in head-half-heights (the unit HoloAvatar's SPAN
    # uses), so the HUD lays it out in the same band as the mesh head.
    SPAN = 2.45

    # Framing inside the source picture: the head, hair and shoulders, clear
    # of the interface frame / corner brackets drawn around the edges. Any
    # other picture is framed proportionally, the same way.
    _CROP = (240, 44, 800, 816)           # x, y, w, h in the 1312 × 1199 source
    _REF = (1312, 1199)
    _WORK_W, _WORK_H = 500, 510           # tinting resolution; blitted scaled
    _FADE = 0.22                          # bottom share that dissolves out
    _EDGE = 0.09                          # share at each side that fades out

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else _IMG
        self._cache: dict = {}
        self._load()

    # ── the picture → a brightness mask ─────────────────────────────────────

    def _load(self) -> None:
        img = QImage(str(self._path))
        if img.isNull():
            raise FileNotFoundError(f"portrait picture could not be read: {self._path}")
        W, H = img.width(), img.height()
        x, y, w, h = self._CROP
        if (W, H) != self._REF:
            sx, sy = W / self._REF[0], H / self._REF[1]
            x, y, w, h = round(x * sx), round(y * sy), round(w * sx), round(h * sy)
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)

        img = img.copy(QRect(x, y, w, h)).scaled(
            self._WORK_W, self._WORK_H,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ).convertToFormat(QImage.Format.Format_RGBA8888)

        # The picture is a cyan glow: green and blue carry it, red only the
        # faintest rim, so the two weigh most.
        px = np.frombuffer(image_buffer(img), dtype=np.uint8)
        px = px.reshape(img.height(), img.bytesPerLine())[:, :img.width() * 4]
        px = px.reshape(img.height(), img.width(), 4).astype(np.float32) / 255.0
        self._lum = 0.10 * px[..., 0] + 0.55 * px[..., 1] + 0.35 * px[..., 2]

        # The bust dissolves toward the bottom edge instead of being cut off,
        # and both sides fade too, so there is never a visible picture box.
        v = np.linspace(0.0, 1.0, self._WORK_H, dtype=np.float32)[:, None]
        dv = np.clip((1.0 - v) / self._FADE, 0.0, 1.0)
        fy = dv * dv * (3.0 - 2.0 * dv)
        u = np.linspace(0.0, 1.0, self._WORK_W, dtype=np.float32)[None, :]
        du = np.clip(np.minimum(u, 1.0 - u) / self._EDGE, 0.0, 1.0)
        fx = du * du * (3.0 - 2.0 * du)
        self._fade = (fy * fx).astype(np.float32)

    def _tinted(self, primary: QColor, accent: QColor) -> QPixmap:
        """The brightness mask as a pixmap in (primary, accent), cached."""
        key = (primary.rgb(), accent.rgb())
        pm = self._cache.get(key)
        if pm is not None:
            return pm

        # Everything darker than the glow floor is background: transparent.
        a = np.clip((self._lum - 0.075) / 0.925, 0.0, 1.0) ** 1.02 * self._fade
        k = a ** 1.5
        pr = np.array([primary.red(), primary.green(), primary.blue()], dtype=np.float32)
        ac = np.array([accent.red(), accent.green(), accent.blue()], dtype=np.float32)
        # Deep areas take the primary colour; the brightest skin and glow lift
        # toward white, and a little of the state accent rides the highlights.
        base = pr + (255.0 - pr) * (0.44 * k[..., None])
        mix = 0.28 * k[..., None]
        rgb = base + (ac - base) * mix

        rgba = np.empty((self._WORK_H, self._WORK_W, 4), dtype=np.uint8)
        rgba[..., :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        rgba[..., 3] = np.clip(a * 255.0, 0.0, 255.0).astype(np.uint8)
        qim = QImage(rgba.tobytes(), self._WORK_W, self._WORK_H,
                     self._WORK_W * 4, QImage.Format.Format_RGBA8888).copy()
        pm = QPixmap.fromImage(qim)

        # The colour wheel churns colours while it is dragged; keep the cache small.
        if len(self._cache) > 12:
            self._cache.clear()
        self._cache[key] = pm
        return pm

    # ── painting ────────────────────────────────────────────────────────────

    def paint(self, p: QPainter, cx: float, cy: float, r: float,
              primary: QColor, accent: QColor, bg: QColor | None = None,
              phase: float = 0.0, glow: float = 0.0, lids: float = 1.0) -> None:
        """Draw the bust with its head's centre near (cx, cy).

        `r` is the head's half-height in pixels, as for the mesh head, so the
        picture spans from the crown (cy - r) down SPAN * r — the same band.
        `phase` drives the float, `glow` (0..1) the speaking brightness and
        `lids` dims the picture while the assistant sleeps.
        """
        pm = self._tinted(primary, accent)
        h = self.SPAN * r
        w = h * (self._WORK_W / self._WORK_H)
        bob = math.sin(phase * 0.85) * r * 0.020
        top = cy - r + bob
        rect = QRectF(cx - w * 0.5, top, w, h)

        fx, fy = cx, top + h * 0.36           # the face, for the aura and zoom

        # ── aura ────────────────────────────────────────────────────────────
        ar = w * 0.95
        grad = QRadialGradient(fx, fy, ar)
        grad.setColorAt(0.00, _a(primary, 30 + 60 * glow))
        grad.setColorAt(0.45, _a(primary, 16 + 34 * glow))
        grad.setColorAt(1.00, _a(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QRectF(fx - ar, fy - ar, ar * 2, ar * 2))

        # ── the picture ─────────────────────────────────────────────────────
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        dim = 0.42 + 0.58 * max(0.0, min(1.0, lids))
        if dim < 0.995:
            p.setOpacity(dim)
        zoom = 1.0 + 0.014 * glow + 0.004 * math.sin(phase * 0.9)
        p.translate(fx, fy)
        p.scale(zoom, zoom)
        p.translate(-fx, -fy)
        src = QRectF(0, 0, pm.width(), pm.height())
        p.drawPixmap(rect, pm, src)
        if glow > 0.02:
            # Additive pass: the hologram brightens with the voice.
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            p.setOpacity(min(1.0, 0.16 + 0.55 * glow) * dim)
            p.drawPixmap(rect, pm, src)
        p.restore()
