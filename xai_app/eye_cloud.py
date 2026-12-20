"""Схематическая геометрия глаза и программная проекция точек на CPU."""

from math import copysign, cos, pi, remainder, sin

import numpy as np


LENS_FRONT, LENS_BACK = .808, .588
LENS_CENTER = (LENS_FRONT + LENS_BACK) / 2


def cornea_z(r):
    return .842 + .233*(1 - (r/.54)**2)


def nearest_view(yaw, pitch, index):
    """Минимальный доворот до диапазона видимости для данного размера."""
    # Углы от фронтального направления в градусах, допустимый наклон и масштаб.
    low, high, tilt, zoom = (
        (82, 98, 16, 1.0), (68, 87, 12, 1.15), (78, 100, 18, 1.18),
        (0, 9, 10, 1.10), (86, 94, 8, 1.19), (25, 49, 18, 1.14),
    )[index]
    angle = remainder(yaw, 2*pi)
    target = max(low*pi/180, min(high*pi/180, abs(angle)))
    limit = tilt*pi/180
    return yaw + copysign(target, angle) - angle, max(-limit, min(limit, pitch)), zoom


def rotation(yaw, pitch):
    c, s, a, b = cos(yaw), sin(yaw), cos(pitch), sin(pitch)
    return np.array([[c, 0, s], [s*b, a, -c*b], [-s*a, b, c*a]], dtype=np.float32)


class EyeCloud:
    """Постоянный порядок точек позволяет менять плотность без мерцания."""

    def __init__(self):
        rng = np.random.default_rng(42)
        parts = []

        def layer(x, y, z, intensity, group):
            strength = rng.uniform(.38, 1, len(x)) * intensity
            parts.append(np.column_stack((x, y, z, strength, np.full(len(x), group))))

        def disk(n, low, high):
            r = np.sqrt(rng.uniform(low**2, high**2, n))
            t = rng.uniform(0, 2 * np.pi, n)
            return r * np.cos(t), r * np.sin(t), r

        # Склера с открытым передним сегментом.
        z = rng.uniform(-1, .842, 15500)
        angle = rng.uniform(0, 2*np.pi, len(z))
        r = np.sqrt(1 - z*z)
        layer(r*np.cos(angle), r*np.sin(angle), z, 90, 0)

        # Роговица и лимб.
        x, y, r = disk(2400, 0, .54)
        layer(x, y, cornea_z(r), 48 + 76*r, 4)
        x, y, r = disk(800, .521, .547)
        layer(x, y, .842 + rng.normal(0, .006, len(x)), 160, 3)

        # Радиальные волокна радужки с пустым отверстием зрачка.
        t = rng.uniform(0, 2*np.pi, (200, 1))
        r = rng.uniform(.205, .522, (len(t), 21))
        a = t + .025*np.sin(29*r + 7*t) + rng.normal(0, .006, r.shape)
        lum = rng.uniform(75, 235, t.shape) * (.8 + .25*np.cos(34*r + 3*t))
        layer((r*np.cos(a)).ravel(), (r*np.sin(a)).ravel(),
              (.832 - .045*r).ravel(), lum.ravel(), -1)

        z = rng.uniform(-1, 1, 3000)
        a = rng.uniform(0, 2*np.pi, len(z))
        r = .404*np.sqrt(1 - z*z)
        layer(r*np.cos(a), r*np.sin(a), LENS_CENTER + (LENS_FRONT-LENS_BACK)*.5*z, 138, 2)

        # Пучки волокон зрительного нерва.
        t = rng.uniform(0, 2*np.pi, (48, 1))
        u = rng.uniform(0, 1, (len(t), 50))
        r = .068 + .027*np.exp(-8*u) + rng.normal(0, .005, u.shape)
        layer((r*np.cos(t + u)).ravel(), (r*np.sin(t + u)).ravel(),
              (-.955 - .63*u).ravel(), (135 - 86*u).ravel(), 0)

        # Дуги на внутренней поверхности подчёркивают глубину заднего сегмента.
        for theta in np.linspace(0, 2*np.pi, 16, endpoint=False):
            u = np.linspace(.015, rng.uniform(.74, 1.52), 115)
            t = theta + .1*np.sin(6*u + theta) + rng.normal(0, .005, len(u))
            layer(.955*np.sin(u)*np.cos(t), .955*np.sin(u)*np.sin(t),
                  -.955*np.cos(u), 103 - 37*u, 0)

        data = np.vstack(parts).astype(np.float32)
        rng.shuffle(data)
        self.xyz = np.ascontiguousarray(data[:, :3])
        self.light = data[:, 3].copy()
        self.groups = data[:, 4].astype(np.uint8)

    def render(self, matrix, radius, width, height, selected, reference_radius):
        # Число точек пропорционально площади проекции. При увеличении
        # сохраняем каждую уже видимую точку и добавляем следующие.
        fraction = min(1., (radius / reference_radius)**2)
        count = max(1, round(len(self.xyz) * fraction))
        # Ортографическая проекция. Явные операции над массивами не создают пул BLAS.
        x, y, z = self.xyz[:count].T
        a, b, c = matrix
        px = width/2 + radius*(a[0]*x + a[2]*z)
        py = height/2 + radius*(b[0]*x + b[1]*y + b[2]*z)
        depth = c[0]*x + c[1]*y + c[2]*z
        light = self.light[:count] * np.clip(.69 + .52*depth, .14, 1.2)
        # При фронтальном ракурсе приглушаем оболочки за зрачком.
        if c[2] > .45:
            pupil = (px-width/2 - radius*a[2]*.82)**2 + (py-height/2 - radius*b[2]*.82)**2
            light[(pupil < (.205*radius)**2) & (z < .8)] *= .08
        if selected is not None:
            group = 4 if selected == 5 else selected
            light *= .87
            light[self.groups[:count] == group] *= 1.23 if group == 0 else 1.8
        mask = (px >= 0) & (px < width-1) & (py >= 0) & (py < height-1)
        px, py = px[mask], py[mask]
        ix, iy = px.astype(np.int32), py.astype(np.int32)
        dx, dy = px - ix, py - iy
        # Субпиксельное распределение яркости уменьшает мерцание при повороте.
        base = iy*width + ix
        weights = light[mask] * 1.32
        image = np.zeros(width*height, dtype=np.float32)
        for offset, factor in ((0, (1-dx)*(1-dy)), (1, dx*(1-dy)),
                               (width, (1-dx)*dy), (width+1, dx*dy)):
            np.add.at(image, base + offset, weights*factor)
        # Ограничиваем засветку в местах наложения нескольких поверхностей.
        np.minimum(image, 205, out=image)
        image += 9
        return image.astype(np.uint8).reshape(height, width)
