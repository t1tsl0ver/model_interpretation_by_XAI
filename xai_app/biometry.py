"""Поля формы в единицах адаптера."""

from math import isfinite

from .iol import FIELDS, GROUPS, validate_eye

CATEGORIES = {
    "sex": {"Женский": "female", "Мужской": "male"},
    "eye_side": {"Правый": "right", "Левый": "left"},
}
SIZES = {
    "axial_length_mm": "Осевая длина, мм",
    "anterior_chamber_depth_mm": "Глубина передней камеры, мм",
    "lens_thickness_mm": "Толщина хрусталика, мм",
    "white_to_white_mm": "Диаметр роговицы (WTW), мм",
    "central_cornea_thickness_um": "Толщина роговицы в центре, мкм",
}
SURFACES = {"anterior": "Передняя", "total": "Полная", "posterior": "Задняя"}
K_LABELS = ("K1, дптр", "Ось 1, °", "K2, дптр", "Ось 2, °")
LABELS = {"age_years": "Возраст, лет", "sex": "Пол", "eye_side": "Глаз", **SIZES}
K_FIELDS = {s: [k for k in GROUPS["Кератометрия"] if k.startswith(s)] for s in SURFACES}
for surface, keys in K_FIELDS.items():
    LABELS.update({k: f"{SURFACES[surface]}, {label}" for k, label in zip(keys, K_LABELS, strict=True)})


class InputError(ValueError):
    def __init__(self, field, reason):
        self.field = field
        super().__init__(f"{LABELS[field]} — {reason}.")


def form_values(eye):
    values = {k: str(eye[k]).replace(".", ",") for k in FIELDS}
    for key, choices in CATEGORIES.items():
        values[key] = next(label for label, code in choices.items() if code == eye[key])
    return values


def parse_eye(values):
    eye = {}
    for key in LABELS:
        raw = values[key].strip()
        if not raw:
            raise InputError(key, "заполните поле")
        if key in CATEGORIES:
            if raw not in CATEGORIES[key]:
                raise InputError(key, "выберите значение из списка")
            eye[key] = CATEGORIES[key][raw]
        elif key == "age_years":
            if not raw.isdecimal():
                raise InputError(key, "укажите возраст в полных годах")
            eye[key] = int(raw)
        else:
            try:
                x = float(raw.replace(",", "."))
            except ValueError:
                raise InputError(key, "введите число") from None
            if not isfinite(x) or "_" in raw:
                raise InputError(key, "укажите конечное число")
            if key in SIZES and x <= 0:
                raise InputError(key, "значение должно быть больше нуля")
            if key.endswith("_deg") and not 0 <= x <= 180:
                raise InputError(key, "укажите угол от 0 до 180°")
            eye[key] = x
    for surface in SURFACES:
        a, b = eye[surface + "_k1_d"], eye[surface + "_k2_d"]
        reverse = surface == "posterior"
        if (a < b if reverse else a > b):
            raise InputError(surface + "_k1_d", "нужно K1 ≥ K2" if reverse else "нужно K1 ≤ K2")
    validate_eye(eye)
    return eye
