"""Подключение доверенной сборки iol_model.pkl."""
import hashlib
import io
import json
import math
import pickle
import pickletools
import sys
import zipfile
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

from .contracts import CoreResult

SHA256 = "8208c5c9d513bd461ea86c8688af54b2d271b9afd6c18514a889a0229dd31f22"
VERSION = "operational-chain-1"
ARTIFACT = Path(__file__).resolve().parents[2] / "iol_model.pkl"
AL = "axial_length_mm"
GROUPS = {
    "Осевая длина": (AL,),
    "Остальные размеры": ("anterior_chamber_depth_mm", "lens_thickness_mm",
                           "white_to_white_mm", "central_cornea_thickness_um"),
    "Кератометрия": tuple(
        f"{surface}_k{index}_{unit}"
        for surface in ("anterior", "total", "posterior")
        for index in (1, 2) for unit in ("d", "axis_deg")
    ),
    "Общие сведения": ("age_years", "sex", "eye_side"),
}
FIELDS = tuple(key for keys in GROUPS.values() for key in keys)


def validate_eye(eye):
    if set(eye) != set(FIELDS):
        raise ValueError(f"Требуется 20 полей. Различия: {set(eye) ^ set(FIELDS)}")
    if eye["sex"] not in ("male", "female") or eye["eye_side"] not in ("left", "right"):
        raise ValueError("Недопустимый пол или сторона глаза")
    for key in FIELDS:
        if key in ("sex", "eye_side"):
            continue
        x = eye[key]
        kind = Integral if key == "age_years" else Real
        if isinstance(x, bool) or not isinstance(x, kind) or not math.isfinite(x):
            raise ValueError(f"Неверный тип или значение {key}")
        if key.endswith(("_mm", "_um")) and x <= 0:
            raise ValueError(f"Требуется положительная длина {key}")
    if (eye["anterior_k1_d"] > eye["anterior_k2_d"]
            or eye["total_k1_d"] > eye["total_k2_d"]
            or eye["posterior_k1_d"] < eye["posterior_k2_d"]):
        raise ValueError("Нарушен порядок K1/K2")


@dataclass(frozen=True)
class Package:
    blob: bytes
    eyes: dict
    expected: dict
    grids: dict

    @classmethod
    def read(cls, path=ARTIFACT):
        """Прочитать только JSON без исполнения кода pickle."""
        blob = Path(path).read_bytes()
        if hashlib.sha256(blob).hexdigest() != SHA256:
            raise ValueError("SHA-256 не совпадает с аудитом. Загрузка ядра отменена.")
        payload, = (arg for op, arg, _ in pickletools.genops(blob)
                    if op.name == "BINBYTES" and arg.startswith(b"PK\x03\x04"))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            def read(name):
                return json.loads(archive.read("iol_model/" + name))

            names = {"A": "biometry", "B": "long_eye"}
            eyes = {k: read(f"examples/{v}.json") for k, v in names.items()}
            expected = {k: read(f"examples/expected_{v}.json") for k, v in names.items()}
            catalog = read("runtime/artifacts/lens_catalog_runtime.json")["lenses"]
            grids = {r["lens_id"]: frozenset(r["legal_powers_d"]) for r in catalog}
        if len(grids) != 18:
            raise ValueError("Неполный каталог ИОЛ")
        return cls(blob, eyes, expected, grids)

    def connect(self):
        if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
            raise RuntimeError("Нужен Python 3.11 x64 из .venv")
        if hashlib.sha256(self.blob).hexdigest() != SHA256:
            raise ValueError("Неизвестная сборка")
        return IOLAdapter(pickle.loads(self.blob), self.grids)


class IOLAdapter:
    def __init__(self, model, grids):
        self.model = model
        self.grids = grids
        self.calls = 0

    def predict_batch(self, cases):
        return [self.predict(eye) for eye in cases]

    def predict(self, eye):
        validate_eye(eye)
        self.calls += 1
        raw = self.model.predict(dict(eye))
        rows = raw["recommendations"]
        by_id = {row["lens_id"]: row for row in rows}
        if raw["model_version"] != VERSION or len(rows) != 18 or by_id.keys() != self.grids.keys():
            raise ValueError("Неверная версия или состав 18 ИОЛ")
        outputs = {"public": raw, "by_id": by_id}
        for lens, row in by_id.items():
            for field in ("baseline_power_d", "power_d"):
                power = row[field]
                if (isinstance(power, bool) or not isinstance(power, Real)
                        or not math.isfinite(power) or power not in self.grids[lens]):
                    raise ValueError(f"{lens}.{field} вне сетки сил")
                outputs[f"{lens}.{field}"] = power
        return CoreResult(outputs)


def powers(result, lens):
    if lens not in result.outputs["by_id"]:
        raise ValueError(f"Неизвестная ИОЛ {lens}")
    row = result.outputs["by_id"][lens]
    b, f = row["baseline_power_d"], row["power_d"]
    return b, f - b, f
