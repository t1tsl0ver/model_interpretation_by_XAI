"""Искусственный случай для проверки связей модулей.
Этот случай
нельзя использовать для проверки правильности медицинского расчёта.
"""

RAW_FIELD_NAMES = frozenset({
    "age_years_at_operation", "al_mm", "acd", "lt", "wtw",
    "k1", "ax_k1", "k2", "ax_k2", "delta_k",
    "tk1", "ax_tk1", "tk2", "ax_tk2", "delta_tk",
    "pk1", "ax_pk1", "pk2", "ax_pk2", "delta_pk",
    "cct", "gender_code", "eye_code", "iol_model_id",
})

SYNTHETIC_CASE = {
    "age_years_at_operation": 70,
    "al_mm": 23.5,
    "acd": 3.1,
    "lt": 4.4,
    "wtw": 12.0,
    "k1": 42.5,
    "ax_k1": 90,
    "k2": 43.5,
    "ax_k2": 180,
    "delta_k": 1.0,
    "tk1": 42.4,
    "ax_tk1": 90,
    "tk2": 43.4,
    "ax_tk2": 180,
    "delta_tk": 1.0,
    "pk1": 6.0,
    "ax_pk1": 90,
    "pk2": 6.2,
    "ax_pk2": 180,
    "delta_pk": 0.2,
    "cct": 540,
    "gender_code": 0,
    "eye_code": 0,
    "iol_model_id": "IOL0001",
}
