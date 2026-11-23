"""
Deserialización restringida de checkpoints .pkl (Random Forest / XGBoost /
CatBoost / LightGBM).

`pickle.load()` sin restricciones ejecuta código arbitrario si el archivo
fue armado con un `__reduce__` malicioso (ej. `GLOBAL 'os' 'system'` seguido
de `REDUCE`) — es el vector de RCE más común contra pickle. Los checkpoints
de este proyecto solo necesitan reconstruir tipos de numpy/scipy/
scikit-learn/xgboost y las clases propias de `src.models`, así que
`find_class` se restringe a esos paquetes (más un whitelist explícito de
builtins seguros) para bloquear los gadgets típicos (`os`, `subprocess`,
`builtins.eval`/`exec`/`__import__`, etc.) sin romper la carga de modelos
legítimos entrenados por este mismo sistema.

Nota: esto NO es una sandbox completa — una clase legítima de una librería
permitida con un `__reduce__`/`__setstate__` deliberadamente malicioso
seguiría pudiendo ejecutar código. Cierra el vector de ataque conocido y
trivial (importar módulos del sistema), no todos los teóricamente posibles;
la defensa real es no aceptar `.pkl` de fuentes no confiables sin API key
(ver `src/api/auth.py`).
"""

import pickle
from pathlib import Path
from typing import Any

_ALLOWED_MODULE_PREFIXES = (
    "numpy",
    "scipy",
    "sklearn",
    "xgboost",
    "catboost",
    "lightgbm",
    "src.models",
    "collections",
    "datetime",
)

_SAFE_BUILTINS = {
    "object", "list", "dict", "tuple", "set", "frozenset",
    "str", "bytes", "bytearray", "int", "float", "complex", "bool",
    "slice", "range", "type",
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "builtins":
            if name in _SAFE_BUILTINS:
                return super().find_class(module, name)
        elif module.startswith(_ALLOWED_MODULE_PREFIXES):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Deserialización bloqueada: '{module}.{name}' no está en la whitelist "
            "de tipos permitidos para checkpoints de modelo."
        )


def safe_pickle_load(filepath: str | Path) -> Any:
    """Equivalente restringido a `pickle.load(open(filepath, 'rb'))`."""
    with open(filepath, "rb") as f:
        return _RestrictedUnpickler(f).load()
