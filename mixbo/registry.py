"""Tiny registry: ``@register("surrogate", "GP(O)")`` and ``build("surrogate", "GP(O)", ...)``."""
_REGISTRY: dict = {}


def register(kind: str, name: str):
    def deco(cls):
        _REGISTRY.setdefault(kind, {})[name] = cls
        cls.registry_name = name
        return cls
    return deco


def build(kind: str, name: str, *args, **kwargs):
    try:
        cls = _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"unknown {kind} '{name}'. available: {available(kind)}") from None
    return cls(*args, **kwargs)


def available(kind: str):
    return sorted(_REGISTRY.get(kind, {}))
