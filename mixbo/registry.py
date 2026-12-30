"""Tiny registry: ``@register("surrogate", "GP-Over")`` / ``build("surrogate", "GP-Over", ...)`` (+ name aliases)."""
import inspect

_REGISTRY: dict = {}
_ALIASES: dict = {}


def register(kind: str, name: str):
    def deco(cls):
        _REGISTRY.setdefault(kind, {})[name] = cls
        cls.registry_name = name
        return cls
    return deco


def register_alias(kind: str, alias: str, name: str):
    _ALIASES.setdefault(kind, {})[alias] = name


def canonical(kind: str, name: str) -> str:
    return _ALIASES.get(kind, {}).get(name, name)


def get_class(kind: str, name: str):
    name = canonical(kind, name)
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"unknown {kind} '{name}'. available: {available(kind)}") from None


def build(kind: str, name: str, *args, **kwargs):
    return get_class(kind, name)(*args, **kwargs)


def available(kind: str):
    return sorted(_REGISTRY.get(kind, {}))


def class_params(cls) -> dict:
    """Constructor parameters of a class including its base classes: name -> default (inspect.Parameter.empty if none)."""
    out = {}
    for c in reversed(cls.__mro__):
        init = c.__dict__.get("__init__")
        if init is None:
            continue
        for p in inspect.signature(init).parameters.values():
            if p.name == "self" or p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
                continue
            out[p.name] = p.default
    return out
