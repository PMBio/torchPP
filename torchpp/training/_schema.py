"""Validation helpers shared by the config surfaces: YAML configs, architecture dicts and ``arch.ci`` / ``arch.sampling``.

No torchpp imports, so ``config_utils``, ``arch`` and ``model_factory`` can all depend on it. Messages
(``Unknown key ... Did you mean ...``) are written here once.
"""

from __future__ import annotations

import dataclasses
import difflib
import typing
import warnings
from typing import Any, Iterable, MutableMapping


class ConfigError(ValueError):
    """Invalid command line or configuration."""


def did_you_mean(key: str, options: Iterable[str], *, prefix: str = "", cutoff: float = 0.6) -> str:
    """`` Did you mean '<prefix><closest option>'?`` for the option closest to ``key``, or ``""`` when none is close."""
    close = difflib.get_close_matches(str(key), list(options), n=1, cutoff=cutoff)
    return f" Did you mean '{prefix}{close[0]}'?" if close else ""


def check_type(value: Any, annotation: Any, key: str) -> None:
    """Raise :class:`ConfigError` when a scalar config value does not match its annotation."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union:
        if value is None and type(None) in args:
            return
        options = [a for a in args if a is not type(None)]
        errors = []
        for a in options:
            try:
                check_type(value, a, key)
                return
            except ConfigError as e:
                errors.append(e)
        raise errors[0]
    if origin is typing.Literal:
        if value not in args:
            raise ConfigError(f"'{key}' must be one of {list(args)}, got {value!r}.")
        return
    if annotation is bool:
        ok = isinstance(value, bool)
    elif annotation is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif annotation is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif annotation is str:
        ok = isinstance(value, str)
    else:
        return  # containers and other types are not checked here
    if not ok:
        raise ConfigError(f"'{key}' must be {annotation.__name__}, got {value!r}.")


def check_overrides(cfg_cls: type, values: dict, where: str) -> dict:
    """Validate a dict of ``cfg_cls`` field overrides; an unknown key raises ``ValueError`` with a suggestion."""
    known = [f.name for f in dataclasses.fields(cfg_cls)]
    for key in values:
        if key not in known:
            raise ValueError(f"Unknown {where} field '{key}'.{did_you_mean(key, known)}")
    return dict(values)


def rename_deprecated_key(values: MutableMapping, old: str, new: str, *, prefix: str, stacklevel: int) -> None:
    """Rename ``old`` to ``new`` in ``values`` (a dict or a ``DictConfig``), warning once; an existing ``new`` wins.

    ``prefix`` is the section path shown in the message (``"arch."``). ``stacklevel`` counts from the caller.
    """
    warnings.warn(f"`{prefix}{old}` is deprecated; use `{prefix}{new}`.", DeprecationWarning, stacklevel=stacklevel + 1)
    value = values.pop(old)
    if new not in values:
        values[new] = value
