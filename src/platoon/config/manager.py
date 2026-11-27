"""Configuration loading, merging, validation and hashing."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import types
import typing
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union, get_args, get_origin

import yaml

from platoon.config.schema import RootConfig
from platoon.core.exceptions import ConfigError, ConfigValidationError

__all__ = ["ConfigManager", "load_config", "config_to_dict", "config_hash"]

_NoneType = type(None)


# Dict <-> dataclass conversion
def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _unwrap_optional(tp: Any) -> Any:
    """Reduce ``Optional[X]`` to ``X``; leave other unions alone."""
    if get_origin(tp) in (Union, types.UnionType):
        args = [a for a in get_args(tp) if a is not _NoneType]
        if len(args) == 1:
            return args[0]
    return tp


def _allows_none(tp: Any) -> bool:
    return tp is Any or tp is _NoneType or _NoneType in get_args(tp)


def _coerce(value: Any, tp: Any, path: str) -> Any:
    """Convert a loaded value to its declared field type."""
    optional = _allows_none(tp)
    tp = _unwrap_optional(tp)

    if value is None:
        if optional:
            return None
        raise ConfigValidationError("null is not allowed", path)

    origin = get_origin(tp)

    if _is_dataclass_type(tp):
        if not isinstance(value, Mapping):
            raise ConfigValidationError(
                f"expected a mapping for section, got {type(value).__name__}", path
            )
        return _from_dict(tp, value, path)

    if origin is tuple:
        args = get_args(tp)
        if not isinstance(value, (list, tuple)):
            raise ConfigValidationError(
                f"expected a list, got {type(value).__name__}", path
            )
        # Homogeneous variadic tuple: Tuple[X, ...]
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{path}[{i}]") for i, v in enumerate(value))
        if args and len(args) != len(value):
            raise ConfigValidationError(
                f"expected {len(args)} elements, got {len(value)}", path
            )
        return tuple(_coerce(v, a, f"{path}[{i}]") for i, (v, a) in enumerate(zip(value, args)))

    if origin is list:
        args = get_args(tp)
        inner = args[0] if args else Any
        if not isinstance(value, (list, tuple)):
            raise ConfigValidationError(
                f"expected a list, got {type(value).__name__}", path
            )
        return [_coerce(v, inner, f"{path}[{i}]") for i, v in enumerate(value)]

    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("true", "yes", "on", "1"):
                return True
            if low in ("false", "no", "off", "0"):
                return False
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        raise ConfigValidationError(f"expected a boolean, got {value!r}", path)

    if tp is int:
        # Reject a silent float->int truncation: 0.05 becoming 0 has caused
        # more than one mysteriously misconfigured experiment.
        if isinstance(value, bool):
            raise ConfigValidationError(f"expected an int, got boolean {value!r}", path)
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value, 0)
            except ValueError as exc:
                raise ConfigValidationError(f"expected an int, got {value!r}", path) from exc
        raise ConfigValidationError(f"expected an int, got {value!r}", path)

    if tp is float:
        if isinstance(value, bool):
            raise ConfigValidationError(f"expected a float, got boolean {value!r}", path)
        if not isinstance(value, (int, float, str)):
            raise ConfigValidationError(f"expected a float, got {value!r}", path)
        try:
            result = float(value)
        except (OverflowError, ValueError) as exc:
            raise ConfigValidationError(f"expected a float, got {value!r}", path) from exc
        if not math.isfinite(result):
            raise ConfigValidationError(f"expected a finite float, got {value!r}", path)
        return result

    if tp is str:
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float, bool)):
            return str(value)
        raise ConfigValidationError(f"expected a string, got {value!r}", path)

    return value


def _from_dict(cls: type, data: Mapping[str, Any], path: str = "") -> Any:
    """Build a dataclass from a mapping, rejecting unknown keys."""
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}

    invalid_keys = [key for key in data if not isinstance(key, str)]
    if invalid_keys:
        raise ConfigValidationError(
            f"configuration keys must be strings, got {invalid_keys[0]!r}",
            path or cls.__name__,
        )

    unknown = set(data) - set(fields)
    if unknown:
        near = _suggest(sorted(unknown)[0], list(fields))
        hint = f"; did you mean {near!r}?" if near else ""
        raise ConfigValidationError(
            f"unknown configuration key(s): {sorted(unknown)}{hint}",
            path or cls.__name__,
        )

    kwargs: Dict[str, Any] = {}
    for name, value in data.items():
        field_path = f"{path}.{name}" if path else name
        kwargs[name] = _coerce(value, hints[name], field_path)

    try:
        return cls(**kwargs)
    except ConfigValidationError:
        raise
    except TypeError as exc:  # pragma: no cover - defensive
        raise ConfigValidationError(str(exc), path or cls.__name__) from exc


def _suggest(word: str, candidates: Sequence[str]) -> Optional[str]:
    """Return the closest key name for typo diagnostics."""
    import difflib

    matches = difflib.get_close_matches(word, candidates, n=1, cutoff=0.6)
    return matches[0] if matches else None


def config_to_dict(config: Any) -> Dict[str, Any]:
    """Recursively convert a config dataclass to plain JSON/YAML-safe types."""

    def convert(value: Any) -> Any:
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {f.name: convert(getattr(value, f.name)) for f in dataclasses.fields(value)}
        if isinstance(value, tuple):
            return [convert(v) for v in value]
        if isinstance(value, list):
            return [convert(v) for v in value]
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        return value

    return convert(config)


def config_hash(config: Any, length: int = 8) -> str:
    """Return a stable digest of the resolved configuration."""
    payload = json.dumps(config_to_dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


# Merging
def _deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursive dict merge; overlay wins. Lists replace, they do not append."""
    result: Dict[str, Any] = dict(copy.deepcopy(dict(base)))
    for key, value in overlay.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _parse_override_value(text: str, key: str) -> Any:
    """Parse a CLI override value as YAML."""
    if not text:
        raise ConfigError(
            f"empty value for --set key {key!r}; use null or a quoted empty string"
        )
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML value for --set key {key!r}: {exc}") from exc


def _apply_dotted(data: Dict[str, Any], dotted: str, value: Any) -> None:
    """Apply ``a.b.c=value`` into a nested dict, creating intermediates."""
    parts = dotted.split(".")
    if any(not part for part in parts):
        raise ConfigError(f"invalid dotted configuration key {dotted!r}")
    node = data
    for index, part in enumerate(parts[:-1]):
        if part not in node:
            nxt = {}
            node[part] = nxt
        else:
            nxt = node[part]
        if not isinstance(nxt, dict):
            prefix = ".".join(parts[: index + 1])
            raise ConfigError(
                f"cannot set {dotted!r}; {prefix!r} is not a configuration section"
            )
        node = nxt
    node[parts[-1]] = value


# Manager
class ConfigManager:
    """Loads, merges and validates configuration into a frozen ``RootConfig``."""

    def __init__(self, config: RootConfig, sources: Sequence[str] = ()) -> None:
        self._config = config
        self._sources = tuple(sources)
        self._hash = config_hash(config)

    # construction
    @classmethod
    def load(
        cls,
        path: Optional[Union[str, Path]] = None,
        overlays: Sequence[Union[str, Path]] = (),
        overrides: Optional[Mapping[str, Any]] = None,
        set_args: Sequence[str] = (),
    ) -> "ConfigManager":
        """Resolve a configuration from files and overrides.

        Args:
            path: Base YAML file. ``None`` uses schema defaults only.
            overlays: Additional YAML files applied in order.
            overrides: Nested mapping applied after the files.
            set_args: ``["a.b=1", "c.d=true"]`` dotted overrides, applied last.
        """
        merged: Dict[str, Any] = {}
        sources: list[str] = ["<schema-defaults>"]

        for candidate in ([path] if path else []) + list(overlays):
            file_path = Path(candidate)
            merged = _deep_merge(merged, cls._resolve_file(file_path, sources, ()))

        if overrides:
            merged = _deep_merge(merged, overrides)
            sources.append("<overrides>")

        for item in set_args:
            if "=" not in item:
                raise ConfigError(f"malformed --set argument {item!r}; expected key=value")
            key, _, raw = item.partition("=")
            key = key.strip()
            _apply_dotted(merged, key, _parse_override_value(raw.strip(), key))
        if set_args:
            sources.append("<cli>")

        config = _from_dict(RootConfig, merged) if merged else RootConfig()
        config.validate()
        return cls(config, sources)

    @classmethod
    def _resolve_file(
        cls,
        path: Path,
        sources: list[str],
        stack: tuple[Path, ...],
    ) -> Dict[str, Any]:
        """Read a YAML file and merge in its ``includes:`` chain, recursively."""
        resolved = path.resolve()
        if resolved in stack:
            cycle_start = stack.index(resolved)
            cycle = stack[cycle_start:] + (resolved,)
            chain = " -> ".join(str(p) for p in cycle)
            raise ConfigError(f"circular include detected: {chain}")
        stack = stack + (resolved,)

        data = cls._read_yaml(resolved)
        includes = data.pop("includes", [])
        if isinstance(includes, str):
            includes = [includes]
        elif not isinstance(includes, list):
            raise ConfigError(
                f"invalid includes in {resolved}: expected a path or list of paths"
            )

        merged: Dict[str, Any] = {}
        for index, included in enumerate(includes):
            if not isinstance(included, str) or not included:
                raise ConfigError(
                    f"invalid includes[{index}] in {resolved}: expected a non-empty path string"
                )
            included_path = (resolved.parent / included).resolve()
            merged = _deep_merge(merged, cls._resolve_file(included_path, sources, stack))

        merged = _deep_merge(merged, data)
        sources.append(str(resolved))
        return merged

    @staticmethod
    def _read_yaml(path: Path) -> Dict[str, Any]:
        if not path.exists():
            raise ConfigError(f"configuration file not found: {path}")
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
        except (OSError, UnicodeError) as exc:
            raise ConfigError(f"could not read configuration file {path}: {exc}") from exc
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ConfigError(f"{path} must contain a mapping at the top level")
        return data

    # accessors
    @property
    def config(self) -> RootConfig:
        return self._config

    @property
    def hash(self) -> str:
        """Short digest identifying this exact parameter set."""
        return self._hash

    @property
    def sources(self) -> tuple[str, ...]:
        """Ordered provenance of the resolved configuration."""
        return self._sources

    def to_dict(self) -> Dict[str, Any]:
        return config_to_dict(self._config)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False)

    def save(self, path: Union[str, Path]) -> Path:
        """Write the fully resolved config, for archival with the run."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_yaml(), encoding="utf-8")
        return out

    def derive(self, **dotted: Any) -> "ConfigManager":
        """Return a new manager with dotted or ``__`` shorthand overrides."""
        data = self.to_dict()
        for key, value in dotted.items():
            _apply_dotted(data, key.replace("__", "."), value)
        config = _from_dict(RootConfig, data)
        config.validate()
        return ConfigManager(config, self._sources + ("<derived>",))

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return (
            f"ConfigManager(experiment={self._config.experiment.name!r}, "
            f"hash={self._hash})"
        )


def load_config(
    path: Optional[Union[str, Path]] = None,
    set_args: Sequence[str] = (),
) -> RootConfig:
    """Convenience wrapper returning just the validated ``RootConfig``."""
    return ConfigManager.load(path, set_args=set_args).config
