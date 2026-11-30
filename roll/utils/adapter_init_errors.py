"""Recover ``AdapterInitError`` from the wrappers that cross a ``ray.get`` boundary.

A worker exception never reaches the driver as itself. ``ray.get`` re-raises a
``RayTaskError`` whose original exception sits some levels down the cause chain,
and which level is reachable depends on the Ray version: sometimes ``__cause__``
carries the exception, sometimes only Ray's own ``cause`` attribute holds a
compact record, and ``as_instanceof_cause()`` rebuilds a typed instance on
demand. The drivers that own a process exit code (the SFT validation runner in
``scripts/qwen38`` and Rise's GRPO launcher) need to recognise an
``AdapterInitError`` however deeply it is buried, and they must not depend on
one of those three routes alone.

``find_adapter_init_error`` is the pure breadth-first walker;
``raise_unwrapped_adapter_init_error`` is the call-site helper that either
raises a plain ``AdapterInitError`` (same message, chained from the wrapper) or
re-raises the wrapper unchanged, so an unrelated worker failure keeps its own
type and traceback.
"""

from typing import Any, NoReturn, Optional

from roll.utils.adapter_init import AdapterInitError


_MAX_CAUSE_DEPTH = 32
"""Levels walked before giving up; cycles are also cut by identity."""

_CAUSE_ATTRIBUTES = ("__cause__", "cause")
"""``__cause__`` is what ``raise ... from ...`` sets and what Ray usually fills in;
``cause`` is the attribute ``RayTaskError``/``RayError`` expose directly."""


def _cause_links(error: Any):
    for name in _CAUSE_ATTRIBUTES:
        link = getattr(error, name, None)
        if link is not None and link is not error:
            yield link


def _cause_instance(error: Any) -> Optional[BaseException]:
    """Best-effort ``RayTaskError.as_instanceof_cause()``, which may not exist."""
    converter = getattr(error, "as_instanceof_cause", None)
    if not callable(converter):
        return None
    try:
        instance = converter()
    except Exception:
        return None
    return instance if isinstance(instance, BaseException) else None


def find_adapter_init_error(
    error: Any,
    *,
    max_depth: int = _MAX_CAUSE_DEPTH,
) -> Optional[AdapterInitError]:
    """Return the first ``AdapterInitError`` in ``error``'s cause chain, or ``None``.

    ``error`` itself is included, so a directly raised ``AdapterInitError`` is
    returned as is. Each visited node also contributes its
    ``as_instanceof_cause()`` result, because a ``RayTaskError`` built from a
    serialized worker exception can carry only that typed reconstruction and no
    live exception on ``cause``.
    """
    seen = set()
    level = [error]
    for _ in range(max_depth + 1):
        next_level = []
        for node in level:
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, AdapterInitError):
                return node
            next_level.extend(_cause_links(node))
            wrapped = _cause_instance(node)
            if wrapped is not None:
                next_level.append(wrapped)
        level = next_level
        if not level:
            break
    return None


def raise_unwrapped_adapter_init_error(
    error: BaseException,
    *,
    max_depth: int = _MAX_CAUSE_DEPTH,
) -> NoReturn:
    """Raise a plain ``AdapterInitError`` if one is in ``error``'s cause chain.

    When none is found this re-raises ``error`` unchanged, so callers can wrap a
    whole ``ray.get`` call with a single ``except Exception`` and leave every
    other failure's type, message and traceback intact.
    """
    found = find_adapter_init_error(error, max_depth=max_depth)
    if found is None:
        raise error
    if found is error:
        raise found
    raise AdapterInitError(str(found)) from error
