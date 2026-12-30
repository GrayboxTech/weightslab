"""Global Ledgers for sharing objects across threads.

Provide a simple, thread-safe registry for models, dataloaders and
optimizers so different threads can access and update the same objects by
name. The ledger supports returning placeholder proxies for objects that are
not yet registered; those proxies can be updated in-place when the real
object is registered later, which enables the "import placeholder then
update" workflow described by the user.
"""

from __future__ import annotations

import traceback
import threading
import weakref
import logging
import os
import sys
import time
import yaml
from collections.abc import MutableMapping

from typing import Any, Dict, List, Optional


logger = logging.getLogger(__name__)

# Default registry name for single-experiment workflows.
# TODO: For parallel experiments (future), implement dynamic naming or experiment_id param.
DEFAULT_NAME = "main"


def _debug_logging_enabled() -> bool:
    """True only when WEIGHTSLAB_LOG_LEVEL is 'debug' (case-insensitive).

    Used to gate verbose diagnostics (traceback dumps) so they stay quiet in
    normal runs and only surface when the user explicitly opts into debug.
    """
    return os.environ.get("WEIGHTSLAB_LOG_LEVEL", "").strip().lower() == "debug"


def _rebuild_proxy(obj: Any) -> "Proxy":
    proxy = Proxy()
    proxy._obj = obj
    return proxy


def _rebuild_value_proxy(parent: "Proxy", key: Any, default: Any = None) -> "Proxy._ValueProxy":
    return Proxy._ValueProxy(parent, key, default)


# Sentinel: the resolved value should stay a live proxy (no plain-value coercion).
_KEEP_AS_PROXY = object()


def _is_torch_device(value: Any) -> bool:
    """True if ``value`` is a ``torch.device``, matched by duck typing.

    Checked via the type's module/name so this backend module never imports
    torch (it must stay usable without a torch install).
    """
    t = type(value)
    return t.__name__ == "device" and t.__module__ == "torch"


def _plain_get_value(value: Any) -> Any:
    """Plain value a ``get`` should hand back for types that must NOT be returned
    as a live proxy, else the ``_KEEP_AS_PROXY`` sentinel.

    - ``str``: immutable; as a live proxy it breaks os.PathLike consumers
      (os.stat / os.path.isdir see ``__index__`` and treat it as a file descriptor).
    - ``torch.device``: torch's C-level ``torch.device()`` / ``Tensor.to()`` reject
      a proxy, so we return its string form (which torch accepts everywhere).
    """
    if isinstance(value, str):
        return value
    if _is_torch_device(value):
        return str(value)
    return _KEEP_AS_PROXY


# `is_a_loop` on a loader says that some `for batch in proxy:` is iterating it,
# so the epoch must END (StopIteration) rather than silently restart. It is a
# count of such loops, not a flag: the training script's own `for batch in
# test_loader:` and an evaluation the Studio triggered on that same loader can
# be in flight together (the first paused mid-epoch). With a flag, the loop that
# finished first cleared it under the other, which then never saw its epoch end
# and ran forever: training froze after a test-split evaluation.
_FOR_LOOPS_LOCK = threading.RLock()


def _for_loop_started(it) -> None:
    with _FOR_LOOPS_LOCK:
        count = getattr(it, "_active_for_loops", 0) + 1
        it._active_for_loops = count
        it.is_a_loop = True


def _for_loop_ended(it) -> None:
    with _FOR_LOOPS_LOCK:
        count = max(0, getattr(it, "_active_for_loops", 1) - 1)
        it._active_for_loops = count
        it.is_a_loop = count > 0


class Proxy:
    """A small forwarding proxy that holds a mutable reference to an object.

    Attribute access is forwarded to the underlying object once set. Until
    then, attempting to access attributes raises AttributeError.
    """

    def __init__(self, obj: Any = None):
        self._obj = obj

    @staticmethod
    def is_proxy(obj: Any) -> bool:
        """Return True when obj is a Proxy instance."""
        return isinstance(obj, Proxy)

    def is_set(self) -> bool:
        """True when this proxy wraps an object.

        Reading ``get_model()`` / ``get_dataloader()`` / ... inserts an *empty*
        placeholder proxy into the registry, so a name appearing in
        ``list_models()`` does not mean the level was registered. Callers that
        need "was this actually wrapped?" must ask this.
        """
        return self._obj is not None

    @property
    def __class__(self):
        """Report the class of the wrapped object to make isinstance checks work.

        This allows isinstance(proxy, dict) to return True when proxy wraps a dict.
        """
        if self._obj is not None:
            return type(self._obj)
        return type(self)

    def set(self, obj: Any) -> None:
        if isinstance(obj, Proxy):
            obj = obj.get()
        self._obj = obj
        # invalidate any cached iterator when target changes
        if '_iterator' in self.__dict__:
            try:
                object.__delattr__(self, '_iterator')
            except Exception:
                pass

    def __reduce_ex__(self, protocol):
        return (_rebuild_proxy, (self._obj,))

    class _ValueProxy:
        """Live proxy over a key inside a proxied mapping.

        The proxy always resolves the current parent mapping and key on access,
        so if parent values are updated in-place or replaced, reads stay fresh.
        """

        def __init__(self, parent: "Proxy", key: Any, default: Any = None):
            self._parent = parent
            self._key = key
            self._default = default

        @property
        def __class__(self):
            """Report the wrapped value class so isinstance() checks track the live value."""
            value = self._resolve()
            if value is not None:
                return type(value)
            return type(self)

        def _resolve(self, default: Any = None) -> Any:
            parent_obj = self._parent.get()
            if parent_obj is None:
                return self._default if default is None else default
            if hasattr(parent_obj, 'get'):
                return parent_obj.get(self._key, self._default if default is None else default)
            try:
                return parent_obj[self._key]
            except Exception:
                return self._default if default is None else default

        def get(self, *args, **kwargs) -> Any:
            """Retrieve the current value of this proxy.
            If arguments are provided, it assumes the value is a dict-like and delegates the get() call.
            """
            v = self._resolve()
            if not args and not kwargs:
                # Hand back the plain form for str / torch.device; raw value otherwise.
                plain = _plain_get_value(v)
                return v if plain is _KEEP_AS_PROXY else plain
            if hasattr(v, 'get'):
                return v.get(*args, **kwargs)
            # Fallback for the proxy's own resolve-with-default logic
            if len(args) == 1 and not kwargs:
                return self._resolve(default=args[0])
            raise AttributeError(f"'{type(v).__name__}' object has no attribute 'get'")

        def set(self, value: Any) -> None:
            parent_obj = self._parent.get()
            if parent_obj is None:
                raise TypeError("Proxy target not set")
            parent_obj[self._key] = value

        def __call__(self) -> Any:
            return self._resolve()

        def __reduce_ex__(self, protocol):
            return (_rebuild_value_proxy, (self._parent, self._key, self._default))

        def __repr__(self) -> str:
            return f"ValueProxy(key={self._key!r}, value={self._resolve()!r})"

        def __str__(self) -> str:
            v = self._resolve()
            return "" if v is None else str(v)

        def __fspath__(self) -> str:
            v = self._resolve()
            if v is None:
                raise TypeError("ValueProxy resolved to None")
            return os.fspath(v)

        def __bool__(self) -> bool:
            return bool(self._resolve())

        @staticmethod
        def _unwrap(other: Any) -> Any:
            return other._resolve() if isinstance(other, Proxy._ValueProxy) else other

        def __eq__(self, other: Any) -> bool:
            other_val = self._unwrap(other)
            return self._resolve() == other_val

        def __ne__(self, other: Any) -> bool:
            return not self.__eq__(other)

        def __lt__(self, other: Any) -> bool:
            other_val = self._unwrap(other)
            return self._resolve() < other_val

        def __le__(self, other: Any) -> bool:
            other_val = self._unwrap(other)
            return self._resolve() <= other_val

        def __gt__(self, other: Any) -> bool:
            other_val = self._unwrap(other)
            return self._resolve() > other_val

        def __ge__(self, other: Any) -> bool:
            other_val = self._unwrap(other)
            return self._resolve() >= other_val

        def __hash__(self) -> int:
            return hash(self._resolve())

        def __contains__(self, item: Any) -> bool:
            v = self._resolve()
            if v is None:
                return False
            try:
                return item in v
            except TypeError:
                return False

        def __getitem__(self, key: Any) -> Any:
            """Support subscript access: ``proxy[key]``.

            Equivalent to ``.get(key)`` — reaches into the resolved value with
            ``[]`` and wraps nested dicts in a fresh _ValueProxy so chaining
            (e.g. ``proxy['dataset']['batch_size']``) keeps resolving live.
            Missing keys raise ``KeyError``, matching standard subscript access.
            """
            key = self._unwrap(key)
            v = self._resolve()
            if v is None:
                raise KeyError(key)
            value = v[key]
            if isinstance(value, dict):
                return Proxy._ValueProxy(Proxy(v), key)
            return value

        def __int__(self) -> int:
            return int(self._resolve())

        def __float__(self) -> float:
            return float(self._resolve())

        def __index__(self) -> int:
            v = self._resolve()
            if isinstance(v, (int, bool)):
                return int(v)
            # Raising TypeError instead of ValueError is critical:
            # - ValueError in __index__ causes os.path.exists() to return False silently for string paths.
            # - TypeError causes a crash, forcing explicit cast str(proxy) which is the correct fix for paths.
            raise TypeError(f"'{type(v).__name__}' object (ValueProxy wrapping {v!r}) cannot be interpreted as an integer")

        def __add__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() + other_val

        def __radd__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val + self._resolve()

        def __mul__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() * other_val

        def __rmul__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val * self._resolve()

        def __sub__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() - other_val

        def __rsub__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val - self._resolve()

        def __truediv__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() / other_val

        def __rtruediv__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val / self._resolve()

        def __floordiv__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() // other_val

        def __rfloordiv__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val // self._resolve()

        def __mod__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() % other_val

        def __rmod__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val % self._resolve()

        def __pow__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() ** other_val

        def __rpow__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val ** self._resolve()

        def __divmod__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return divmod(self._resolve(), other_val)

        def __rdivmod__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return divmod(other_val, self._resolve())

        def __and__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() & other_val

        def __rand__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val & self._resolve()

        def __or__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() | other_val

        def __ror__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val | self._resolve()

        def __xor__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() ^ other_val

        def __rxor__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val ^ self._resolve()

        def __lshift__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() << other_val

        def __rlshift__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val << self._resolve()

        def __rshift__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return self._resolve() >> other_val

        def __rrshift__(self, other: Any) -> Any:
            other_val = self._unwrap(other)
            return other_val >> self._resolve()

        def __neg__(self) -> Any:
            return -self._resolve()

        def __pos__(self) -> Any:
            return +self._resolve()

        def __abs__(self) -> Any:
            return abs(self._resolve())

        def __invert__(self) -> Any:
            return ~self._resolve()

        def __getattr__(self, item: str) -> Any:
            v = self._resolve()
            if v is None:
                raise AttributeError("ValueProxy target not set")
            # Try attribute access first (works for DictConfig, objects, etc.)
            try:
                value = getattr(v, item)
                # Wrap plain nested dicts in a new _ValueProxy so that further
                # dot-chaining (e.g. proxy.dataset.train.shuffle) keeps working.
                if isinstance(value, dict):
                    return Proxy._ValueProxy(Proxy(v), item)
                return value
            except AttributeError:
                pass
            # Fallback: key-based access for plain dict-like resolved values
            # (e.g. proxy.dataset.batch_size when dataset is a plain dict)
            if hasattr(v, "__getitem__") and hasattr(v, "keys"):
                try:
                    value = v[item]
                    if isinstance(value, dict):
                        return Proxy._ValueProxy(Proxy(v), item)
                    return value
                except (KeyError, TypeError):
                    pass
            raise AttributeError(f"'{type(v).__name__}' object has no attribute '{item}'")

        def __len__(self) -> int:
            v = self._resolve()
            if v is None:
                return 0
            return len(v)

        def __iter__(self):
            """Iterate over the resolved value (e.g. a list/tuple hyperparameter).

            Without this, ``for x in proxy`` / ``tuple(proxy)`` / unpacking raise
            ``'_ValueProxy' object is not iterable`` even though the wrapped value
            is iterable. A None target iterates as empty.
            """
            v = self._resolve()
            if v is None:
                return iter(())
            return iter(v)

        def __getitem__(self, item: Any) -> Any:
            """Index, slice, or key into the resolved value.

            Works for lists (``proxy[0]``, ``proxy[1:3]``), dicts (``proxy[key]``)
            and strings. Nested mappings are re-wrapped in a live proxy to mirror
            __getattr__, so chained subscripting keeps tracking edits.
            """
            v = self._resolve()
            if v is None:
                raise TypeError("ValueProxy target not set (resolved to None)")
            value = v[item]
            if isinstance(value, dict):
                return Proxy._ValueProxy(Proxy(v), item)
            return value

    def get(self, ref=None, default=None, proxy: bool = True) -> Any:
        """Get wrapped object or a key from the wrapped mapping.

        Args:
            ref: Mapping key when provided.
            default: Fallback value when key/target is missing.
            proxy: When True and ref is provided, return a live key proxy —
                except for ``str`` values, which are returned raw (see below).
        """
        if ref is not None:
            value = self._obj.get(ref, default) if hasattr(self._obj, "get") else default
            # Avoid wrapping a python list, dict, or any callable in a live proxy —
            # only "simple" values become live key proxies. (The previous form put
            # `not callable(...)` INSIDE the isinstance group, so callables — which
            # are not lists/dicts — slipped through and got proxied.)
            if proxy and not (isinstance(value, (list, dict)) or callable(value)):
                vp = Proxy._ValueProxy(self, ref, default)
                # str and torch.device are handed back as plain values (see
                # _plain_get_value); other simple types (int/float/bool/...) stay
                # live proxies so studio edits keep tracking.
                plain = _plain_get_value(vp._resolve())
                return vp if plain is _KEEP_AS_PROXY else plain
            return value
        return self._obj if self._obj is not None else default

    def __getattr__(self, item):
        # Use object.__getattribute__ to avoid infinite recursion during unpickling
        try:
            obj = object.__getattribute__(self, '_obj')
        except AttributeError:
            raise AttributeError("Proxy target not set")

        if obj is None:
            raise AttributeError("Proxy target not set")

        # Try attribute access first (works for DictConfig, regular objects, etc.)
        try:
            value = getattr(obj, item)
            # Only wrap in _ValueProxy when the proxy wraps a dict-like object so
            # that dot-chaining (proxy.dataset.batch_size) resolves correctly.
            # For non-dict objects that happen to have dict-valued attributes
            # (e.g. optimizer.state, model.state_dict()), return the value
            # directly — wrapping them breaks callers like PyTorch Lightning that
            # iterate optimizer.state.items() and get a dead _ValueProxy instead.
            if isinstance(value, dict) and hasattr(obj, "__getitem__") and hasattr(obj, "keys"):
                return Proxy._ValueProxy(self, item)
            return value
        except AttributeError:
            pass

        # Fallback: key-based access for plain dict / any mapping object.
        # This makes proxy.seed work the same as proxy['seed'] when the
        # wrapped object is a plain dict (e.g. after dict(hydra_config)).
        if hasattr(obj, "__getitem__") and hasattr(obj, "keys"):
            try:
                value = obj[item]
                if isinstance(value, dict):
                    return Proxy._ValueProxy(self, item)
                return value
            except (KeyError, TypeError):
                pass

        # Attribute genuinely absent on the wrapped object. Raise AttributeError
        # (as the class docstring promises) rather than returning None: returning
        # None makes `hasattr(proxy, x)` report True for missing attributes, which
        # breaks capability probes (e.g. `if not hasattr(loader, "reset")`) and
        # silently resolves `proxy.missing` to a non-callable None. Callers that
        # want a soft default should use `getattr(proxy, x, default)`, which now
        # works correctly.
        raise AttributeError(
            f"'{type(obj).__name__}' object has no attribute {item!r}"
        )

    def __delattr__(self, name: str) -> None:
        """Delete an attribute from the proxy or wrapped object safely.

        Behavior:
        - If the attribute exists on the proxy instance, delete it locally.
        - Else, if the wrapped object has that attribute, delete it there.
        - Else, treat as no-op to keep cleanup paths resilient.
        """
        if name in self.__dict__:
            object.__delattr__(self, name)
            return

        obj = object.__getattribute__(self, '_obj')
        if obj is not None and hasattr(obj, name):
            delattr(obj, name)
            return

        # Missing attributes are ignored intentionally for robust cleanup.
        return

    # Special method forwarding for common container/iterable operations.
    # CPython looks up special methods on the type, so we must implement
    # them here to allow `for x in proxy` and `len(proxy)` to work.
    def __iter__(self):
        # Return a small iterator wrapper that delegates to the underlying
        # object's iterator. We return a fresh wrapper each call so multiple
        # concurrent iterations can proceed independently.
        if self._obj is None:
            raise TypeError("Proxy target not set")
        underlying_iter = iter(self._obj)

        class _ProxyIterator:
            def __init__(self, it):
                self._it = it
                self._ended = False
                _for_loop_started(it)

            def __iter__(self):
                return self

            def close(self):
                """Release this loop's hold on the loader, once: at its
                StopIteration, or when it is abandoned or stopped early."""
                with _FOR_LOOPS_LOCK:
                    if self._ended:
                        return
                    self._ended = True
                    _for_loop_ended(self._it)

            def __next__(self):
                try:
                    return next(self._it)
                except StopIteration:
                    # Let StopIteration propagate naturally
                    self.close()  # Loop ends here
                    raise
                except KeyError:
                    # Quiet by default; only surface this diagnostic when the user
                    # opted into debug logging (WEIGHTSLAB_LOG_LEVEL=debug).
                    if _debug_logging_enabled():
                        traceback.print_exc()
                        logger.error(
                            "KeyError during Proxy iteration. This may indicate the underlying object was modified during iteration. Returning StopIteration to end iteration gracefully." +
                            "\nOtherwise there is a missmatch between data metadata returned, e.g., some metadata has augmentation parameters and other not. Please initialize all metadata with the same keys and types to avoid this error."
                        )
                    self.close()
                    raise StopIteration

            def __del__(self):
                # Safety net for callers that abandon a `for x in proxy:` loop
                # before it runs to natural StopIteration (`break`, an
                # exception, or a bounded/managed wrapper that stops early —
                # see _EvalManagedLoader in src.py for a concrete case). Without
                # this, is_a_loop stays stuck True forever on the underlying
                # object, and every future plain `next(proxy)` call incorrectly
                # propagates StopIteration once per epoch instead of
                # transparently auto-resetting.
                try:
                    self.close()
                except Exception:
                    pass
        return _ProxyIterator(underlying_iter)

    def __len__(self):
        if self._obj is None:
            raise TypeError("Proxy target not set")
        return len(self._obj)

    def __getitem__(self, idx):
        if self._obj is None:
            raise TypeError("Proxy target not set")
        value = self._obj[idx]
        # Mirror .get(): subscript access on a mapping returns a live key proxy
        # for "simple" values, so ``b['test']`` tracks studio edits exactly like
        # ``b.get('test')``. Lists/slices and non-mapping containers, plus
        # list/dict/callable values, are returned raw (unchanged behavior).
        if (hasattr(self._obj, "get") and hasattr(self._obj, "keys")
                and not (isinstance(value, (list, dict)) or callable(value))):
            vp = Proxy._ValueProxy(self, idx)
            # str / torch.device are handed back plain (see _plain_get_value);
            # other simple types stay live proxies so studio edits keep tracking.
            plain = _plain_get_value(vp._resolve())
            return vp if plain is _KEEP_AS_PROXY else plain
        return value

    def __setitem__(self, key, value):
        """Support item assignment: proxy[key] = value"""
        if self._obj is None:
            raise TypeError("Proxy target not set")
        self._obj[key] = value

    def __delitem__(self, key):
        """Support item deletion: del proxy[key]"""
        if self._obj is None:
            raise TypeError("Proxy target not set")
        del self._obj[key]

    def __contains__(self, item):
        """Support 'in' operator: key in proxy"""
        if self._obj is None:
            return False
        return item in self._obj

    def keys(self):
        """Support dict.keys() method"""
        if self._obj is None:
            raise TypeError("Proxy target not set")
        return self._obj.keys() if hasattr(self._obj, 'keys') else []

    def eval(self):
        """Model eval mode"""
        self.get().eval()

    def train(self, mode: bool = True):
        """Model train mode"""
        self.get().train(mode)

    def values(self):
        """Support dict.values() method"""
        if self._obj is None:
            raise TypeError("Proxy target not set")
        return self._obj.values() if hasattr(self._obj, 'values') else []

    def items(self):
        """Support dict.items() method"""
        if self._obj is None:
            raise TypeError("Proxy target not set")
        return self._obj.items() if hasattr(self._obj, 'items') else []

    def __call__(self, *args, **kwargs):
        """Forward callable invocation to the wrapped object.

        This allows code that receives a ledger Proxy for a callable
        (e.g., a model or function) to call it directly: `proxy(x)`.
        """
        if self._obj is None:
            raise TypeError("Proxy target not set")
        target = self._obj

        # Perform call outside lock to avoid deadlocks if target itself
        # acquires locks and calls back into ledger.
        return target(*args, **kwargs)

    def __repr__(self):
        return f"Proxy({repr(self._obj)})"

    def __eq__(self, other):
        """Enable equality comparison with the wrapped object.

        This allows `proxy is None` to return True when the wrapped object is None.

        IMPORTANT: Use `proxy is None` or `proxy is not None` for None checks.
        Python's `is` operator cannot be overridden and `proxy is None` will always be False.
        """
        if other is None:
            return self._obj is None
        if isinstance(other, Proxy):
            return self._obj is other._obj
        return self._obj == other

    def __ne__(self, other):
        """Enable inequality comparison with the wrapped object.

        This allows `proxy is not None` to return False when the wrapped object is None.
        """
        return not self.__eq__(other)

    def __bool__(self):
        """Enable boolean evaluation of the proxy based on the wrapped object.

        This allows `bool(Proxy(None))` to return False and
        `if not proxy:` to work correctly when proxy wraps None.
        """
        if self._obj is None:
            return False
        return bool(self._obj)

    def __hash__(self):
        """Make Proxy hashable by hashing the wrapped object's identity.

        This allows Proxy objects to be used in sets and as dictionary keys.
        Uses id() for consistent hashing regardless of object's __hash__ implementation.
        """
        if self._obj is None:
            return hash(None)
        # Use id() to ensure consistent hashing even for unhashable wrapped objects
        return hash(id(self._obj))

    def __next__(self):
        """Allow the Proxy itself to act as an iterator when `next(proxy)` is
        called. We cache an internal iterator per-proxy so successive calls to
        `next(proxy)` advance through the wrapped object. The iterator is
        invalidated when `set()` is called.
        """
        try:
            return next(self._obj)
        except StopIteration:
            # Let StopIteration propagate naturally to signal end of iteration
            raise
        except Exception:
            if _debug_logging_enabled():
                traceback.print_exc()
            # clear cached iterator so future next(proxy) restarts
            try:
                if '_iterator' in self.__dict__:
                    object.__delattr__(self, '_iterator')
            except Exception:
                if _debug_logging_enabled():
                    traceback.print_exc()
            raise StopIteration

    # Context manager support so `with proxy as x:` works when the proxy
    # wraps an object that implements the context manager protocol. If the
    # wrapped object does not implement __enter__/__exit__, the proxy will
    # simply return the wrapped object from __enter__ and do nothing on exit.
    def __enter__(self):
        if self._obj is None:
            raise TypeError("Proxy target not set")
        target = self._obj

        enter = getattr(target, '__enter__', None)
        if callable(enter):
            # call __enter__ on the underlying object
            return enter()
        # fallback: return the underlying object itself
        return target

    def __exit__(self, exc_type, exc, tb):
        if self._obj is None:
            raise TypeError("Proxy target not set")
        target = self._obj

        exit_fn = getattr(target, '__exit__', None)
        if callable(exit_fn):
            return exit_fn(exc_type, exc, tb)
        # if underlying object had no __exit__, just return False
        return False


# Register Proxy as a virtual subclass of MutableMapping so isinstance(proxy, dict) works
# Note: This makes Proxy compatible with dict-like checks but doesn't inherit from dict
MutableMapping.register(Proxy)


def _register_yaml_representers() -> None:
    """Teach PyYAML to dump ledger proxies as their underlying value.

    A hyperparameter handle returned by ``watch_or_edit(..., flag='hyperparameters')``
    is a live ``Proxy`` / ``Proxy._ValueProxy``. When such a value flows into a
    library that serializes it (e.g. Ultralytics writes its run args to ``args.yaml``
    via ``yaml.safe_dump``), PyYAML has no representer for the proxy type and raises
    ``RepresenterError`` — and because the proxy masquerades as its wrapped type via
    ``__class__``, callers' ``isinstance(x, (int, str, ...))`` "stringify" guards skip
    it too. Registering representers that emit the *resolved* value makes proxies
    transparently serializable everywhere, so the live-proxy HP design stays
    compatible with such libraries. Registered on both the default and Safe dumpers.
    """
    def _represent_obj_proxy(dumper, data):
        return dumper.represent_data(data.get()) # Proxy -> wrapped object

    def _represent_value_proxy(dumper, data):
        return dumper.represent_data(data._resolve()) # _ValueProxy -> resolved value

    # Register on every dumper variant: the pure-Python Dumper/SafeDumper, the
    # libyaml C dumpers (CDumper/CSafeDumper — Ultralytics dumps with CSafeDumper),
    # and the base Representer/SafeRepresenter. Each keeps its own representer
    # table, so registering on one does not cover the others.
    for _name in ("Dumper", "SafeDumper", "CDumper", "CSafeDumper", "Representer", "SafeRepresenter"):
        _dumper = getattr(yaml, _name, None)
        if _dumper is not None:
            _dumper.add_representer(Proxy, _represent_obj_proxy)
            _dumper.add_representer(Proxy._ValueProxy, _represent_value_proxy)


def _register_json_default() -> None:
    """Teach the stdlib ``json`` encoder to serialize ledger proxies as their
    underlying value, mirroring :func:`_register_yaml_representers`.

    ``json`` has no global representer registry, so we wrap ``JSONEncoder.default``
    (the hook called for objects the encoder doesn't natively handle). The C
    encoder dispatches by concrete type, so a proxy — whose real type is not int/
    str/dict/... despite its ``__class__`` masquerade — reaches ``default`` and is
    replaced by its resolved value. Makes ``json.dumps``/``json.dump`` of HP
    proxies work everywhere (e.g. audit/JSON config dumps) without per-call hooks.
    """
    import json

    if getattr(json.JSONEncoder, "_wl_proxy_patched", False):
        return
    _orig_default = json.JSONEncoder.default

    def default(self, obj):
        if isinstance(obj, Proxy._ValueProxy):
            return obj._resolve()
        if isinstance(obj, Proxy):
            return obj.get()
        return _orig_default(self, obj)

    json.JSONEncoder.default = default
    json.JSONEncoder._wl_proxy_patched = True


_register_yaml_representers()
_register_json_default()


class Ledger:
    """Thread-safe ledger storing named registries for different object types.

    The ledger stores strong references by default and also supports weak
    registrations. If an object is requested via `get_*` and not present a
    `Proxy` placeholder is created, stored, and returned; calling
    `register_*` with the same name will update the proxy in-place.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # strong refs
        self._models: Dict[str, Any] = {}
        self._dataloaders: Dict[str, Any] = {}
        self._optimizers: Dict[str, Any] = {}
        self._dataframes: Dict[str, Any] = {}
        self._checkpoint_managers: Dict[str, Any] = {}
        # weak refs
        self._models_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._dataloaders_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._optimizers_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._dataframes_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._checkpoint_managers_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._hyperparams_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._loggers_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self._signals_weak: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        # proxies mapping name -> Proxy for placeholders
        self._proxies_models: Dict[str, Proxy] = {}
        self._proxies_dataloaders: Dict[str, Proxy] = {}
        self._proxies_optimizers: Dict[str, Proxy] = {}
        self._proxies_dataframes: Dict[str, Proxy] = {}
        self._proxies_checkpoint_managers: Dict[str, Proxy] = {}
        # hyperparameters registry (name -> dict)
        self._hyperparams: Dict[str, Dict[str, Any]] = {}
        self._proxies_hyperparams: Dict[str, Proxy] = {}
        # hyperparam file watchers: name -> dict(path, thread, stop_event)
        self._hp_watchers: Dict[str, Dict[str, Any]] = {}
        # loggers registry
        self._loggers: Dict[str, Any] = {}
        self._proxies_loggers: Dict[str, Proxy] = {}
        # signals registry (metrics, losses, etc.)
        self._signals: Dict[str, Any] = {}
        self._proxies_signals: Dict[str, Proxy] = {}

    # Generic helpers
    def _register(self, registry: Dict[str, Any], registry_weak: weakref.WeakValueDictionary, proxies: Dict[str, Proxy], name: str, obj: Any, weak: bool = False) -> None:
        with self._lock:
            if weak:
                registry.pop(name, None)
                registry_weak[name] = obj
                return registry_weak[name]
            else:
                proxy = proxies.get(name)
                if proxy is not None:
                    # update proxy in-place and keep the proxy as the public handle
                    proxy.set(obj)
                    registry[name] = proxy
                else:
                    registry[name] = obj if obj is not None else Proxy(None)
                if name in registry_weak:
                    try:
                        del registry_weak[name]
                    except KeyError:
                        pass
                return registry[name]

    def _get(self, registry: Dict[str, Any], registry_weak: weakref.WeakValueDictionary, proxies: Dict[str, Proxy], name: Optional[str] = None) -> Any:
        with self._lock:
            if name is not None:
                if name in registry:
                    return registry[name]
                if name in registry_weak:
                    return registry_weak[name]
                # create a placeholder proxy, store it strongly and return it
                proxy = Proxy(None)
                registry[name] = proxy
                proxies[name] = proxy
                return proxy

            # if name is None and exactly one total item exists, return it
            keys = set(registry.keys()) | set(registry_weak.keys())
            if len(keys) == 1:
                k = next(iter(keys))
                return registry.get(k, registry_weak.get(k))
            raise KeyError("multiple entries present, specify a name")

    def _list(self, registry: Dict[str, Any], registry_weak: weakref.WeakValueDictionary) -> List[str]:
        with self._lock:
            # combine keys from strong and weak registries
            keys = list(dict.fromkeys(list(registry.keys()) + list(registry_weak.keys())))
            return keys

    def _unregister(self, registry: Dict[str, Any], registry_weak: weakref.WeakValueDictionary, proxies: Dict[str, Proxy], name: str) -> None:
        with self._lock:
            registry.pop(name, None)
            try:
                del registry_weak[name]
            except KeyError:
                pass
            proxies.pop(name, None)

    # ===========================
    # Hyperparameters
    # ===========================
    def register_hyperparams(self, params: Dict[str, Any] = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
        """Register a dict of hyperparameters under `name`. Overwrites any
        existing entry. If a Proxy placeholder exists for this name it is
        updated in-place (so external references continue to work).
        """
        obj_to_register = params
        with self._lock:
            existing = self._hyperparams.get(name)
            if isinstance(existing, Proxy):
                wrapped = existing.get()
                if isinstance(wrapped, dict) and isinstance(params, dict):
                    # Keep wrapped dict identity stable for true in-place updates.
                    wrapped.clear()
                    wrapped.update(params)
                    obj_to_register = wrapped
            elif isinstance(existing, dict) and isinstance(params, dict):
                # Keep previously registered dict object identity stable.
                existing.clear()
                existing.update(params)
                obj_to_register = existing
        return self._register(
            self._hyperparams,
            self._hyperparams_weak,
            self._proxies_hyperparams,
            name,
            obj_to_register,
            weak=weak,
        )

    def get_hyperparams(self, name: str = DEFAULT_NAME) -> Any:
        """Get hyperparams by name. Creates a placeholder Proxy(None) if not yet registered."""
        with self._lock:
            if name in self._hyperparams:
                return self._hyperparams[name]
            # create placeholder proxy
            proxy = Proxy({})
            self._hyperparams[name] = proxy
            self._proxies_hyperparams[name] = proxy
            return proxy

    def list_hyperparams(self) -> List[str]:
        with self._lock:
            return list(self._hyperparams.keys())

    def has_serving_config(self) -> bool:
        """True if any hyperparameters set holds a non-empty mapping.

        Distinguishes a genuine ``register_hyperparams`` from the empty
        ``Proxy({})`` placeholder that ``get_hyperparams`` creates on first
        access — so callers can tell whether serving config (TLS, ports,
        ``root_log_dir``) was actually wrapped before ``serve()``. Checking
        ``list_hyperparams()`` alone is not enough: a bare ``get_hyperparams``
        call already leaves an (empty) placeholder behind.
        """
        with self._lock:
            entries = list(self._hyperparams.values())
        for entry in entries:
            resolved = entry.get() if Proxy.is_proxy(entry) else entry
            if isinstance(resolved, dict) and len(resolved) > 0:
                return True
        return False

    def set_hyperparam(self, key_path: str, value: Any, name: str = DEFAULT_NAME) -> None:
        """Set a nested hyperparameter using dot-separated `key_path`.
        Example: set_hyperparam(name='exp', key_path='data.train.batch_size', value=128)
        """
        with self._lock:
            if name is None:
                from weightslab.backend.ledgers import resolve_hp_name
                name = resolve_hp_name()
            if name is None or name not in self._hyperparams:
                # If still None and we have sets, take the first as ultimate fallback
                keys = list(self._hyperparams.keys())
                if not name and keys:
                    name = keys[0]

            hp = self._hyperparams.get(name, Proxy({}))
            parts = key_path.split('.') if key_path else []
            cur = hp
            for p in parts[:-1]:
                if p not in cur or not isinstance(cur[p], dict):
                    cur[p] = {}
                cur = cur[p]
            cur[parts[-1]] = value

    def watch_hyperparams_file(self, path: str, poll_interval: float = 1.0, name: str = DEFAULT_NAME) -> None:
        """Start (or restart) a background watcher that loads the YAML at
        `path` into the hyperparams registry under `name`. The file is polled
        every `poll_interval` seconds. If a watcher already exists for `name`
        it will be stopped and replaced.

        A file that is there is loaded before this returns: loaded later, from
        the watcher's thread, it would overwrite a value changed meanwhile.
        """
        with self._lock:
            # stop existing watcher if present
            existing = self._hp_watchers.get(name)
            if existing is not None:
                try:
                    existing['stop_event'].set()
                    existing['thread'].join(timeout=1.0)
                except Exception:
                    pass

            stop_event = threading.Event()
            last_mtime = None

            def _load_if_changed():
                nonlocal last_mtime
                if not os.path.exists(path):
                    return
                mtime = os.path.getmtime(path)
                if mtime == last_mtime:
                    return
                with open(path, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                if data is None:
                    data = {}
                with self._lock:
                    # stopped or replaced while it was reading the file
                    if stop_event.is_set():
                        return
                    if isinstance(data, dict):  # ignore invalid top-level content
                        self.register_hyperparams(params=data, name=name)
                last_mtime = mtime

            def _watcher():
                while not stop_event.is_set():
                    try:
                        _load_if_changed()
                        # sleep with small increments to be responsive to stop_event
                        for _ in range(int(max(1, poll_interval * 10))):
                            if stop_event.is_set():
                                break
                            time.sleep(poll_interval / 10.0)
                    except Exception:
                        # swallow errors to keep watcher alive; user can inspect file
                        time.sleep(poll_interval)

            try:
                _load_if_changed()
            except Exception:
                pass  # unreadable for now: the watcher tries again

            th = threading.Thread(target=_watcher, name=f"WL-HP_Watcher_{name}", daemon=True)
            self._hp_watchers[name] = {'path': path, 'thread': th, 'stop_event': stop_event}
            th.start()

    def unwatch_hyperparams_file(self, name: str = DEFAULT_NAME) -> None:
        """Stop a running hyperparams file watcher for `name` if present."""
        with self._lock:
            existing = self._hp_watchers.pop(name, None)
            if existing is None:
                return
            try:
                existing['stop_event'].set()
                existing['thread'].join(timeout=1.0)
            except Exception:
                pass

    # ===========================
    # Loggers
    # ===========================
    def register_logger(self, logger: Any = None, name: str = DEFAULT_NAME, weak: bool = False) -> None:
        return self._register(self._loggers, self._loggers_weak, self._proxies_loggers, name, logger, weak=weak)

    def get_logger(self, name: str = DEFAULT_NAME) -> Any:
        with self._lock:
            if name in self._loggers:
                return self._loggers[name]
            proxy = Proxy(None)
            self._loggers[name] = proxy
            self._proxies_loggers[name] = proxy
            return proxy

    def list_loggers(self) -> List[str]:
        with self._lock:
            return list(self._loggers.keys())

    def unregister_logger(self, name: str = DEFAULT_NAME) -> None:
        with self._lock:
            self._loggers.pop(name, None)
            self._proxies_loggers.pop(name, None)

    # ===========================
    # Signals (metrics, loss functions, monitors)
    # ===========================
    def register_signal(self, signal: Any = None, name: str = DEFAULT_NAME, weak: bool = False) -> None:
        return self._register(self._signals, self._signals_weak, self._proxies_signals, name, signal, weak=weak)

    def get_signal(self, name: str = DEFAULT_NAME) -> Any:
        with self._lock:
            if name in self._signals:
                return self._signals[name]
            proxy = Proxy(None)
            self._signals[name] = proxy
            self._proxies_signals[name] = proxy
            return proxy

    def get_loss(self, name: str = DEFAULT_NAME) -> Any:
        return self.get_signal(name)

    def get_metric(self, name: str = DEFAULT_NAME) -> Any:
        return self.get_signal(name)

    def get_criterion(self, name: str = DEFAULT_NAME) -> Any:
        return self.get_signal(name)

    def list_signals(self) -> List[str]:
        with self._lock:
            return list(self._signals.keys())

    def unregister_signal(self, name: str = DEFAULT_NAME) -> None:
        with self._lock:
            self._signals.pop(name, None)
            self._proxies_signals.pop(name, None)

    # ===========================
    # Checkpoint managers
    # ===========================
    def register_checkpoint_manager(self, manager: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> Any:
        return self._register(self._checkpoint_managers, self._checkpoint_managers_weak, self._proxies_checkpoint_managers, name, manager, weak=weak)

    def get_checkpoint_manager(self, name: str = DEFAULT_NAME) -> Any:
        return self._get(self._checkpoint_managers, self._checkpoint_managers_weak, self._proxies_checkpoint_managers, name)

    def list_checkpoint_managers(self) -> List[str]:
        return self._list(self._checkpoint_managers, self._checkpoint_managers_weak)

    def unregister_checkpoint_manager(self, name: str = DEFAULT_NAME) -> None:
        self._unregister(self._checkpoint_managers, self._checkpoint_managers_weak, self._proxies_checkpoint_managers, name)

    # ===========================
    # DataFrames (e.g., shared sample stats managers)
    # ===========================
    def register_dataframe(self, dataframe: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
        return self._register(self._dataframes, self._dataframes_weak, self._proxies_dataframes, name, dataframe, weak=weak)

    def get_dataframe(self, name: str = DEFAULT_NAME) -> Any:
        return self._get(self._dataframes, self._dataframes_weak, self._proxies_dataframes, name)

    def list_dataframes(self) -> List[str]:
        return self._list(self._dataframes, self._dataframes_weak)

    def unregister_dataframe(self, name: str = DEFAULT_NAME) -> None:
        self._unregister(self._dataframes, self._dataframes_weak, self._proxies_dataframes, name)

    # ===========================
    # Models
    # ===========================
    def register_model(self, model: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
        self._register(self._models, self._models_weak, self._proxies_models, name, model, weak=weak)

    def get_model(self, name: str = DEFAULT_NAME) -> Any:
        return self._get(self._models, self._models_weak, self._proxies_models, name)

    def list_models(self) -> List[str]:
        return self._list(self._models, self._models_weak)

    def unregister_model(self, name: str = DEFAULT_NAME) -> None:
        self._unregister(self._models, self._models_weak, self._proxies_models, name)

    # ===========================
    # Dataloaders
    # ===========================
    def register_dataloader(self, dataloader: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
        self._register(self._dataloaders, self._dataloaders_weak, self._proxies_dataloaders, name, dataloader, weak=weak)

    def get_dataloader(self, name: str = DEFAULT_NAME) -> Any:
        if name is None:
            return Proxy({})
        return self._get(self._dataloaders, self._dataloaders_weak, self._proxies_dataloaders, name)

    def list_dataloaders(self) -> List[str]:
        return self._list(self._dataloaders, self._dataloaders_weak)

    def unregister_dataloader(self, name: str = DEFAULT_NAME) -> None:
        self._unregister(self._dataloaders, self._dataloaders_weak, self._proxies_dataloaders, name)

    def register_dataloaders_dict(self, dataloaders: Dict[str, Any], weak: bool = False) -> None:
        """Register multiple dataloaders from a dict, e.g., {'train': train_loader, 'val': val_loader}."""
        for name, loader in dataloaders.items():
            self.register_dataloader(loader, weak=weak, name=name)

    def get_dataloaders_dict(self, names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get multiple dataloaders as a dict. If names is None, returns common default names.

        Args:
            names: List of dataloader names to retrieve. If None, uses ['train', 'val', 'test'].

        Returns:
            Dict mapping each name to its Proxy (creates Proxy(None) if not yet registered).
        """
        if names is None:
            names = self.list_dataloaders()

        result = {}
        for name in names:
            result[name] = self.get_dataloader(name)
        return result

    # ===========================
    # Optimizers
    # ===========================
    def register_optimizer(self, optimizer: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
        self._register(self._optimizers, self._optimizers_weak, self._proxies_optimizers, name, optimizer, weak=weak)

    def get_optimizer(self, name: str = DEFAULT_NAME) -> Any:
        return self._get(self._optimizers, self._optimizers_weak, self._proxies_optimizers, name)

    def list_optimizers(self) -> List[str]:
        return self._list(self._optimizers, self._optimizers_weak)

    def unregister_optimizer(self, name: str = DEFAULT_NAME) -> None:
        self._unregister(self._optimizers, self._optimizers_weak, self._proxies_optimizers, name)

    # ===========================
    # Convenience
    # ===========================
    def clear(self) -> None:
        """Clear all registries."""
        with self._lock:
            self._models.clear()
            self._dataloaders.clear()
            self._optimizers.clear()
            self._dataframes.clear()
            self._checkpoint_managers.clear()
            self._hyperparams.clear()
            self._loggers.clear()
            self._signals.clear()
            self._models_weak.clear()
            self._dataloaders_weak.clear()
            self._optimizers_weak.clear()
            self._dataframes_weak.clear()
            self._checkpoint_managers_weak.clear()
            self._hyperparams_weak.clear()
            self._loggers_weak.clear()
            self._signals_weak.clear()
            self._proxies_models.clear()
            self._proxies_dataloaders.clear()
            self._proxies_optimizers.clear()
            self._proxies_dataframes.clear()
            self._proxies_checkpoint_managers.clear()
            self._proxies_hyperparams.clear()
            self._proxies_loggers.clear()
            self._proxies_signals.clear()

        # Also reset the module-level sample-UID state so a freshly registered
        # dataset numbers its samples from 0 again. Without this, a previous
        # session/test leaves `_UID_CNT` advanced and the next dataset's auto-
        # assigned UIDs are offset (a cross-session/cross-test contamination).
        # Lazy import: data_samples_with_ops imports this module, so importing it
        # here at call time (not module load) avoids a circular import.
        try:
            from weightslab.data import data_samples_with_ops as _dswo
            _dswo._UID_CNT = 0
            _dswo._GLOBAL_UID_REGISTRY.clear()
        except Exception:
            pass

        # src caches the dataframe handle, which is one of the proxies just
        # dropped: the next registration makes a NEW proxy, and save_signals
        # kept writing to the dead one while the new run's table stayed empty.
        # wl.clear_all() resets it too; this covers ledgers.clear_all() called
        # directly. sys.modules, not an import: never loaded, nothing cached.
        src = sys.modules.get("weightslab.src")
        if src is not None:
            src.DATAFRAME_M = None

    def snapshot(self) -> Dict[str, List[str]]:
        """Return the current keys for all registries (a lightweight snapshot)."""
        with self._lock:
            return {
                "models": list(self._models.keys()),
                "dataloaders": list(self._dataloaders.keys()),
                "optimizers": list(self._optimizers.keys()),
                "dataframes": list(self._dataframes.keys()),
                "hyperparams": list(self._hyperparams.keys()),
                "loggers": list(self._loggers.keys()),
                "checkpoint_managers": list(self._checkpoint_managers.keys()),
            }

    def __repr__(self) -> str:
        s = self.snapshot()
        return str(s)


# Module-level singleton
GLOBAL_LEDGER = Ledger()


# Model
def get_model(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_model(name)

def get_models() -> List[str]:
    return GLOBAL_LEDGER.list_models()

def list_models() -> List[str]:
    return GLOBAL_LEDGER.list_models()

def register_model(model: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
    name = DEFAULT_NAME if name is None else name
    get_model(name) # Init empty proxy
    GLOBAL_LEDGER.register_model(model, weak=weak, name=name)


# Dataloaders
def get_dataloader(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_dataloader(name)

def get_dataloaders(names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Get multiple dataloaders as a dict. If names is None, uses ['train', 'val', 'test'].

    Returns dict mapping each name to its Proxy (creates Proxy(None) if not yet registered).
    """
    return GLOBAL_LEDGER.get_dataloaders_dict(names)

def register_dataloaders(dataloaders: Dict[str, Any], weak: bool = False) -> None:
    """Register multiple dataloaders from a dict, e.g., {'train': train_loader, 'val': val_loader}."""
    for k in dataloaders.keys():
        get_dataloader(k) # Init empty proxy - get_dataloaders(list(dataloaders.keys()))
    GLOBAL_LEDGER.register_dataloaders_dict(dataloaders, weak=weak)

def list_dataloaders() -> List[str]:
    return GLOBAL_LEDGER.list_dataloaders()

def register_dataloader(dataloader: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
    name = DEFAULT_NAME if name is None else name
    get_dataloader(name) # Init the empty proxy first
    GLOBAL_LEDGER.register_dataloader(dataloader, weak=weak, name=name)


# Optimizer
def get_optimizer(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_optimizer(name)

def get_optimizers() -> List[str]:
    return GLOBAL_LEDGER.list_optimizers()

def list_optimizers() -> List[str]:
    return GLOBAL_LEDGER.list_optimizers()

def register_optimizer(optimizer: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
    name = DEFAULT_NAME if name is None else name
    get_optimizer(name) # Init the empty proxy first
    GLOBAL_LEDGER.register_optimizer(optimizer, weak=weak, name=name)

# Hyperparameters
def get_hyperparams(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_hyperparams(name)

def list_hyperparams() -> List[str]:
    return GLOBAL_LEDGER.list_hyperparams()

def has_serving_config() -> bool:
    """True when serving config (hyperparameters) has been wrapped.

    See :meth:`GrayBoxLedger.has_serving_config`. Used by ``wl.serve`` to guard
    against exposing an unconfigured backend.
    """
    return GLOBAL_LEDGER.has_serving_config()

def resolve_hp_name() -> str | None:
    """Resolve a sensible hyperparam set name from the ledger.
    Checks for 'main', then 'experiment', then falls back to the first registered name.
    """
    names = list_hyperparams()
    if not names:
        return 'unknown'
    if 'main' in names:
        return 'main'
    if 'experiment' in names:
        return 'experiment'
    # If we have any names at all, returning the first one is better than returning None
    # and causing a "Cannot resolve hyperparams name" error in the UI.
    return names[-1] # first is empty proxy parameters generated at init

def set_hyperparam(key_path: str, value: Any, name: str = DEFAULT_NAME) -> None:
    try:
        return GLOBAL_LEDGER.set_hyperparam(key_path, value, name=name)
    except IndexError:
        logger.error(f'no hyperparams registered under {name}')

def watch_hyperparams_file(path: str, poll_interval: float = 1.0, name: str = DEFAULT_NAME) -> None:
    return GLOBAL_LEDGER.watch_hyperparams_file(
        path, poll_interval=poll_interval, name=name)

def unwatch_hyperparams_file(name: str = DEFAULT_NAME) -> None:
    return GLOBAL_LEDGER.unwatch_hyperparams_file(name)

def register_hyperparams(params: Dict[str, Any] = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
    name = DEFAULT_NAME if name is None else name
    get_hyperparams(name) # Init empty proxy
    GLOBAL_LEDGER.register_hyperparams(params, weak=weak, name=name)


# Logger
def register_logger(logger: Any = None, name: str = DEFAULT_NAME) -> None:
    name = DEFAULT_NAME if name is None else name
    get_logger(name) # Init empty proxy
    GLOBAL_LEDGER.register_logger(logger, name=name)

def get_logger(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_logger(name)

def list_loggers() -> List[str]:
    return GLOBAL_LEDGER.list_loggers()

def unregister_logger(name: str = DEFAULT_NAME) -> None:
    return GLOBAL_LEDGER.unregister_logger(name)


# Signals
def register_signal(signal: Any = None, name: str = DEFAULT_NAME) -> None:
    name = DEFAULT_NAME if name is None else name
    get_signal(name) # Init empty proxy
    GLOBAL_LEDGER.register_signal(signal, name=name)

def get_signal(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_signal(name)

def list_signals() -> List[str]:
    return GLOBAL_LEDGER.list_signals()

def unregister_signal(name: str = DEFAULT_NAME) -> None:
    return GLOBAL_LEDGER.unregister_signal(name)


# Checkpoint managers
def register_checkpoint_manager(manager: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> Any:
    name = DEFAULT_NAME if name is None else name
    get_checkpoint_manager(name) # Init empty proxy
    return GLOBAL_LEDGER.register_checkpoint_manager(manager, weak=weak, name=name)

def get_checkpoint_manager(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_checkpoint_manager(name)

def get_viewer_workspace(name: str = DEFAULT_NAME) -> Optional[str]:
    """Where a read-only checkpoint manager's session (a viewer over existing
    experiments) writes its own files -- data view, logs, audit log, notebook --
    instead of root_log_dir, whose experiment folders it never writes to. None
    when the registered manager is not read-only."""
    try:
        cm = GLOBAL_LEDGER.get_checkpoint_manager(name)
        if getattr(cm, "read_only", False) is True and getattr(cm, "workspace_dir", None):
            return str(cm.workspace_dir)
    except Exception:
        pass
    return None

def list_checkpoint_managers() -> List[str]:
    return GLOBAL_LEDGER.list_checkpoint_managers()

def unregister_checkpoint_manager(name: str = DEFAULT_NAME) -> None:
    GLOBAL_LEDGER.unregister_checkpoint_manager(name)


# DataFrames
def register_dataframe(dataframe: Any = None, weak: bool = False, name: str = DEFAULT_NAME) -> None:
    name = DEFAULT_NAME if name is None else name
    get_dataframe(name) # Init empty proxy
    return GLOBAL_LEDGER.register_dataframe(dataframe, weak=weak, name=name)

def get_dataframe(name: str = DEFAULT_NAME) -> Any:
    return GLOBAL_LEDGER.get_dataframe(name)

def list_dataframes() -> List[str]:
    return GLOBAL_LEDGER.list_dataframes()

def unregister_dataframe(name: str = DEFAULT_NAME) -> None:
    return GLOBAL_LEDGER.unregister_dataframe(name)


# Convenience
def clear_all() -> None:
    """Clear all registries (models, dataloaders, optimizers, dataframes, hyperparams, loggers, signals, etc.)"""
    return GLOBAL_LEDGER.clear()
