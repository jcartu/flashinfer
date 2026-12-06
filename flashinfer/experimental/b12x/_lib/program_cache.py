"""Argument-key memoization with explicit production-program reclamation."""

from __future__ import annotations

import functools
import gc
import itertools
import struct
import sys
import time
import weakref
from collections import namedtuple
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from enum import Enum, Flag
from pathlib import (
    Path,
    PosixPath,
    PurePath,
    PurePosixPath,
    PureWindowsPath,
    WindowsPath,
)
from threading import RLock
from types import GetSetDescriptorType, MemberDescriptorType
from typing import Generic

from .compile_plan import (
    CompiledCuTeProgram,
    _RESIDENT_PROGRAMS,
    evict_unretained_triton,
    planning,
    program_keys,
    retained_program_keys,
)

_CACHES = weakref.WeakSet()
_MAPPING_CACHES = []
_PREPARATION_CACHE = ContextVar("b12x_preparation_program_cache", default=None)


class PreparationProgramCache:
    """Factory results owned by one job, never by the process-wide registry."""

    def __init__(self, timing=None):
        self._caches = {}
        self._timing = timing

    @contextmanager
    def activate(self):
        token = _PREPARATION_CACHE.set(self)
        try:
            yield
        finally:
            _PREPARATION_CACHE.reset(token)

    def call(self, factory, args, kwargs):
        key = _preparation_key(args, kwargs, factory._context_key)
        memo = self._caches.get(factory)
        if memo is None:
            memo = program_cache(factory._function, context_key=factory._context_key)
            self._caches[factory] = memo
        before = memo._misses
        timing = self._timing
        if timing is None or timing.path is None:
            return memo._call_with_key(key, args, kwargs)
        label = f"factory.{factory.__module__}.{factory.__name__}"
        started = time.perf_counter()
        try:
            with timing.span(label):
                return memo._call_with_key(key, args, kwargs)
        finally:
            timing.add(
                label + (".miss" if memo._misses != before else ".hit"),
                time.perf_counter() - started,
            )

    def clear(self):
        count = sum(len(cache._values) for cache in self._caches.values())
        for cache in self._caches.values():
            cache.cache_clear()
        self._caches.clear()
        if count and self._timing is not None:
            self._timing.record("factory_cache_clear", entries=count)
        return count


def register_program_cache(cache, *, mirrors=(), lock=None):
    if not any(existing is cache for existing, _, _ in _MAPPING_CACHES):
        _MAPPING_CACHES.append((cache, tuple(mirrors), lock))


_MAX_METADATA_NODES = 65_536
_MAX_METADATA_DEPTH = 64
_PATH_TYPES = frozenset(
    (PurePath, PurePosixPath, PureWindowsPath, Path, PosixPath, WindowsPath)
)
_SCALAR_TYPES = (bool, int, str, bytes)
_TYPE_TOKENS: dict[int, tuple[weakref.ref, int]] = {}
_TYPE_TOKEN_LOCK = RLock()
_NEXT_TYPE_TOKEN = itertools.count(1)


def _type_token(kind) -> int:
    key = id(kind)
    with _TYPE_TOKEN_LOCK:
        entry = _TYPE_TOKENS.get(key)
        if entry is not None and entry[0]() is kind:
            return entry[1]
        token = next(_NEXT_TYPE_TOKEN)

        def _cleanup(_ref, _key=key, _token=token):
            with _TYPE_TOKEN_LOCK:
                current = _TYPE_TOKENS.get(_key)
                if current is not None and current[1] == _token:
                    _TYPE_TOKENS.pop(_key, None)

        _TYPE_TOKENS[key] = (weakref.ref(kind, _cleanup), token)
        return token


_TYPE_DICTOFFSET = type.__dict__["__dictoffset__"]
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_DICT = type.__dict__["__dict__"]


def _type_has_dict(kind) -> bool:
    return _TYPE_DICTOFFSET.__get__(kind) != 0


def _is_descriptor_object(obj) -> bool:
    return any(
        "__get__" in cls_vars or "__set__" in cls_vars or "__delete__" in cls_vars
        for cls_vars in (_TYPE_DICT.__get__(t) for t in _TYPE_MRO.__get__(type(obj)))
    )


def _is_stateless_namedtuple(kind) -> bool:
    if not hasattr(kind, "_fields") or _type_has_dict(kind):
        return False
    return all(
        not isinstance(attr_val, MemberDescriptorType)
        for cls in _TYPE_MRO.__get__(kind)
        if cls not in (tuple, object)
        for attr_val in _TYPE_DICT.__get__(cls).values()
    )


def _is_allowed_mapping(kind) -> bool:
    if kind is dict:
        return True
    for module_name in (
        "b12x.preparation.types",
        "flashinfer.experimental.b12x.preparation.types",
    ):
        module = sys.modules.get(module_name)
        frozen_type = (
            getattr(module, "FrozenMapping", None) if module is not None else None
        )
        if frozen_type is not None and kind is frozen_type:
            return True
    return False


def _is_mapping_type(kind) -> bool:
    try:
        return issubclass(kind, Mapping)
    except TypeError:
        for cls in kind.__mro__:
            if cls is Mapping or cls is dict:
                return True
            if cls is kind:
                continue
            try:
                if issubclass(cls, Mapping):
                    return True
            except TypeError:
                continue
        return False


def _dataclass_field_items(kind, value):
    mro = _TYPE_MRO.__get__(kind)
    if not all(cls is object or cls is Generic or is_dataclass(cls) for cls in mro):
        raise TypeError(
            f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
        )
    dc_fields = fields(value)
    if any(type(field.name) is not str for field in dc_fields):
        raise TypeError(
            f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
        )
    declared = {field.name for field in dc_fields}
    slot_descriptors: dict[str, MemberDescriptorType] = {}
    hidden_slots: list[MemberDescriptorType] = []
    class_defaults: dict[str, object] = {}
    dict_descriptor = None
    for cls in mro:
        if cls is object or cls is Generic:
            continue
        cls_vars = _TYPE_DICT.__get__(cls)
        if "__getattribute__" in cls_vars or "__getattr__" in cls_vars:
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
        if "__dict__" in cls_vars:
            descr = cls_vars["__dict__"]
            if not isinstance(descr, GetSetDescriptorType):
                raise TypeError(
                    f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
                )
            if dict_descriptor is None:
                dict_descriptor = descr
        for attr_name, attr_val in cls_vars.items():
            if isinstance(attr_val, MemberDescriptorType):
                if attr_name not in declared or attr_name in slot_descriptors:
                    raise TypeError(
                        f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
                    )
                if attr_name in class_defaults:
                    hidden_slots.append(attr_val)
                else:
                    slot_descriptors[attr_name] = attr_val
            elif attr_name in declared:
                if _is_descriptor_object(attr_val):
                    raise TypeError(
                        f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
                    )
                if (
                    attr_name not in slot_descriptors
                    and attr_name not in class_defaults
                ):
                    class_defaults[attr_name] = attr_val
    instance_dict = None
    if _type_has_dict(kind):
        if dict_descriptor is None:
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
        instance_dict = dict_descriptor.__get__(value, kind)
        if type(instance_dict) is not dict:
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
        if any(type(k) is not str for k in instance_dict):
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
        keys = set(instance_dict)
        if not keys <= declared or (keys & slot_descriptors.keys()):
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
    for hidden_slot in hidden_slots:
        try:
            hidden_slot.__get__(value, kind)
        except AttributeError:
            continue
        raise TypeError(
            f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
        )
    items = []
    for dc_field in dc_fields:
        name = dc_field.name
        if name in slot_descriptors:
            try:
                field_value = slot_descriptors[name].__get__(value, kind)
            except AttributeError as exc:
                raise TypeError(
                    f"preparation program cache requires initialized metadata fields on {kind.__qualname__}"
                ) from exc
        elif instance_dict is not None and name in instance_dict:
            field_value = instance_dict[name]
        elif name in class_defaults:
            field_value = class_defaults[name]
        else:
            raise TypeError(
                f"preparation program cache requires initialized metadata fields on {kind.__qualname__}"
            )
        items.append((name, field_value))
    return items


def _metadata_key(value, _active=None, _budget=None, _depth=0):
    if _depth > _MAX_METADATA_DEPTH:
        raise TypeError("preparation program cache requires bounded metadata arguments")
    if _budget is None:
        _budget = [_MAX_METADATA_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise TypeError("preparation program cache requires bounded metadata arguments")
    kind = type(value)
    torch = sys.modules.get("torch")
    if torch is not None:
        if isinstance(value, torch.Tensor):
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
        if kind is torch.dtype or kind is torch.device:
            return (kind, value)
    if value is None or any(kind is t for t in _SCALAR_TYPES):
        return (kind, value)
    if kind is float:
        return (float, struct.pack("!d", value))
    if _active is None:
        _active = set()
    if _is_mapping_type(kind):
        if not _is_allowed_mapping(kind):
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
        # Dicts and FrozenMapping share the Mapping tag so interchangeable
        # payloads hit the same cache entry regardless of key order.
        obj_id = id(value)
        if obj_id in _active:
            raise TypeError(
                "preparation program cache requires acyclic metadata arguments"
            )
        _active.add(obj_id)
        try:
            entries = [
                (
                    _metadata_key(k, _active, _budget, _depth + 1),
                    _metadata_key(v, _active, _budget, _depth + 1),
                )
                for k, v in value.items()
            ]
        finally:
            _active.discard(obj_id)
        if len({k for k, _ in entries}) != len(value):
            raise TypeError(
                "preparation program cache requires metadata arguments with distinct canonical keys"
            )
        return (Mapping, frozenset(entries))
    if issubclass(kind, Enum):
        enum_token = _type_token(kind)
        member_name = getattr(value, "_name_", None)
        if type(member_name) is str and kind.__members__.get(member_name) is value:
            value_key = _metadata_key(value._value_, _active, _budget, _depth + 1)
            return (Enum, enum_token, member_name, value_key)
        if issubclass(kind, Flag):
            return (
                Enum,
                enum_token,
                _metadata_key(value._value_, _active, _budget, _depth + 1),
            )
        raise TypeError(
            f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
        )
    if isinstance(value, PurePath):
        if any(kind is t for t in _PATH_TYPES):
            return (kind, str(value))
        raise TypeError(
            f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
        )
    if isinstance(value, tuple):
        if (
            kind is not tuple
            and not (torch is not None and kind is torch.Size)
            and not _is_stateless_namedtuple(kind)
        ):
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
            )
        obj_id = id(value)
        if obj_id in _active:
            raise TypeError(
                "preparation program cache requires acyclic metadata arguments"
            )
        _active.add(obj_id)
        try:
            tag = (
                kind
                if kind is tuple or (torch is not None and kind is torch.Size)
                else ("namedtuple", _type_token(kind))
            )
            return (
                tag,
                tuple(
                    _metadata_key(item, _active, _budget, _depth + 1)
                    for item in tuple.__iter__(value)
                ),
            )
        finally:
            _active.discard(obj_id)
    if kind is list:
        obj_id = id(value)
        if obj_id in _active:
            raise TypeError(
                "preparation program cache requires acyclic metadata arguments"
            )
        _active.add(obj_id)
        try:
            return (
                list,
                tuple(
                    _metadata_key(item, _active, _budget, _depth + 1) for item in value
                ),
            )
        finally:
            _active.discard(obj_id)
    if kind is frozenset:
        obj_id = id(value)
        if obj_id in _active:
            raise TypeError(
                "preparation program cache requires acyclic metadata arguments"
            )
        _active.add(obj_id)
        try:
            items = frozenset(
                _metadata_key(item, _active, _budget, _depth + 1) for item in value
            )
        finally:
            _active.discard(obj_id)
        if len(items) != len(value):
            raise TypeError(
                "preparation program cache requires metadata arguments with distinct canonical keys"
            )
        return (frozenset, items)
    if is_dataclass(value) and not isinstance(value, type):
        raw_items = _dataclass_field_items(kind, value)
        obj_id = id(value)
        if obj_id in _active:
            raise TypeError(
                "preparation program cache requires acyclic metadata arguments"
            )
        _active.add(obj_id)
        try:
            items = tuple(
                (name, _metadata_key(field_value, _active, _budget, _depth + 1))
                for name, field_value in raw_items
            )
            return (("dataclass", _type_token(kind)), items)
        finally:
            _active.discard(obj_id)
    raise TypeError(
        f"preparation program cache requires metadata arguments, got {kind.__qualname__}"
    )


def _preparation_key(args, kwargs, context_key):
    budget = [_MAX_METADATA_NODES]
    active = set()
    kw_items = []
    for name, val in kwargs.items():
        if type(name) is not str:
            raise TypeError(
                f"preparation program cache requires metadata arguments, got {type(name).__qualname__}"
            )
        kw_items.append((name, _metadata_key(val, active, budget, 1)))
    arg_key = (
        planning(),
        tuple(_metadata_key(arg, active, budget, 1) for arg in args),
        frozenset(kw_items),
    )
    if context_key is None:
        return arg_key
    return (*arg_key, _metadata_key(context_key(*args, **kwargs), active, budget, 1))


_CacheInfo = namedtuple("CacheInfo", "hits misses maxsize currsize")


class program_cache:
    def __init__(self, function=None, *, scope="process", context_key=None):
        if scope not in ("process", "preparation"):
            raise ValueError("program cache scope must be process or preparation")
        if function is not None:
            functools.update_wrapper(self, function)
        self._function = function
        self._scope = scope
        self._context_key = context_key
        self._values = {}
        self._lock = RLock()
        self._hits = self._misses = 0
        _CACHES.add(self)

    def __call__(self, *args, **kwargs):
        if self._function is None:
            return type(self)(args[0], scope=self._scope, context_key=self._context_key)
        if self._scope == "preparation":
            scope = _PREPARATION_CACHE.get()
            if scope is None:
                return self._function(*args, **kwargs)
            return scope.call(self, args, kwargs)
        if self._context_key is not None:
            extra = self._context_key(*args, **kwargs)
            key = functools._make_key((*args, extra), kwargs, typed=False)
        else:
            key = functools._make_key(args, kwargs, typed=False)
        return self._call_with_key(key, args, kwargs)

    def _call_with_key(self, key, args, kwargs):
        with self._lock:
            if key in self._values:
                self._hits += 1
                return self._values[key]
            self._misses += 1
        value = self._function(*args, **kwargs)
        with self._lock:
            self._values[key] = value
        return value

    def cache_info(self):
        with self._lock:
            return _CacheInfo(self._hits, self._misses, None, len(self._values))

    def cache_clear(self):
        with self._lock:
            self._values.clear()
            self._hits = self._misses = 0

    def evict_unretained(self, keep):
        with self._lock:
            obsolete = [
                key
                for key, value in self._values.items()
                if not frozenset(program_keys(value)) <= keep
            ]
            for key in obsolete:
                del self._values[key]
            return len(obsolete)


def evict_unretained(keep):
    keep = frozenset(keep) | retained_program_keys()
    removed = sum(cache.evict_unretained(keep) for cache in tuple(_CACHES))
    for cache, mirrors, lock in _MAPPING_CACHES:
        with lock if lock is not None else nullcontext():
            obsolete = [
                key
                for key, value in cache.items()
                if not frozenset(program_keys(value)) <= keep
            ]
            for key in obsolete:
                del cache[key]
                for mirror in mirrors:
                    mirror.pop(key, None)
            removed += len(obsolete)
    return removed + evict_unretained_triton(keep)


def _check(result):
    error, *values = result
    if int(error):
        raise RuntimeError(f"CUDA call failed: {error}")
    return values[0] if len(values) == 1 else values


def stack_limit_bytes():
    """The per-thread local memory (stack) limit of the current CUDA device."""
    from cuda.bindings import runtime

    return int(_check(runtime.cudaDeviceGetLimit(runtime.cudaLimit.cudaLimitStackSize)))


def _local_memory_bytes(executable):
    """The largest static local memory footprint among an executable's loaded kernels."""
    from cuda.bindings import driver, runtime
    from triton.compiler.compiler import CompiledKernel

    attribute = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
    if isinstance(executable, CompiledKernel):
        if executable.function is None:
            return 0
        return int(
            _check(
                driver.cuFuncGetAttribute(
                    attribute, driver.CUfunction(executable.function)
                )
            )
        )
    if isinstance(executable, CompiledCuTeProgram):
        executable = executable._executable
    module = getattr(executable, "jit_module", None)
    if module is None:
        return 0
    device = driver.CUdevice(_check(runtime.cudaGetDevice()))
    kernels = [entry.kernel for entry in getattr(module, "cuda_modules", ())]
    for library in getattr(module, "cuda_library", ()):
        count = _check(runtime.cudaLibraryGetKernelCount(library))
        kernels.extend(_check(runtime.cudaLibraryEnumerateKernels(count, library)))
    return max(
        (
            int(
                _check(
                    driver.cuKernelGetAttribute(
                        attribute, driver.CUkernel(int(kernel)), device
                    )
                )
            )
            for kernel in kernels
        ),
        default=0,
    )


def reclaim_device_memory(keep, *, stack_limit):
    """Return the device memory that losing candidates leave behind after eviction.

    Collect residual Python reference cycles at the preparation boundary. CuTe
    executors keep their CUDA modules alive until their final owner releases them.
    The CUDA driver also grows the context's per-thread local memory (stack) to
    the largest static requirement of any kernel launched so far and never shrinks it on
    its own, so one losing candidate that spills registers keeps hundreds of
    MiB allocated. With `stack_limit`, the limit before the preparation, the
    stack is reset and set to the larger of that limit and the retained
    kernels' largest local size: the state a preparation that launches only
    the retained programs reaches. `stack_limit` is None on a host device,
    where only the collection runs.
    """
    gc.collect()
    if stack_limit is None:
        return
    from cuda.bindings import runtime

    limit = stack_limit
    for program in keep:
        executable = _RESIDENT_PROGRAMS.get(program)
        if executable is not None:
            limit = max(limit, _local_memory_bytes(executable))
    for value in (0, limit):
        _check(runtime.cudaDeviceSetLimit(runtime.cudaLimit.cudaLimitStackSize, value))
