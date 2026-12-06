# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for CuTe AOT signature normalization for the 4.9.0 restricted unpickler."""

from __future__ import annotations

import ast
import inspect
import io
import pickle
from pathlib import Path
from types import GenericAlias, SimpleNamespace, UnionType
from typing import Any, Optional, Tuple, Union

import pytest

from flashinfer.experimental.b12x._lib import compiler


class _Cutlass490RestrictedSignatureUnpickler(pickle.Unpickler):
    """Local mirror of cutlass.cute.export.export._RestrictedSignatureUnpickler in 4.9.0.

    Provenance: nvidia_cutlass_dsl_libs_core-4.9.0-py3-none-any.whl
    (sha256: 7aafb8bb71fe9181a2e8643440acf8ef69923e91867c4f875d80aff5433a6eca),
    cutlass/cute/export/export.py lines 98-143
    (sha256: 5d5c295a264d10814bd782b8d87ad8bfcd3b14906f10f3471951fe8ae01f7429).
    """

    _inspect_globals = {
        name: getattr(inspect, name)
        for name in ("Signature", "Parameter", "_ParameterKind", "_empty")
    }
    _builtin_globals = {
        "bool": bool,
        "float": float,
        "int": int,
        "list": list,
        "str": str,
        "tuple": tuple,
    }

    def __init__(
        self,
        file: io.BytesIO,
        *,
        extra_cutlass_types: dict[tuple[str, str], Any] | None = None,
        numeric_meta: type | None = None,
    ):
        super().__init__(file)
        self._extra_cutlass_types = extra_cutlass_types or {}
        self._numeric_meta = numeric_meta
        self._supported_elements = (
            bool,
            float,
            int,
            list,
            str,
            tuple,
            *self._extra_cutlass_types.values(),
        )

    def _restore_none_type(self, *arguments: object) -> type[None]:
        if len(arguments) != 1 or arguments[0] is not None:
            raise pickle.UnpicklingError("AOT signature only supports type(None)")
        return type(None)

    def _check_element(self, annotation: object, kind: str) -> object:
        if not any(annotation is item for item in self._supported_elements) and not (
            self._numeric_meta is not None
            and isinstance(annotation, self._numeric_meta)
        ):
            raise pickle.UnpicklingError(f"AOT signature has unsupported {kind} type")
        return annotation

    def _restore_subscript(self, container: object, arguments: object) -> Any:
        if container is Union:
            if type(arguments) is not tuple or len(arguments) != 2:
                raise pickle.UnpicklingError("AOT signature only supports Optional[T]")
            first, second = arguments
            if first is type(None):
                annotation = second
            elif second is type(None):
                annotation = first
            else:
                raise pickle.UnpicklingError("AOT signature only supports Optional[T]")
            return Optional[self._check_element(annotation, "Optional")]
        if container is Tuple:
            elements = arguments if type(arguments) is tuple else (arguments,)
            for element in elements:
                self._check_element(element, "Tuple")
            return Tuple[elements]
        raise pickle.UnpicklingError(
            "AOT signature only supports Optional[T] and Tuple[...]"
        )

    def find_class(self, module: str, name: str) -> Any:
        if module == "inspect" and name in self._inspect_globals:
            return self._inspect_globals[name]
        if module == "builtins" and name in self._builtin_globals:
            return self._builtin_globals[name]
        if module in {"builtins", "__builtin__"} and name == "type":
            return self._restore_none_type
        if module == "typing" and name == "Union":
            return Union
        if module == "typing" and name == "Tuple":
            return Tuple
        if module == "_operator" and name == "getitem":
            return self._restore_subscript
        if (module, name) in self._extra_cutlass_types:
            return self._extra_cutlass_types[(module, name)]
        raise pickle.UnpicklingError(
            f"AOT signature references unsupported global {module}.{name}"
        )


def _restricted_loads(
    signature_bytes: bytes,
    *,
    extra_cutlass_types: dict[tuple[str, str], Any] | None = None,
    numeric_meta: type | None = None,
) -> inspect.Signature:
    unpickler = _Cutlass490RestrictedSignatureUnpickler(
        io.BytesIO(signature_bytes),
        extra_cutlass_types=extra_cutlass_types,
        numeric_meta=numeric_meta,
    )
    signature = unpickler.load()
    assert isinstance(signature, inspect.Signature)
    return signature


def test_normalize_aot_signature_rewrites_pep604_and_pep585_for_cutlass_490():
    # Construct real PEP 604/585 annotation objects, matching the runtime
    # objects produced by cutlass.base_dsl.dsl inspect.signature(..., eval_str=True).
    sig = inspect.Signature(
        parameters=[
            inspect.Parameter(
                "pair",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=tuple[int, str],
            ),
            inspect.Parameter(
                "singleton",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=tuple[int],
            ),
            inspect.Parameter(
                "empty_tuple",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=tuple[()],
            ),
            inspect.Parameter(
                "plain",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=float,
            ),
            inspect.Parameter(
                "unannotated",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ),
            inspect.Parameter(
                "maybe_int",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None,
                annotation=int | None,
            ),
        ],
        return_annotation=None,
    )

    assert isinstance(sig.parameters["pair"].annotation, GenericAlias)

    # Raw PEP 585 GenericAlias always fails 4.9.0 restricted unpickling.
    with pytest.raises(pickle.UnpicklingError, match=r"types\.GenericAlias"):
        _restricted_loads(pickle.dumps(sig))

    union_only = inspect.Signature(
        parameters=[
            inspect.Parameter(
                "maybe_int",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None,
                annotation=int | None,
            )
        ]
    )
    if UnionType is not Union:
        # On Python < 3.14, PEP 604 `int | None` pickles via `_functools.reduce`.
        with pytest.raises(pickle.UnpicklingError, match=r"_functools\.reduce"):
            _restricted_loads(pickle.dumps(union_only))
    else:
        # On Python 3.14+, UnionType is Union and already pickles via _operator.getitem.
        assert _restricted_loads(pickle.dumps(union_only)) == union_only
        assert compiler._normalize_aot_signature(union_only) is union_only

    normalized = compiler._normalize_aot_signature(sig)
    assert normalized is not sig
    assert type(normalized.parameters["maybe_int"].annotation) is type(Optional[int])
    assert normalized.parameters["maybe_int"].annotation == Optional[int]
    assert type(normalized.parameters["pair"].annotation) is type(Tuple[int, str])
    assert normalized.parameters["pair"].annotation == Tuple[int, str]
    assert type(normalized.parameters["singleton"].annotation) is type(Tuple[int])
    assert normalized.parameters["singleton"].annotation == Tuple[int]
    assert type(normalized.parameters["empty_tuple"].annotation) is type(Tuple[()])
    assert normalized.parameters["empty_tuple"].annotation == Tuple[()]
    assert normalized.parameters["plain"].annotation is float
    assert normalized.parameters["unannotated"].annotation is inspect.Parameter.empty
    assert normalized.return_annotation is None

    # Normalized flat Optional/Tuple signature round-trips cleanly through 4.9.0.
    restored = _restricted_loads(pickle.dumps(normalized))
    assert restored == normalized

    # Already-normalized signatures take the zero-copy fast path.
    assert compiler._normalize_aot_signature(normalized) is normalized


@pytest.mark.parametrize(
    "annotation",
    [
        Optional[tuple[int, str]],
        tuple[int | None, bool],
        tuple[int, ...],
        int | str,
    ],
)
def test_unsupported_490_allowlist_shapes_still_fail_restricted_unpickling(annotation):
    # Spelling normalization cannot rescue shapes outside 4.9.0 allowlist
    # (nested Optional/Tuple, variadic Ellipsis tuples, non-Optional unions).
    sig = inspect.Signature(
        parameters=[
            inspect.Parameter(
                "x", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
            )
        ]
    )
    normalized = compiler._normalize_aot_signature(sig)
    with pytest.raises(pickle.UnpicklingError):
        _restricted_loads(pickle.dumps(normalized))


def test_normalize_aot_signature_return_annotation_and_empty_tuple():
    assert compiler._normalize_aot_annotation(Tuple[()]) is Tuple[()]
    sig_ret = inspect.Signature(return_annotation=int | None)
    norm_ret = compiler._normalize_aot_signature(sig_ret)
    assert type(norm_ret.return_annotation) is type(Optional[int])
    assert _restricted_loads(pickle.dumps(norm_ret)) == norm_ret


def test_normalize_aot_signature_with_real_cutlass_and_production_entrypoints():
    pytest.importorskip("cutlass")
    base_typing = pytest.importorskip("cutlass.base_dsl.typing")
    cute_typing = pytest.importorskip("cutlass.cute.typing")
    cuda = pytest.importorskip("cuda.bindings.driver")

    from flashinfer.experimental.b12x.comm.pcie._tp8_ro_fused_cute import (
        _TP8RoMix7168Launch,
        _TP8RoNorm3584Launch,
        _TP8RoResNorm7168Launch,
    )
    from flashinfer.experimental.b12x.moe.fused_moe._impl import (
        _DynamicMoELaunch,
        _DynamicMoEW4A8Launch,
    )

    extra_types: dict[tuple[str, str], Any] = {
        (cuda.__name__, "CUstream"): cuda.CUstream,
    }
    for name in ("Pointer", "Tensor", "SymBool", "SymInt"):
        value = getattr(cute_typing, name, None)
        if value is not None:
            extra_types[(cute_typing.__name__, name)] = value
    for name in dir(base_typing):
        value = getattr(base_typing, name)
        if isinstance(value, base_typing.NumericMeta):
            extra_types[(base_typing.__name__, name)] = value

    def _runtime_signature(cls) -> inspect.Signature:
        raw_fn = inspect.unwrap(cls.__call__)
        sig = inspect.signature(raw_fn, eval_str=True)
        params = [p for p in sig.parameters.values() if p.name != "self"]
        return sig.replace(parameters=params)

    # Verify real installed cutlass ExecutionArgs.signature and dump_to_object
    # contract (both 4.8.x and 4.9.0 pass self.execution_args.signature).
    jit_executor = pytest.importorskip("cutlass.base_dsl.jit_executor")
    probe_args = jit_executor.ExecutionArgs.__new__(jit_executor.ExecutionArgs)
    probe_sig = inspect.Signature()
    probe_args.signature = probe_sig
    assert probe_args.signature is probe_sig
    assert "self.execution_args.signature" in inspect.getsource(
        jit_executor.JitCompiledFunction.dump_to_object
    )

    # _DynamicMoEW4A8Launch.__call__ carries `cute.Pointer | None` annotations
    # (the exact HF#804 integration.tp_moe.dynamic failure on Python < 3.14).
    w4a8_sig = _runtime_signature(_DynamicMoEW4A8Launch)
    assert "trellis_lut_ptr" in w4a8_sig.parameters
    if UnionType is not Union:
        with pytest.raises(pickle.UnpicklingError, match=r"_functools\.reduce"):
            _restricted_loads(
                pickle.dumps(w4a8_sig),
                extra_cutlass_types=extra_types,
                numeric_meta=base_typing.NumericMeta,
            )
    else:
        assert (
            _restricted_loads(
                pickle.dumps(w4a8_sig),
                extra_cutlass_types=extra_types,
                numeric_meta=base_typing.NumericMeta,
            )
            == w4a8_sig
        )

    import cutlass.cute.export.export as cute_export

    real_unpickler = getattr(cute_export, "_RestrictedSignatureUnpickler", None)

    for launch_cls, expected_param in (
        (_DynamicMoELaunch, "stream"),
        (_DynamicMoEW4A8Launch, "trellis_lut_ptr"),
        (_TP8RoMix7168Launch, "stream"),
        (_TP8RoNorm3584Launch, "stream"),
        (_TP8RoResNorm7168Launch, "stream"),
    ):
        sig = _runtime_signature(launch_cls)
        assert expected_param in sig.parameters
        if launch_cls in (
            _TP8RoMix7168Launch,
            _TP8RoNorm3584Launch,
            _TP8RoResNorm7168Launch,
        ):
            assert sig.parameters["stream"].annotation is cuda.CUstream
        normalized = compiler._normalize_aot_signature(sig)
        payload = pickle.dumps(normalized)
        restored = _restricted_loads(
            payload,
            extra_cutlass_types=extra_types,
            numeric_meta=base_typing.NumericMeta,
        )
        assert restored == normalized
        if real_unpickler is not None:
            assert real_unpickler(io.BytesIO(payload)).load() == normalized


def test_dump_compiled_object_normalizes_and_restores_signature():
    original_sig = inspect.Signature(
        parameters=[
            inspect.Parameter(
                "pair",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=tuple[int, str],
            ),
            inspect.Parameter(
                "opt_ptr",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None,
                annotation=int | None,
            ),
        ]
    )
    seen_during_dump: list[inspect.Signature] = []

    class _FakeCompiled:
        def __init__(self, sig: inspect.Signature, *, fail: bool = False):
            self.execution_args = SimpleNamespace(signature=sig)
            self._fail = fail

        def dump_to_object(self, prefix: str) -> bytes:
            seen_during_dump.append(self.execution_args.signature)
            if self._fail:
                raise RuntimeError("dump failed")
            return pickle.dumps((prefix, self.execution_args.signature))

    ok = _FakeCompiled(original_sig)
    blob = compiler._dump_compiled_object(ok, "k_prefix")
    assert ok.execution_args.signature is original_sig
    assert len(seen_during_dump) == 1
    assert seen_during_dump[0] is not original_sig
    assert type(seen_during_dump[0].parameters["pair"].annotation) is type(
        Tuple[int, str]
    )
    assert type(seen_during_dump[0].parameters["opt_ptr"].annotation) is type(
        Optional[int]
    )
    prefix, dumped_sig = pickle.loads(blob)
    assert prefix == "k_prefix"
    assert _restricted_loads(pickle.dumps(dumped_sig)) == dumped_sig

    # Exception path must still restore original execution_args.signature.
    failing = _FakeCompiled(original_sig, fail=True)
    with pytest.raises(RuntimeError, match="dump failed"):
        compiler._dump_compiled_object(failing, "k_fail")
    assert failing.execution_args.signature is original_sig

    # Objects without execution_args pass straight through.
    bare = SimpleNamespace(dump_to_object=lambda prefix: f"raw:{prefix}".encode())
    assert compiler._dump_compiled_object(bare, "p") == b"raw:p"


def test_tp8_ro_fused_cute_streams_use_custream_not_object():
    path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/comm/pcie/_tp8_ro_fused_cute.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    stream_annotations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "__call__":
            for arg in node.args.args:
                if arg.arg == "stream":
                    stream_annotations.append(
                        None if arg.annotation is None else ast.unparse(arg.annotation)
                    )
    assert stream_annotations == ["cuda.CUstream", "cuda.CUstream", "cuda.CUstream"]
