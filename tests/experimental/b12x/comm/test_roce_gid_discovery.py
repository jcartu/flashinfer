"""CPU unit tests for RoCE v2 IPv4 GID and HCA discovery in b12x.comm.roce."""

from __future__ import annotations

import contextlib
import ipaddress
import types
from pathlib import Path
from typing import Mapping, Optional

import pytest
import torch

import b12x.comm.roce.roce_oneshot as roce_oneshot
from b12x.comm.roce.roce_oneshot import (
    DEFAULT_GID_INDEX,
    MAX_HCAS,
    RoceOneshotAllReduce,
    _resolve_hcas_and_gids,
    default_gid_index,
    discover_hcas,
    is_supported,
)

ZERO_GID = "0000:0000:0000:0000:0000:0000:0000:0000"
IPV6_LL_GID = "fe80:0000:0000:0000:0000:0000:0000:0001"
IPV6_ULA_GID = "fd00:0000:0000:0000:0000:0000:0000:0001"
IPV4_UNSPEC_GID = "0000:0000:0000:0000:0000:ffff:0000:0000"


def _ipv4_gid(addr: str, *, upper: bool = False) -> str:
    """Format an IPv4 address as a Linux sysfs IPv4-mapped GID string."""
    octets = ipaddress.IPv4Address(addr).packed
    hi = int.from_bytes(octets[:2], "big")
    lo = int.from_bytes(octets[2:], "big")
    gid = f"0000:0000:0000:0000:0000:ffff:{hi:04x}:{lo:04x}"
    return gid.upper() if upper else gid


def _write_device(
    root: Path,
    name: str,
    *,
    state: str = "4: ACTIVE",
    gids: Optional[Mapping[int | str, tuple[str, Optional[str]]]] = None,
    ndevs: Optional[Mapping[int, str]] = None,
) -> Path:
    """Populate a synthetic /sys/class/infiniband/<name> device tree."""
    port = root / name / "ports" / "1"
    (port / "gids").mkdir(parents=True, exist_ok=True)
    (port / "gid_attrs" / "types").mkdir(parents=True, exist_ok=True)
    (port / "gid_attrs" / "ndevs").mkdir(parents=True, exist_ok=True)
    (port / "state").write_text(f"{state}\n")
    for idx, (gid_text, gid_type) in (gids or {}).items():
        (port / "gids" / str(idx)).write_text(f"{gid_text}\n")
        if gid_type is not None:
            (port / "gid_attrs" / "types" / str(idx)).write_text(f"{gid_type}\n")
    for idx, ndev in (ndevs or {}).items():
        (port / "gid_attrs" / "ndevs" / str(idx)).write_text(f"{ndev}\n")
    return root / name


def _aligned_region(nbytes: int) -> torch.Tensor:
    """Allocate a contiguous 4096-byte aligned CPU uint8 tensor of ``nbytes``."""
    buf = torch.zeros(nbytes + 4096, dtype=torch.uint8)
    offset = (-buf.data_ptr()) % 4096
    return buf[offset : offset + nbytes]


def _stub_integrated_cuda(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: types.SimpleNamespace(is_integrated=True),
    )


def _stub_allreduce_cpu_runtime(monkeypatch) -> None:
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(
        RoceOneshotAllReduce, "_device_pointer", staticmethod(lambda ptr: ptr)
    )
    real_torch_zeros = torch.zeros

    def _cpu_zeros(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return real_torch_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", _cpu_zeros)


@pytest.fixture(autouse=True)
def _clean_roce_env(monkeypatch):
    for var in (
        "B12X_ROCE_HCA",
        "NCCL_IB_HCA",
        "B12X_ROCE_GID_INDEX",
        "NCCL_IB_GID_INDEX",
        "B12X_ROCE_SPIN_LIMIT",
        "B12X_ROCE_LANES",
        "B12X_ROCE_RELAY",
    ):
        monkeypatch.delenv(var, raising=False)


def test_prefers_default_index_3_when_rocev2_ipv4_present(tmp_path, monkeypatch):
    """Index 3 wins over lower or higher RoCE v2 IPv4 entries."""
    _write_device(
        tmp_path,
        "rocep1s0f0",
        gids={
            0: (IPV6_LL_GID, "IB/RoCE v1"),
            1: (_ipv4_gid("10.10.0.1"), "RoCE v2"),
            2: (_ipv4_gid("192.168.42.10"), "IB/RoCE v1"),
            3: (_ipv4_gid("192.168.42.10"), "RoCE v2"),
            5: (_ipv4_gid("10.20.0.1"), "RoCE v2"),
        },
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    assert discover_hcas() == ("rocep1s0f0",)
    assert default_gid_index() == 3
    assert _resolve_hcas_and_gids() == (("rocep1s0f0",), (3,))


def test_selects_rocev2_ipv4_when_index_3_is_empty(tmp_path, monkeypatch):
    """When index 3 is all-zero, discovery finds the lowest RoCE v2 IPv4 index."""
    _write_device(
        tmp_path,
        "rocep1s0f0",
        gids={
            0: (IPV6_LL_GID, "IB/RoCE v1"),
            1: (IPV6_LL_GID, "RoCE v2"),
            3: (ZERO_GID, "RoCE v2"),
            4: (_ipv4_gid("169.254.1.10"), "IB/RoCE v1"),
            5: (_ipv4_gid("169.254.1.10"), "RoCE v2"),
        },
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)
    _stub_integrated_cuda(monkeypatch)

    assert discover_hcas() == ("rocep1s0f0",)
    assert default_gid_index() == 5
    assert is_supported() is True
    assert _resolve_hcas_and_gids() == (("rocep1s0f0",), (5,))


def test_skips_ipv6_at_index_3_and_rocev1_at_index_4(tmp_path, monkeypatch):
    """Reproduces the DGX Spark table where index 3 is IPv6 RoCE v2 and index 5 is IPv4 RoCE v2."""
    for dev in ("roceP2p1s0f0", "rocep1s0f0"):
        _write_device(
            tmp_path,
            dev,
            gids={
                0: (IPV6_LL_GID, "IB/RoCE v1"),
                1: (IPV6_LL_GID, "RoCE v2"),
                2: (IPV6_ULA_GID, "IB/RoCE v1"),
                3: (IPV6_ULA_GID, "RoCE v2"),
                4: (_ipv4_gid("192.168.100.1"), "IB/RoCE v1"),
                5: (_ipv4_gid("192.168.100.1"), "RoCE v2"),
                6: (_ipv4_gid("192.168.100.2"), "RoCE v2"),
            },
        )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    assert discover_hcas() == ("roceP2p1s0f0", "rocep1s0f0")
    assert default_gid_index() == 5
    assert _resolve_hcas_and_gids() == (("roceP2p1s0f0", "rocep1s0f0"), (5, 5))


def test_heterogeneous_per_hca_gids_and_active_filtering(tmp_path, monkeypatch):
    """Each active HCA picks its own RoCE v2 IPv4 index while DOWN and IPv6-only HCAs are skipped."""
    _write_device(
        tmp_path,
        "roce0_down",
        state="1: DOWN",
        gids={3: (_ipv4_gid("10.0.0.1"), "RoCE v2")},
    )
    _write_device(
        tmp_path,
        "roce1_ipv6_only",
        gids={
            0: (IPV6_LL_GID, "IB/RoCE v1"),
            3: (IPV6_LL_GID, "RoCE v2"),
        },
    )
    _write_device(
        tmp_path,
        "roce2_gid5",
        gids={
            3: (IPV6_LL_GID, "RoCE v2"),
            5: (_ipv4_gid("10.10.0.1"), "RoCE v2"),
        },
    )
    _write_device(
        tmp_path,
        "roce3_gid6",
        gids={
            3: (ZERO_GID, None),
            6: (_ipv4_gid("10.10.1.1", upper=True), "roce v2"),
        },
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    assert discover_hcas() == ("roce2_gid5", "roce3_gid6")
    assert default_gid_index() == 5
    assert _resolve_hcas_and_gids() == (("roce2_gid5", "roce3_gid6"), (5, 6))


def test_active_defer_port_does_not_suppress_active_ipv6_fallback(
    tmp_path, monkeypatch
):
    """Only exact ACTIVE ports qualify, matching IBV_PORT_ACTIVE in _roce_proxy.c."""
    _write_device(
        tmp_path,
        "roce0_defer",
        state="5: ACTIVE_DEFER",
        gids={5: (_ipv4_gid("10.10.0.1"), "RoCE v2")},
    )
    _write_device(
        tmp_path,
        "roce1_active_v6",
        state="4: ACTIVE",
        gids={3: (IPV6_LL_GID, "RoCE v2")},
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    assert discover_hcas() == ("roce1_active_v6",)
    assert default_gid_index() == DEFAULT_GID_INDEX
    assert _resolve_hcas_and_gids() == (("roce1_active_v6",), (DEFAULT_GID_INDEX,))


def test_scans_boundary_255_and_ignores_256_and_malformed_entries(
    tmp_path, monkeypatch
):
    """GID index 255 is accepted; index 256, unspecified IPv4, and non-canonical names are skipped."""
    _write_device(
        tmp_path,
        "roce0_only_256",
        gids={
            2: (IPV4_UNSPEC_GID, "RoCE v2"),
            3: (ZERO_GID, "RoCE v2"),
            "05": (_ipv4_gid("10.0.0.5"), "RoCE v2"),
            "bad": (_ipv4_gid("10.0.0.6"), "RoCE v2"),
            256: (_ipv4_gid("10.0.0.254"), "RoCE v2"),
        },
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)
    assert discover_hcas() == ()

    _write_device(
        tmp_path,
        "roce1_at_255",
        gids={
            3: (ZERO_GID, "RoCE v2"),
            255: (_ipv4_gid("10.0.0.255"), "ROCE V2"),
        },
    )
    assert _resolve_hcas_and_gids() == (("roce1_at_255",), (255,))
    assert default_gid_index() == 255


def test_cap_at_max_hcas_after_filtering_non_ipv4_devices(tmp_path, monkeypatch):
    """At most MAX_HCAS active RoCE v2 IPv4 devices are returned in sorted name order."""
    _write_device(
        tmp_path,
        "a_ipv6_only",
        gids={3: (IPV6_LL_GID, "RoCE v2")},
    )
    for i in range(6):
        _write_device(
            tmp_path,
            f"roce_{i}",
            gids={5: (_ipv4_gid(f"10.0.{i}.1"), "RoCE v2")},
        )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    names, gids = _resolve_hcas_and_gids()
    assert len(names) == MAX_HCAS
    assert names == ("roce_0", "roce_1", "roce_2", "roce_3")
    assert gids == (5, 5, 5, 5)


def test_ipv6_only_fabric_falls_back_to_default_index_3_and_rejects_malformed(
    tmp_path, monkeypatch
):
    """IPv6-only fallback accepts valid non-zero IPv6 at index 3 and rejects malformed/0.0.0.0 entries."""
    _write_device(
        tmp_path,
        "roce0_malformed",
        gids={3: ("not-a-gid", "RoCE v2")},
    )
    _write_device(
        tmp_path,
        "roce1_unspec_v4",
        gids={3: (IPV4_UNSPEC_GID, "RoCE v2")},
    )
    _write_device(
        tmp_path,
        "roce2_valid_v6",
        gids={3: (IPV6_LL_GID, "RoCE v2")},
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    assert discover_hcas() == ("roce2_valid_v6",)
    assert default_gid_index() == DEFAULT_GID_INDEX
    assert _resolve_hcas_and_gids() == (("roce2_valid_v6",), (DEFAULT_GID_INDEX,))


def test_missing_or_empty_sysfs_returns_empty_and_default_3(tmp_path, monkeypatch):
    """Non-RDMA hosts return empty HCA discovery and fallback default GID index 3."""
    missing = tmp_path / "does_not_exist"
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", missing)

    assert discover_hcas() == ()
    assert default_gid_index() == DEFAULT_GID_INDEX
    with pytest.raises(RuntimeError, match="no active RDMA device"):
        _resolve_hcas_and_gids()


def test_explicit_env_and_argument_overrides_precedence(tmp_path, monkeypatch):
    """Explicit gid_indices > gid_index > B12X_ROCE_GID_INDEX > NCCL_IB_GID_INDEX > auto-scan."""
    _write_device(
        tmp_path,
        "roce0",
        gids={
            0: (IPV6_LL_GID, "IB/RoCE v1"),
            3: (IPV6_ULA_GID, "RoCE v2"),
            7: (IPV6_ULA_GID, "RoCE v2"),
        },
    )
    _write_device(
        tmp_path,
        "roce1",
        gids={
            5: (_ipv4_gid("10.2.0.1"), "RoCE v2"),
            7: (IPV6_ULA_GID, "RoCE v2"),
        },
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    # Blank env values are treated as unset.
    monkeypatch.setenv("B12X_ROCE_GID_INDEX", "   ")
    monkeypatch.setenv("NCCL_IB_GID_INDEX", "7")
    assert default_gid_index() == 7
    assert discover_hcas() == ("roce0", "roce1")
    assert _resolve_hcas_and_gids() == (("roce0", "roce1"), (7, 7))

    # B12X_ROCE_GID_INDEX overrides NCCL_IB_GID_INDEX, including index 0.
    monkeypatch.setenv("B12X_ROCE_GID_INDEX", "0")
    assert default_gid_index() == 0
    assert discover_hcas() == ("roce0",)
    assert _resolve_hcas_and_gids() == (("roce0",), (0,))

    # Explicit gid_index argument overrides env vars.
    assert discover_hcas(gid_index=5) == ("roce1",)
    assert _resolve_hcas_and_gids(gid_index=5) == (("roce1",), (5,))

    # Explicit gid_indices overrides conflicting scalar gid_index AND env vars (even invalid env).
    monkeypatch.setenv("B12X_ROCE_GID_INDEX", "999")
    assert _resolve_hcas_and_gids(gid_index=7, gid_indices=(5,)) == (("roce1",), (5,))
    assert _resolve_hcas_and_gids(gid_index=-1, gid_indices=(5,)) == (("roce1",), (5,))

    # Explicit hca_names + gid_indices uses caller values verbatim.
    assert _resolve_hcas_and_gids(
        hca_names=("custom0", "custom1"), gid_indices=(9, 11)
    ) == (("custom0", "custom1"), (9, 11))


def test_gid_indices_without_hca_names_honors_vector_and_validates_alignment(
    tmp_path, monkeypatch
):
    """Explicit gid_indices without hca_names aligns devices positionally and rejects mismatches."""
    # Case 1: Scalar gid_index=7 and vector gid_indices=(7,) discover the same IPv6-only HCA.
    root1 = tmp_path / "c1"
    _write_device(root1, "hca0", gids={7: (IPV6_ULA_GID, "RoCE v2")})
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", root1)
    assert _resolve_hcas_and_gids(gid_index=7) == (("hca0",), (7,))
    assert _resolve_hcas_and_gids(gid_indices=(7,)) == (("hca0",), (7,))

    # Case 2: hca0={3,7}, hca1={8} -> gid_indices=(7, 8) succeeds even though auto-scan only sees hca0.
    root2 = tmp_path / "c2"
    _write_device(
        root2,
        "hca0",
        gids={3: (IPV6_LL_GID, "RoCE v2"), 7: (IPV6_ULA_GID, "RoCE v2")},
    )
    _write_device(root2, "hca1", gids={8: (IPV6_ULA_GID, "RoCE v2")})
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", root2)
    assert _resolve_hcas_and_gids(gid_indices=(7, 8)) == (("hca0", "hca1"), (7, 8))

    # Case 3: Mixed fabric with unrelated IPv4 HCA does not preempt explicit (7, 8).
    root3 = tmp_path / "c3"
    _write_device(root3, "hca0", gids={7: (IPV6_ULA_GID, "RoCE v2")})
    _write_device(root3, "hca1", gids={8: (IPV6_ULA_GID, "RoCE v2")})
    _write_device(root3, "hca2", gids={5: (_ipv4_gid("10.0.0.1"), "RoCE v2")})
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", root3)
    assert _resolve_hcas_and_gids(gid_indices=(7, 8)) == (("hca0", "hca1"), (7, 8))
    assert _resolve_hcas_and_gids(gid_indices=(7, 8, 5)) == (
        ("hca0", "hca1", "hca2"),
        (7, 8, 5),
    )

    # Case 4: Misaligned positional order hca0={8}, hca1={7} fails loudly instead of returning unpopulated pairs.
    root4 = tmp_path / "c4"
    _write_device(root4, "hca0", gids={8: (IPV6_ULA_GID, "RoCE v2")})
    _write_device(root4, "hca1", gids={7: (IPV6_ULA_GID, "RoCE v2")})
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", root4)
    with pytest.raises(ValueError, match="do not have populated GIDs"):
        _resolve_hcas_and_gids(gid_indices=(7, 8))

    # Case 5: Mixed IPv4/IPv6 host where IPv4 auto-discovered HCAs lack requested (7, 8) fails loudly.
    root5 = tmp_path / "c5"
    _write_device(root5, "hcaA", gids={3: (_ipv4_gid("10.0.0.1"), "RoCE v2")})
    _write_device(root5, "hcaB", gids={5: (_ipv4_gid("10.0.0.2"), "RoCE v2")})
    _write_device(
        root5,
        "hcaC",
        gids={7: (IPV6_ULA_GID, "RoCE v2"), 8: (IPV6_ULA_GID, "RoCE v2")},
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", root5)
    with pytest.raises(ValueError, match="gid_indices has 2 entries for 1 HCAs"):
        _resolve_hcas_and_gids(gid_indices=(7, 8))
    with pytest.raises(ValueError, match="do not have populated GIDs"):
        _resolve_hcas_and_gids(gid_indices=(5, 3))


def test_nccl_auto_sentinels_and_is_supported_on_invalid_env(tmp_path, monkeypatch):
    """NCCL_IB_GID_INDEX=-1 and AUTO trigger auto-scan; invalid env makes is_supported() return False."""
    _write_device(
        tmp_path,
        "rocep1s0f0",
        gids={
            3: (IPV6_LL_GID, "RoCE v2"),
            5: (_ipv4_gid("192.168.50.10"), "RoCE v2"),
        },
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)
    _stub_integrated_cuda(monkeypatch)

    for sentinel in ("-1", "AUTO", "auto", " Auto "):
        monkeypatch.setenv("NCCL_IB_GID_INDEX", sentinel)
        assert default_gid_index() == 5
        assert discover_hcas() == ("rocep1s0f0",)
        assert is_supported() is True
        assert _resolve_hcas_and_gids() == (("rocep1s0f0",), (5,))

    # B12X_ROCE_GID_INDEX stays strict on -1.
    monkeypatch.setenv("B12X_ROCE_GID_INDEX", "-1")
    with pytest.raises(ValueError, match="B12X_ROCE_GID_INDEX"):
        default_gid_index()
    assert is_supported() is False
    monkeypatch.delenv("B12X_ROCE_GID_INDEX")

    # Out-of-range NCCL_IB_GID_INDEX raises in discovery, but is_supported() returns False.
    monkeypatch.setenv("NCCL_IB_GID_INDEX", "300")
    with pytest.raises(ValueError, match="NCCL_IB_GID_INDEX"):
        discover_hcas()
    assert is_supported() is False


def test_explicit_hca_env_validates_gid_and_scans_per_hca(tmp_path, monkeypatch):
    """Explicit HCA env validates GID overrides, scans per HCA when unset, and aligns default_gid_index."""
    _write_device(
        tmp_path,
        "mlx5_0",
        gids={3: (_ipv4_gid("10.0.0.1"), "RoCE v2")},
    )
    _write_device(
        tmp_path,
        "roce0",
        gids={5: (_ipv4_gid("10.1.0.1"), "RoCE v2")},
    )
    _write_device(
        tmp_path,
        "roce1",
        gids={6: (_ipv4_gid("10.2.0.1"), "RoCE v2")},
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)
    _stub_integrated_cuda(monkeypatch)

    monkeypatch.setenv("NCCL_IB_HCA", "mlx5_0")
    monkeypatch.setenv("B12X_ROCE_HCA", "roce0,roce1")
    assert discover_hcas() == ("roce0", "roce1")
    assert default_gid_index() == 5
    assert _resolve_hcas_and_gids() == (("roce0", "roce1"), (5, 6))

    # Even with explicit B12X_ROCE_HCA, discover_hcas validates explicit gid_index and GID env.
    with pytest.raises(ValueError, match="0..255"):
        discover_hcas(gid_index=256)
    monkeypatch.setenv("B12X_ROCE_GID_INDEX", "256")
    with pytest.raises(ValueError, match="B12X_ROCE_GID_INDEX"):
        discover_hcas()
    assert is_supported() is False
    monkeypatch.delenv("B12X_ROCE_GID_INDEX")

    # When first explicit HCA has no RoCE v2 IPv4 GID, default_gid_index() matches runtime.gid_index (3).
    monkeypatch.setenv("B12X_ROCE_HCA", "missing_hca,roce1")
    assert default_gid_index() == DEFAULT_GID_INDEX
    assert _resolve_hcas_and_gids() == (
        ("missing_hca", "roce1"),
        (DEFAULT_GID_INDEX, 6),
    )


def test_validation_rejects_invalid_gids_and_hca_names(tmp_path, monkeypatch):
    """Out-of-range, wrapping, float, bool, non-int env, bad hca_names, and mismatched lengths fail loudly."""
    _write_device(
        tmp_path,
        "roce0",
        gids={
            0: (_ipv4_gid("10.1.0.1"), "RoCE v2"),
            255: (_ipv4_gid("10.1.0.2"), "RoCE v2"),
        },
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)

    assert _resolve_hcas_and_gids(hca_names=("roce0",), gid_index=0) == (
        ("roce0",),
        (0,),
    )
    assert _resolve_hcas_and_gids(hca_names=("roce0",), gid_index=255) == (
        ("roce0",),
        (255,),
    )

    for bad_type in (True, False, 5.9, "5"):
        with pytest.raises(TypeError):
            discover_hcas(gid_index=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _resolve_hcas_and_gids(hca_names=("roce0",), gid_index=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _resolve_hcas_and_gids(hca_names=("roce0",), gid_indices=(bad_type,))  # type: ignore[arg-type]

    for bad_range in (-1, 256, 4294967301):
        with pytest.raises(ValueError, match="0..255"):
            discover_hcas(gid_index=bad_range)
        with pytest.raises(ValueError, match="0..255"):
            _resolve_hcas_and_gids(hca_names=("roce0",), gid_index=bad_range)
        with pytest.raises(ValueError, match="0..255"):
            _resolve_hcas_and_gids(hca_names=("roce0",), gid_indices=(bad_range,))
        monkeypatch.setenv("B12X_ROCE_GID_INDEX", str(bad_range))
        with pytest.raises(ValueError, match="B12X_ROCE_GID_INDEX"):
            default_gid_index()
        monkeypatch.delenv("B12X_ROCE_GID_INDEX")

    for bad_env in ("abc", "5_0", "+5"):
        monkeypatch.setenv("NCCL_IB_GID_INDEX", bad_env)
        with pytest.raises(ValueError, match="NCCL_IB_GID_INDEX"):
            default_gid_index()
    monkeypatch.setenv("NCCL_IB_GID_INDEX", "-2")
    with pytest.raises(ValueError, match="NCCL_IB_GID_INDEX"):
        default_gid_index()
    monkeypatch.delenv("NCCL_IB_GID_INDEX")

    with pytest.raises(TypeError, match="sequence of ints"):
        _resolve_hcas_and_gids(hca_names=("roce0",), gid_indices="5")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sequence of device names"):
        _resolve_hcas_and_gids(hca_names="roce0")  # type: ignore[arg-type]
    for bad_hca in ("../etc", "/etc/passwd", "a/b", "..", "", "roce\x000"):
        with pytest.raises(ValueError, match="invalid RDMA device name"):
            _resolve_hcas_and_gids(hca_names=(bad_hca,))
    with pytest.raises(ValueError, match="gid_indices has 2 entries for 1 HCAs"):
        _resolve_hcas_and_gids(hca_names=("roce0",), gid_indices=(5, 6))


def test_allreduce_init_exchanges_rank_local_gid_error_collectively(
    tmp_path, monkeypatch
):
    """A rank-local invalid GID fails through the collective exchange instead of stranding peers."""
    _write_device(
        tmp_path,
        "roce0",
        gids={5: (_ipv4_gid("192.168.42.10"), "RoCE v2")},
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)
    _stub_allreduce_cpu_runtime(monkeypatch)

    exchanged: list[object] = []

    def _fake_exchange(local, group):
        exchanged.append(local)
        # Peer rank 1 was healthy (error=None); rank 0 reports its validation failure.
        return [local, (None, b"blob-rank1", local[2], ())]

    monkeypatch.setattr(roce_oneshot, "_exchange", _fake_exchange)

    with pytest.raises(
        RuntimeError,
        match=r"RoCE all-reduce setup failed: rank 0: gid_index must be in 0\.\.255, got 256",
    ):
        RoceOneshotAllReduce(
            exchange_group=object(),
            device=torch.device("cuda", 0),
            max_size=4096,
            max_gather_bytes=4096,
            hca_names=("roce0",),
            gid_index=256,
            region_allocator=_aligned_region,
        )
    assert len(exchanged) == 1
    assert exchanged[0][0] == "gid_index must be in 0..255, got 256"


def test_allreduce_init_wires_auto_discovered_per_hca_gids_to_proxy_and_routes(
    tmp_path, monkeypatch
):
    """RoceOneshotAllReduce.__init__ passes auto-discovered per-HCA GIDs to Proxy and local_endpoints."""
    _write_device(
        tmp_path,
        "roceP2p1s0f0",
        gids={
            3: (IPV6_LL_GID, "RoCE v2"),
            4: (_ipv4_gid("192.168.42.10"), "IB/RoCE v1"),
            5: (_ipv4_gid("192.168.42.10"), "RoCE v2"),
        },
        ndevs={5: "enp2s0f0"},
    )
    _write_device(
        tmp_path,
        "rocep1s0f0",
        gids={
            3: (ZERO_GID, None),
            6: (_ipv4_gid("192.168.43.10"), "RoCE v2"),
        },
        ndevs={6: "enp1s0f0"},
    )
    monkeypatch.setattr(roce_oneshot, "_INFINIBAND_ROOT", tmp_path)
    _stub_allreduce_cpu_runtime(monkeypatch)

    import b12x.comm.roce._routes as routes_mod

    monkeypatch.setattr(routes_mod, "_netmask", lambda ifname: "255.255.255.0")

    captured: dict[str, object] = {}

    class _FakeProxy:
        traffic_class = 0

        def __init__(self, **kwargs):
            captured["proxy_hca_names"] = kwargs["hca_names"]
            captured["proxy_gid_index"] = kwargs["gid_index"]
            self.hca_names = kwargs["hca_names"]
            self.gid_indices = kwargs["gid_index"]

        def local_blob(self) -> bytes:
            return b"blob-rank0"

        def connect(self, blobs, routes) -> None:
            captured["routes"] = routes

        def set_relay(self, plan) -> None:
            captured["relay_plan"] = plan

        def start(self) -> None:
            captured["started"] = True

        def close(self) -> None:
            captured["closed"] = True

    monkeypatch.setattr(roce_oneshot, "Proxy", _FakeProxy)
    monkeypatch.setattr(
        roce_oneshot,
        "_load_proxy_library",
        lambda: types.SimpleNamespace(roce_abi_version=lambda: 1),
    )

    real_local_endpoints = routes_mod.local_endpoints

    def _spy_local_endpoints(names, gid_index, root=Path("/sys/class/infiniband")):
        captured["endpoints_args"] = (tuple(names), tuple(gid_index), root)
        eps = real_local_endpoints(names, gid_index, root=root, lldp=lambda ifnames: {})
        captured["endpoints"] = eps
        return eps

    monkeypatch.setattr(roce_oneshot, "local_endpoints", _spy_local_endpoints)

    peer_endpoints = (
        routes_mod.Endpoint(
            "roceP2p1s0f0", ipaddress.IPv4Interface("192.168.42.11/24")
        ),
        routes_mod.Endpoint("rocep1s0f0", ipaddress.IPv4Interface("192.168.43.11/24")),
    )
    exchange_calls = 0

    def _fake_exchange(local, group):
        nonlocal exchange_calls
        exchange_calls += 1
        if exchange_calls == 1:
            return [local, (None, b"blob-rank1", local[2], peer_endpoints)]
        return [local, None]

    monkeypatch.setattr(roce_oneshot, "_exchange", _fake_exchange)

    runtime = RoceOneshotAllReduce(
        exchange_group=object(),
        device=torch.device("cuda", 0),
        max_size=4096,
        max_gather_bytes=4096,
        region_allocator=_aligned_region,
    )
    try:
        assert runtime.hca_names == ("roceP2p1s0f0", "rocep1s0f0")
        assert runtime.gid_indices == (5, 6)
        assert runtime.gid_index == 5
        assert captured["proxy_hca_names"] == ("roceP2p1s0f0", "rocep1s0f0")
        assert captured["proxy_gid_index"] == (5, 6)
        assert captured["endpoints_args"] == (
            ("roceP2p1s0f0", "rocep1s0f0"),
            (5, 6),
            tmp_path,
        )
        eps = captured["endpoints"]
        assert str(eps[0].ipv4) == "192.168.42.10/24"
        assert str(eps[1].ipv4) == "192.168.43.10/24"
        assert captured["started"] is True
    finally:
        runtime.close()
