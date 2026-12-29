#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Standalone regression tests for VPMN GL.OCB_REMAP detection, contract rejection, and SH/NN/TP sanitization."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.nab_tool import (
    EXPECTED_HW_TARGET,
    OCB_REMAP_BOILERPLATE,
    SH_PIPE_PREAMBLE,
    VPMN_MAGIC,
    parse_nab,
    parse_vpmn_info,
    sanitize_vpmn_ocb_remap,
    validate_replacement_contract,
)


def _pack_tensor_entry(name: str, dims: list[int], scale: float, zp: int) -> bytes:
    buf = bytearray(0x74)
    struct.pack_into("<I", buf, 0, len(dims))
    padded = dims + [0] * (6 - len(dims))
    struct.pack_into("<6I", buf, 4, *padded)
    struct.pack_into("<IIIi", buf, 28, 2, 0, 2, 0)  # UINT8, AFFINE_ASYMM
    struct.pack_into("<fi", buf, 44, scale, zp)
    nm = name.encode("ascii")[:63]
    buf[0x34 : 0x34 + len(nm)] = nm
    return bytes(buf)


def _build_synthetic_poisoned_vpmn() -> bytes:
    """Construct a minimal valid VPMN v1.15 buffer with INIT_STATES + poisoned NN, TP, and SH ops."""
    in_tbl = _pack_tensor_entry("input[0]", [16, 16, 3, 1], 1.0 / 255.0, 0)
    out_tbl = _pack_tensor_entry("out[0]", [8, 8, 4, 1], 0.01, 0)

    # buf[0] INIT_STATES (legitimate OCB_REMAP with driver relocations)
    buf0 = struct.pack(
        "<10I",
        0x0801028A, 0x00000011,
        0x08010E13, 0x00000002,
        0x08010E4E, 0x00000000,
        0x08010E4F, 0x00000000,
        0x08010E50, 0x000FFF00,
    )
    # buf[1] NN op (otype=2): 24B OCB_REMAP + NN body with cmd_word 0x08010428 at offset 24+16
    buf1 = OCB_REMAP_BOILERPLATE + struct.pack(
        "<6I", 0x08010E4C, 0x07902040, 0x08010E54, 0x00000000, 0x08010428, 0x00000001
    )
    # buf[2] TP op (otype=3): 24B OCB_REMAP + TP body with cmd_word 0x0801042E at offset 24+24
    buf2 = OCB_REMAP_BOILERPLATE + struct.pack(
        "<8I",
        0x08010E53, 0x00000000,
        0x08010E4C, 0x07000000,
        0x08010E54, 0x00000008,
        0x0801042E, 0x00000001,
    )
    # buf[3] SH op (otype=1): 24B SH_PIPE_PREAMBLE + 24B OCB_REMAP + SH body with 0x0804D800 and 0x0801040A
    buf3 = SH_PIPE_PREAMBLE + OCB_REMAP_BOILERPLATE + struct.pack(
        "<8I",
        0x0804D800, 0x000A1400,
        0x00000003, 0x00010003,
        0x0801040A, 0x00000001,
        0x00000000, 0x00000000,
    )

    buffers = [buf0, buf1, buf2, buf3]
    dtab = bytearray()
    data_blob = bytearray()
    for b in buffers:
        dtab += struct.pack("<2I", len(data_blob), len(b))
        data_blob += b

    # Patch table (s1c0): 28 bytes each (<7I)
    # op[0]: 0 patches (omitted for minimal test)
    # op[1] NN: pt=0, doff = 24 + 20 (immediately after 0x08010428)
    # op[2] TP: pt=0, doff = 24 + 28 (immediately after 0x0801042E)
    # op[3] SH: 2 patches: pt=0 doff = 48 + 4 (after 0x0804D800), pt=0 doff = 48 + 20 (after 0x0801040A)
    patches = [
        struct.pack("<7I", 0, 24 + 20, 0, 0, 0, 0, 0),
        struct.pack("<7I", 0, 24 + 28, 0, 0, 0, 0, 0),
        struct.pack("<7I", 0, 48 + 4, 0, 0, 0, 0, 0),
        struct.pack("<7I", 0, 48 + 20, 0, 0, 0, 0, 0),
    ]
    s1c0 = b"".join(patches)

    # Op table (s190): 24 bytes each (<6I): otype, sub_idx, lyr, d_idx, p_start, p_cnt
    ops = [
        struct.pack("<6I", 65535, 0, 0, 0, 0, 0),
        struct.pack("<6I", 2, 0, 1, 1, 0, 1),
        struct.pack("<6I", 3, 0, 2, 2, 1, 1),
        struct.pack("<6I", 1, 0, 3, 3, 2, 2),
    ]
    s190 = b"".join(ops)

    hdr = bytearray(0x200)
    hdr[0:4] = VPMN_MAGIC
    struct.pack_into("<II", hdr, 4, 0x0001000F, EXPECTED_HW_TARGET)
    hdr[12 : 12 + 9] = b"synth_ocb"
    struct.pack_into("<4I", hdr, 0x4C, 3, len(ops), 1, 1)
    hdr[0x64] = 1  # core_count
    struct.pack_into("<3I", hdr, 0x15C, 0, 0x40, 0)
    struct.pack_into("<4I", hdr, 0x168, 0, 0xFFF00, 0, 0x200000)

    body = bytearray()

    def _append_sec(blob: bytes) -> tuple[int, int]:
        off = len(hdr) + len(body)
        body.extend(blob)
        return off, len(blob)

    in_off, in_sz = _append_sec(in_tbl)
    out_off, out_sz = _append_sec(out_tbl)
    s190_off, s190_sz = _append_sec(s190)
    dtab_off, dtab_sz = _append_sec(bytes(dtab))
    s1c0_off, s1c0_sz = _append_sec(s1c0)
    data_off, data_sz = _append_sec(bytes(data_blob))

    struct.pack_into("<4I", hdr, 0x178, in_off, in_sz, out_off, out_sz)
    struct.pack_into("<2I", hdr, 0x190, s190_off, s190_sz)
    struct.pack_into("<2I", hdr, 0x198, dtab_off, dtab_sz)
    struct.pack_into("<2I", hdr, 0x1A0, data_off, data_sz)
    struct.pack_into("<2I", hdr, 0x1C0, s1c0_off, s1c0_sz)

    return bytes(hdr) + bytes(body)


def test_synthetic_ocb_remap_detect_reject_and_sanitize() -> None:
    poisoned = _build_synthetic_poisoned_vpmn()
    p_info = parse_vpmn_info(poisoned)
    assert p_info["ocb_remap_op_clobbers"] == 3, f"Expected 3 clobbers, got {p_info['ocb_remap_op_clobbers']}"

    # Strict contract must reject poisoned candidate
    stock_ref = dict(p_info)
    stock_ref["ocb_remap_op_clobbers"] = 0
    rejected = False
    try:
        validate_replacement_contract(7, stock_ref, p_info)
    except ValueError as exc:
        assert "GL.OCB_REMAP" in str(exc)
        rejected = True
    assert rejected, "validate_replacement_contract failed to reject GL.OCB_REMAP clobbers"

    # Sanitize strips all 3 command buffers (NN, TP, SH) and shifts all 4 PATCH_TYPE_COMMAND offsets
    clean, stats = sanitize_vpmn_ocb_remap(poisoned)
    assert len(clean) == len(poisoned)
    assert stats == {"stripped_cmd_buffers": 3, "shifted_cmd_patches": 4, "already_clean": False}

    c_info = parse_vpmn_info(clean)
    assert c_info["ocb_remap_op_clobbers"] == 0
    assert c_info["first_ocb_remap_clobber"] is None
    validate_replacement_contract(7, stock_ref, c_info)

    # Verify buf[0] INIT_STATES remained untouched
    dtab_off, _ = struct.unpack_from("<2I", clean, 0x198)
    data_off, _ = struct.unpack_from("<2I", clean, 0x1A0)
    roff0, sz0 = struct.unpack_from("<2I", clean, dtab_off)
    assert clean[data_off + roff0 : data_off + roff0 + sz0] == poisoned[data_off + roff0 : data_off + roff0 + sz0]

    # Verify SH_PIPE_PREAMBLE remained at start of buf[3] and trailing 24B are zero-filled
    roff3, sz3 = struct.unpack_from("<2I", clean, dtab_off + 3 * 8)
    orig_roff3, orig_sz3 = struct.unpack_from("<2I", poisoned, dtab_off + 3 * 8)
    assert roff3 == orig_roff3 and sz3 == orig_sz3 - 24
    assert clean[data_off + roff3 : data_off + roff3 + 24] == SH_PIPE_PREAMBLE
    assert clean[data_off + roff3 + sz3 : data_off + orig_roff3 + orig_sz3] == b"\x00" * 24

    # Idempotency check
    clean2, stats2 = sanitize_vpmn_ocb_remap(clean)
    assert clean2 == clean
    assert stats2 == {"stripped_cmd_buffers": 0, "shifted_cmd_patches": 0, "already_clean": True}


def test_stock_default_nab_has_zero_ocb_clobbers_if_present() -> None:
    stock_nab = REPO_ROOT / "work" / "stock" / "default.nab"
    if not stock_nab.is_file():
        return
    parsed = parse_nab(stock_nab.read_bytes())
    assert parsed["n_models"] == 17
    for entry in parsed["entries"]:
        assert entry["vpmn"]["ocb_remap_op_clobbers"] == 0, (
            f"Stock slot #{entry['model_id']} unexpectedly had OCB_REMAP clobbers"
        )


if __name__ == "__main__":
    test_synthetic_ocb_remap_detect_reject_and_sanitize()
    test_stock_default_nab_has_zero_ocb_clobbers_if_present()
    print("PASS: test_nab_ocb_sanitize")
