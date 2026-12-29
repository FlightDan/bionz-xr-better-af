#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Sony α7CR (Ver. 2.01) default.nab & BODYDATA.DAT container utility.

Subcommands:
  extract-dat  Extract /data/ai_dict/default/default.nab and *.rsc from an unencrypted nflasha15 ext2 image or decrypted UDTRFIRM
  extract-ext2 Alias for extract-dat (reads unencrypted nflasha15 ext2 partition image directly)
  inspect      Validate and print metadata for all 17 VPMN models in default.nab
  unpack       Unpack all 17 VPMN models (slot_01.nb .. slot_17.nb) + manifest.json
  replace      Replace one or more slots in default.nab with validated replacement .nb files
  sanitize-nb  Losslessly strip non-init GL.OCB_REMAP boilerplate from TIM-VX .nb files
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
import tarfile
from pathlib import Path
from typing import BinaryIO

NAB_MAGIC = 0x0000414E  # "NA\0\0" LE
NAB_HDR_SIZE = 0x30
NAB_RES_OFF = 0x30
NAB_RES_SIZE = 0x80
NAB_DIR_OFF = 0xB0
NAB_ENTRY_SIZE = 0x20
NAB_DATA_OFF = 0x4F0

VPMN_MAGIC = b"VPMN"
SUPPORTED_VPMN_VERSIONS = (0x0001000D, 0x0001000E, 0x0001000F)
EXPECTED_HW_TARGET = 0x000000D4  # VIP9000NANODI_PID0XD4
MAX_AXI_SRAM = 0x00100000        # 1 MiB checked by adam_app.bin
MAX_VIP_SRAM = 0x00200000        # 2 MiB checked by adam_app.bin
NB_ALIGN = 0x40                  # 64-byte alignment matching stock default.nab

DTYPE_NAMES = {
    0: "FP32", 1: "FP16", 2: "UINT8", 3: "INT8", 4: "UINT16",
    5: "INT16", 6: "CHAR", 7: "BFP16", 8: "INT32", 9: "UINT32",
    10: "INT64", 11: "UINT64", 12: "FP64",
}
QFORMAT_NAMES = {0: "NONE", 1: "DFP", 2: "AFFINE_ASYMM"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Minimal unencrypted ext2 / decrypted UDTRFIRM extractor (stdlib only; no keys)
# ---------------------------------------------------------------------------


class _MinimalExt2Reader:
    """Minimal read-only ext2 reader for extracting /data/ai_dict/default/*."""

    def __init__(self, image: bytes | memoryview):
        self.mm = memoryview(image)
        self.inodes_count, self.blocks_count = struct.unpack_from("<II", self.mm, 1024)
        log_bs = struct.unpack_from("<I", self.mm, 1024 + 24)[0]
        self.block_size = 1024 << log_bs
        self.blocks_per_group = struct.unpack_from("<I", self.mm, 1024 + 32)[0]
        self.inodes_per_group = struct.unpack_from("<I", self.mm, 1024 + 40)[0]
        self.inode_size = struct.unpack_from("<H", self.mm, 1024 + 88)[0]
        magic = bytes(self.mm[1024 + 56 : 1024 + 58])
        if magic != b"\x53\xef":
            raise ValueError(f"Invalid ext2 magic: {magic.hex()}")
        self.bgd_off = max(self.block_size, 2048)

    def _inode_table(self, group: int) -> int:
        return struct.unpack_from("<I", self.mm, self.bgd_off + group * 32 + 8)[0]

    def inode(self, ino: int) -> tuple[int, int, list[int]]:
        g = (ino - 1) // self.inodes_per_group
        off = self._inode_table(g) * self.block_size + ((ino - 1) % self.inodes_per_group) * self.inode_size
        mode, _uid, size = struct.unpack_from("<HHI", self.mm, off)
        ptrs = list(struct.unpack_from("<15I", self.mm, off + 40))
        return mode, size, ptrs

    def _inode_blocks(self, ino: int) -> list[int]:
        _mode, size, ptrs = self.inode(ino)
        bs = self.block_size
        n = (size + bs - 1) // bs
        cnt = bs // 4
        out: list[int] = []

        for k in range(12):
            if len(out) >= n:
                return out[:n]
            out.append(ptrs[k])

        if len(out) < n and ptrs[12]:
            for p in struct.unpack_from(f"<{cnt}I", self.mm, ptrs[12] * bs):
                if len(out) >= n:
                    break
                out.append(p)

        if len(out) < n and ptrs[13]:
            for p in struct.unpack_from(f"<{cnt}I", self.mm, ptrs[13] * bs):
                if len(out) >= n:
                    break
                if not p:
                    continue
                for q in struct.unpack_from(f"<{cnt}I", self.mm, p * bs):
                    if len(out) >= n:
                        break
                    out.append(q)

        if len(out) < n and ptrs[14]:
            for p in struct.unpack_from(f"<{cnt}I", self.mm, ptrs[14] * bs):
                if len(out) >= n:
                    break
                if not p:
                    continue
                for q in struct.unpack_from(f"<{cnt}I", self.mm, p * bs):
                    if len(out) >= n:
                        break
                    if not q:
                        continue
                    for r in struct.unpack_from(f"<{cnt}I", self.mm, q * bs):
                        if len(out) >= n:
                            break
                        out.append(r)
        return out[:n]

    def read_inode(self, ino: int) -> bytes:
        _mode, size, _ptrs = self.inode(ino)
        bs = self.block_size
        buf = bytearray()
        for b in self._inode_blocks(ino):
            want = min(bs, size - len(buf))
            if want <= 0:
                break
            if b == 0:
                buf.extend(b"\x00" * want)
            else:
                buf.extend(self.mm[b * bs : b * bs + want])
        return bytes(buf)

    def dir_entries(self, ino: int):
        data = self.read_inode(ino)
        pos = 0
        while pos + 8 <= len(data):
            cino, rec, nlen, ftype = struct.unpack_from("<IHBB", data, pos)
            if rec == 0:
                break
            if cino:
                name = data[pos + 8 : pos + 8 + nlen].decode("latin1")
                yield cino, name, ftype
            pos += rec

    def walk(self, path: str) -> int:
        cur = 2
        for part in [p for p in path.split("/") if p]:
            found = None
            for cino, nm, _ft in self.dir_entries(cur):
                if nm == part:
                    found = cino
                    break
            if found is None:
                raise KeyError(f"ext2 path not found: {path} (missing {part!r})")
            cur = found
        return cur


def _extract_from_ext2_bytes(ext2_bytes: bytes, out_dir: Path) -> tuple[bool, int]:
    """Extract /data/ai_dict/default/default.nab and *.rsc from an unencrypted ext2 image."""
    fs = _MinimalExt2Reader(ext2_bytes)
    dict_ino = fs.walk("/data/ai_dict/default")
    found_nab = False
    rsc_count = 0
    for cino, nm, ft in sorted(fs.dir_entries(dict_ino), key=lambda x: x[1]):
        if ft == 1 and (nm == "default.nab" or nm.endswith(".rsc")):
            data = fs.read_inode(cino)
            dst = out_dir / nm
            dst.write_bytes(data)
            if nm == "default.nab":
                found_nab = True
                print(f"[extract] Extracted default.nab ({len(data)} B, sha256={sha256_bytes(data)})")
            else:
                rsc_count += 1
    return found_nab, rsc_count


def cmd_extract_dat(args: argparse.Namespace) -> int:
    src_arg = getattr(args, "ext2", None) or getattr(args, "dat", None)
    if not src_arg:
        raise SystemExit("Please specify --ext2 PATH (or --dat PATH) pointing to an unencrypted nflasha15 ext2 image or decrypted UDTRFIRM.")

    src_path = Path(src_arg).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    total = src_path.stat().st_size

    with src_path.open("rb") as f:
        head = f.read(8)
        if head == b"\x89UFU\r\n\x1a\n":
            raise SystemExit(
                "Encrypted Sony UFU/BODYDATA.DAT detected. This repository does NOT bundle firmware decryption keys.\n"
                "Please unpack your own legally obtained BODYDATA.DAT externally (for example, using upstream fwtool.py)\n"
                "and pass the extracted unencrypted nflasha15 ext2 partition image via:\n"
                "  python tools/nab_tool.py extract-ext2 --ext2 /path/to/nflasha15 --out-dir /path/to/out"
            )

        # Check for direct unencrypted ext2 partition image (superblock magic at 1024 + 56)
        if total >= 1082:
            f.seek(1024 + 56)
            if f.read(2) == b"\x53\xef":
                f.seek(0)
                found_nab, rsc_count = _extract_from_ext2_bytes(f.read(), out_dir)
                if not found_nab:
                    raise ValueError("default.nab not found in ext2:/data/ai_dict/default/")
                print(f"[extract] Extracted {rsc_count} .rsc files from ext2 image to {out_dir}")
                return 0

        # Check for already-decrypted UDTRFIRM firmware container
        if head != b"UDTRFIRM":
            raise ValueError(
                f"Unrecognized input format ({head.hex()}). "
                "Expected an unencrypted nflasha15 ext2 partition image (magic 0xEF53 at 0x438) or decrypted UDTRFIRM."
            )

        f.seek(0)
        fdat_hdr = f.read(0x40 + 28 * 16)
        ver_minor, ver_major, _pad, model = struct.unpack_from("<BBHI", fdat_hdr, 0x20)
        tar_off, tar_size = struct.unpack_from("<II", fdat_hdr, 0x30)
        if tar_size == 0:
            raise ValueError("Empty firmware payload in UDTRFIRM header")
        print(f"[extract] UDTRFIRM model={model:#x} version={ver_major:x}.{ver_minor:02x} fw_off={tar_off:#x} fw_size={tar_size}")
        tar_stream = _BoundedReader(f, tar_off, tar_size)
        found_nab = False
        rsc_count = 0
        with tarfile.open(fileobj=tar_stream, mode="r:") as tf:
            for member in tf:
                norm = member.name.lstrip("./")
                if norm == "0700_part_image/dev/nflasha15" or norm.endswith("/dev/nflasha15"):
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        raise ValueError("Missing nflasha15 payload")
                    found_nab, rsc_count = _extract_from_ext2_bytes(fobj.read(), out_dir)
                    break
        if not found_nab:
            raise ValueError("default.nab not found in nflasha15:/data/ai_dict/default/")
        print(f"[extract] Extracted {rsc_count} .rsc files to {out_dir}")
    return 0


class _BoundedReader(io.RawIOBase):
    """Read-only bounded file slice supporting seek/read for tarfile."""

    def __init__(self, f: BinaryIO, start: int, size: int):
        self._f = f
        self._start = start
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, min(self._size, offset))
        elif whence == io.SEEK_CUR:
            self._pos = max(0, min(self._size, self._pos + offset))
        elif whence == io.SEEK_END:
            self._pos = max(0, min(self._size, self._size + offset))
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self._pos

    def read(self, n: int = -1) -> bytes:
        rem = self._size - self._pos
        if rem <= 0:
            return b""
        if n is None or n < 0 or n > rem:
            n = rem
        self._f.seek(self._start + self._pos)
        data = self._f.read(n)
        self._pos += len(data)
        return data


# ---------------------------------------------------------------------------
# VPMN (Vivante NBG v1.13 / v1.15) Parser & Validator
# ---------------------------------------------------------------------------

def parse_vpmn_info(buf: bytes | memoryview, base: int = 0) -> dict:
    magic = bytes(buf[base : base + 4])
    if magic != VPMN_MAGIC:
        raise ValueError(f"Invalid VPMN magic at {base:#x}: {magic!r}")
    version, hw_target = struct.unpack_from("<II", buf, base + 4)
    name = bytes(buf[base + 12 : base + 76]).split(b"\x00", 1)[0].decode("ascii", errors="replace")
    layer_count, op_count, in_count, out_count = struct.unpack_from("<4I", buf, base + 0x4C)
    core_count = struct.unpack_from("<B", buf, base + 0x64)[0]
    pool_size, pool_align, pool_base = struct.unpack_from("<3I", buf, base + 0x15C)
    axi_sram_base, axi_sram_size, vip_sram_base, vip_sram_size = struct.unpack_from("<4I", buf, base + 0x168)

    # NOTE: In on-disk VPMN v1.13/v1.15 binaries inside default.nab and emitted by TIM-VX v1.1.34,
    # +0x178 is input_table and +0x180 is output_table (each entry is 116 = 0x74 bytes).
    in_off, in_sz, out_off, out_sz = struct.unpack_from("<4I", buf, base + 0x178)

    def _read_tensors(tbl_off: int, tbl_sz: int, cnt: int) -> list[dict]:
        if cnt == 0:
            return []
        if tbl_sz % cnt != 0:
            raise ValueError(f"Tensor table size {tbl_sz} not divisible by count {cnt}")
        ent_sz = tbl_sz // cnt
        if ent_sz < 0x34:
            raise ValueError(f"Unexpected tensor entry size {ent_sz}")
        items = []
        for i in range(cnt):
            p = base + tbl_off + i * ent_sz
            dim_count = struct.unpack_from("<I", buf, p)[0]
            dims = list(struct.unpack_from("<6I", buf, p + 4))[:dim_count]
            data_format, data_type, quan_format, fixed_pos = struct.unpack_from("<IIIi", buf, p + 28)
            tf_scale, tf_zerop = struct.unpack_from("<fi", buf, p + 44)
            tname = bytes(buf[p + 0x34 : p + ent_sz]).split(b"\x00", 1)[0].decode("ascii", errors="replace")
            nbytes = 1
            for d in dims:
                nbytes *= d
            elem_bytes = 2 if data_format in (1, 4, 5, 7) else 4 if data_format in (0, 8, 9) else 8 if data_format in (10, 11, 12) else 1
            items.append({
                "name": tname,
                "dim_count": dim_count,
                "dims_whcn": dims,
                "data_format": data_format,
                "data_format_name": DTYPE_NAMES.get(data_format, str(data_format)),
                "data_type": data_type,
                "quan_format": quan_format,
                "quan_format_name": QFORMAT_NAMES.get(quan_format, str(quan_format)),
                "fixed_pos": fixed_pos,
                "scale": tf_scale,
                "zero_point": tf_zerop,
                "bytes": nbytes * elem_bytes,
            })
        return items

    inputs = _read_tensors(in_off, in_sz, in_count)
    outputs = _read_tensors(out_off, out_sz, out_count)

    # Detect non-init GL.OCB_REMAP (0x08010e4e/4f/50) state loads which clobber
    # BIONZ XR global NPU SRAM remap registers after buf[0] INIT_STATES ran once.
    dtab_off, dtab_sz = struct.unpack_from("<2I", buf, base + 0x198)
    cmd_data_off, _cmd_data_sz = struct.unpack_from("<2I", buf, base + 0x1A0)
    init_sz = (
        struct.unpack_from("<2I", buf, base + dtab_off)[1]
        if (dtab_sz >= 8 and base + dtab_off + 8 <= len(buf))
        else 0x40
    )
    scan_start = min(len(buf), base + cmd_data_off + init_sz)
    tail = bytes(buf[scan_start:])
    ocb_clobbers: list[tuple[int, int, int, int]] = []
    pat = struct.pack("<I", 0x08010E4E)
    rel = 0
    while True:
        hit = tail.find(pat, rel)
        if hit < 0:
            break
        if hit + 24 <= len(tail):
            w0, v0, w1, v1, w2, v2 = struct.unpack_from("<6I", tail, hit)
            if w0 == 0x08010E4E and w1 == 0x08010E4F and w2 == 0x08010E50:
                ocb_clobbers.append((scan_start - base + hit, v0, v1, v2))
        rel = hit + 4

    return {
        "version": version,
        "version_str": f"{version >> 16}.{version & 0xFFFF}",
        "hw_target": hw_target,
        "network_name": name,
        "layer_count": layer_count,
        "op_count": op_count,
        "input_count": in_count,
        "output_count": out_count,
        "core_count": core_count,
        "pool_size": pool_size,
        "pool_align": pool_align,
        "pool_base": pool_base,
        "axi_sram_base": axi_sram_base,
        "axi_sram_size": axi_sram_size,
        "vip_sram_base": vip_sram_base,
        "vip_sram_size": vip_sram_size,
        "ocb_remap_op_clobbers": len(ocb_clobbers),
        "first_ocb_remap_clobber": (
            f"{ocb_clobbers[0][0]:#x} ({ocb_clobbers[0][1]:#x},{ocb_clobbers[0][2]:#x},{ocb_clobbers[0][3]:#x})"
            if ocb_clobbers
            else None
        ),
        "inputs": inputs,
        "outputs": outputs,
        "in_bytes_calc": sum(t["bytes"] for t in inputs),
        "out_bytes_calc": sum(t["bytes"] for t in outputs),
    }


def parse_nab(data: bytes) -> dict:
    if len(data) < NAB_DATA_OFF:
        raise ValueError(f"NAB file too small: {len(data)}")
    hdr = struct.unpack_from("<12I", data, 0)
    magic, build_id, fmt_ver, n_models, res_off, res_sz, dir_off, ent_sz, pad_off, _ent_sz2, data_off, _z = hdr
    if magic != NAB_MAGIC:
        raise ValueError(f"Invalid NAB magic: {magic:#010x}")
    if ent_sz != NAB_ENTRY_SIZE:
        raise ValueError(f"Unexpected entry size: {ent_sz}")
    res_words = list(struct.unpack_from(f"<{res_sz // 4}I", data, res_off))
    entries = []
    cur = data_off
    for i in range(n_models):
        dir_ent = struct.unpack_from("<8I", data, dir_off + i * ent_sz)
        slot_hdr = struct.unpack_from("<8I", data, cur)
        if dir_ent != slot_hdr:
            raise ValueError(f"Directory entry {i} does not match slot pre-header at {cur:#x}")
        model_id, in_bytes, out_bytes, vpmn_size, hdr_size, z0, z1, z2 = slot_hdr
        if hdr_size != NAB_ENTRY_SIZE:
            raise ValueError(f"Slot #{model_id}: unexpected pre-header size {hdr_size}")
        if cur + hdr_size + vpmn_size > len(data):
            raise ValueError(f"Slot #{model_id}: truncated VPMN payload")
        vpmn_bytes = data[cur + hdr_size : cur + hdr_size + vpmn_size]
        vinfo = parse_vpmn_info(vpmn_bytes)
        entries.append({
            "index": i,
            "model_id": model_id,
            "offset": cur,
            "in_bytes": in_bytes,
            "out_bytes": out_bytes,
            "vpmn_size": vpmn_size,
            "hdr_size": hdr_size,
            "reserved": [z0, z1, z2],
            "sha256": sha256_bytes(vpmn_bytes),
            "vpmn": vinfo,
            "bytes": vpmn_bytes,
        })
        cur += hdr_size + vpmn_size
    if cur != len(data):
        raise ValueError(f"Trailing bytes in NAB: end={cur:#x} != len={len(data):#x}")
    return {
        "header_raw": list(hdr),
        "header_bytes": data[:NAB_DATA_OFF],
        "build_id": build_id,
        "fmt_ver": fmt_ver,
        "n_models": n_models,
        "res_off": res_off,
        "res_sz": res_sz,
        "res_words": res_words,
        "dir_off": dir_off,
        "data_off": data_off,
        "entries": entries,
    }


def build_nab(parsed: dict, slot_replacements: dict[int, bytes] | None = None, *, strict: bool = True) -> bytes:
    """Rebuild default.nab from parsed structure and optional {model_id: new_nb_bytes}."""
    slot_replacements = slot_replacements or {}
    unknown = set(slot_replacements) - {e["model_id"] for e in parsed["entries"]}
    if unknown:
        raise ValueError(f"Unknown model_id(s): {sorted(unknown)}")

    header_area = bytearray(parsed["header_bytes"])
    body = bytearray()
    dir_off = parsed["dir_off"]

    for i, entry in enumerate(parsed["entries"]):
        mid = entry["model_id"]
        if mid in slot_replacements:
            raw_new = bytearray(slot_replacements[mid])
            rem = len(raw_new) % NB_ALIGN
            if rem:
                raw_new.extend(b"\x00" * (NB_ALIGN - rem))
            new_bytes = bytes(raw_new)
            new_info = parse_vpmn_info(new_bytes)
            if strict:
                validate_replacement_contract(mid, entry["vpmn"], new_info)
            in_bytes = entry["in_bytes"]
            out_bytes = entry["out_bytes"]
            # Sanity check calculated tensor byte sums match (stock adds 64-byte alignment padding per tensor)
            if new_info["in_bytes_calc"] > in_bytes:
                in_bytes = new_info["in_bytes_calc"]
            if new_info["out_bytes_calc"] > out_bytes:
                out_bytes = new_info["out_bytes_calc"]
            vpmn_size = len(new_bytes)
        else:
            new_bytes = entry["bytes"]
            in_bytes = entry["in_bytes"]
            out_bytes = entry["out_bytes"]
            vpmn_size = entry["vpmn_size"]

        z0, z1, z2 = entry["reserved"]
        ent_packed = struct.pack("<8I", mid, in_bytes, out_bytes, vpmn_size, NAB_ENTRY_SIZE, z0, z1, z2)
        header_area[dir_off + i * NAB_ENTRY_SIZE : dir_off + (i + 1) * NAB_ENTRY_SIZE] = ent_packed
        body.extend(ent_packed)
        body.extend(new_bytes)

    return bytes(header_area) + bytes(body)


def validate_replacement_contract(model_id: int, stock: dict, cand: dict) -> None:
    if cand["version"] not in SUPPORTED_VPMN_VERSIONS:
        raise ValueError(
            f"Slot #{model_id}: unsupported VPMN version {cand['version']:#x} "
            f"(expected one of {[hex(v) for v in SUPPORTED_VPMN_VERSIONS]})"
        )
    expected_hw = int(stock.get("hw_target", EXPECTED_HW_TARGET))
    if cand["hw_target"] != expected_hw:
        raise ValueError(
            f"Slot #{model_id}: hw_target mismatch {cand['hw_target']:#x} != {expected_hw:#x}"
        )
    expected_cores = int(stock.get("core_count", 1))
    if cand["core_count"] != expected_cores:
        raise ValueError(
            f"Slot #{model_id}: core_count mismatch {cand['core_count']} != {expected_cores}"
        )
    max_axi = max(MAX_AXI_SRAM, int(stock.get("axi_sram_size", 0)))
    max_vip = max(MAX_VIP_SRAM, int(stock.get("vip_sram_size", 0)))
    if cand["axi_sram_size"] > max_axi:
        raise ValueError(f"Slot #{model_id}: axi_sram_size {cand['axi_sram_size']:#x} > {max_axi:#x}")
    if cand["vip_sram_size"] > max_vip:
        raise ValueError(f"Slot #{model_id}: vip_sram_size {cand['vip_sram_size']:#x} > {max_vip:#x}")
    if cand.get("ocb_remap_op_clobbers", 0) > 0:
        raise ValueError(
            f"Slot #{model_id}: rejected {cand['ocb_remap_op_clobbers']} non-init GL.OCB_REMAP "
            f"state loads (first at {cand.get('first_ocb_remap_clobber')}) which clobber "
            f"global NPU SRAM remap across all AI AF models; run `tools/nab_tool.py sanitize-nb` "
            f"or recompile with updated pose_nbg_compiler"
        )

    for io_key in ("inputs", "outputs"):
        st_list, ca_list = stock[io_key], cand[io_key]
        if len(st_list) != len(ca_list):
            raise ValueError(f"Slot #{model_id}: {io_key} count mismatch ({len(ca_list)} != {len(st_list)})")
        for idx, (st, ca) in enumerate(zip(st_list, ca_list)):
            if st["dims_whcn"] != ca["dims_whcn"]:
                raise ValueError(
                    f"Slot #{model_id} {io_key}[{idx}]: WHCN dims mismatch "
                    f"{ca['dims_whcn']} != {st['dims_whcn']}"
                )
            if st["data_format"] != ca["data_format"]:
                raise ValueError(
                    f"Slot #{model_id} {io_key}[{idx}]: data_format mismatch "
                    f"{ca['data_format_name']} != {st['data_format_name']}"
                )
            if st["quan_format"] != ca["quan_format"]:
                raise ValueError(
                    f"Slot #{model_id} {io_key}[{idx}]: quan_format mismatch "
                    f"{ca['quan_format_name']} != {st['quan_format_name']}"
                )
            if abs(st["scale"] - ca["scale"]) > 1e-6:
                raise ValueError(
                    f"Slot #{model_id} {io_key}[{idx}]: scale mismatch {ca['scale']} != {st['scale']}"
                )
            if st["zero_point"] != ca["zero_point"]:
                raise ValueError(
                    f"Slot #{model_id} {io_key}[{idx}]: zero_point mismatch {ca['zero_point']} != {st['zero_point']}"
                )


def cmd_inspect(args: argparse.Namespace) -> int:
    data = Path(args.nab).read_bytes()
    parsed = parse_nab(data)
    print(
        f"NAB: size={len(data)} ({len(data)/1024/1024:.2f} MiB) "
        f"sha256={sha256_bytes(data)} build_id={parsed['build_id']} "
        f"fmt_ver={parsed['fmt_ver']} n_models={parsed['n_models']}"
    )
    for e in parsed["entries"]:
        v = e["vpmn"]
        ocb_tag = (
            f" | OCB_CLOBBERS={v['ocb_remap_op_clobbers']}"
            if v.get("ocb_remap_op_clobbers", 0) > 0
            else ""
        )
        print(
            f"  [#{e['model_id']:2d}] {e['vpmn_size']:8d} B ({e['vpmn_size']/1024/1024:4.2f} MiB) "
            f"| VPMN v{v['version_str']} hw={v['hw_target']:#x} core={v['core_count']} "
            f"pool={v['pool_size']:#x} axi={v['axi_sram_size']:#x} vip={v['vip_sram_size']:#x} "
            f"| L={v['layer_count']:3d} O={v['op_count']:3d}{ocb_tag} | {v['network_name']}"
        )
        if args.verbose or e["model_id"] in (1, 12, 13):
            for k, t in enumerate(v["inputs"]):
                print(
                    f"        IN[{k}]  {t['name']:<18} whcn={t['dims_whcn']} "
                    f"{t['data_format_name']} {t['quan_format_name']} scale={t['scale']:.8g} zp={t['zero_point']}"
                )
            for k, t in enumerate(v["outputs"]):
                print(
                    f"        OUT[{k}] {t['name']:<18} whcn={t['dims_whcn']} "
                    f"{t['data_format_name']} {t['quan_format_name']} scale={t['scale']:.8g} zp={t['zero_point']}"
                )
    return 0


def cmd_unpack(args: argparse.Namespace) -> int:
    data = Path(args.nab).read_bytes()
    parsed = parse_nab(data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_sha256": sha256_bytes(data),
        "source_size": len(data),
        "build_id": parsed["build_id"],
        "fmt_ver": parsed["fmt_ver"],
        "n_models": parsed["n_models"],
        "slots": [],
    }
    for e in parsed["entries"]:
        fname = f"slot_{e['model_id']:02d}.nb"
        (out_dir / fname).write_bytes(e["bytes"])
        manifest["slots"].append({
            "model_id": e["model_id"],
            "file": fname,
            "offset": e["offset"],
            "in_bytes": e["in_bytes"],
            "out_bytes": e["out_bytes"],
            "vpmn_size": e["vpmn_size"],
            "sha256": e["sha256"],
            "vpmn": e["vpmn"],
        })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[unpack] Wrote {len(parsed['entries'])} models + manifest.json to {out_dir}")
    return 0


def cmd_replace(args: argparse.Namespace) -> int:
    data = Path(args.nab).read_bytes()
    parsed = parse_nab(data)
    replacements: dict[int, bytes] = {}
    for spec in args.slot or []:
        if "=" not in spec:
            raise SystemExit(f"Invalid --slot spec (expected ID=PATH): {spec}")
        sid_s, path_s = spec.split("=", 1)
        sid = int(sid_s)
        nb_bytes = Path(path_s).read_bytes()
        replacements[sid] = nb_bytes

    out_bytes = build_nab(parsed, replacements, strict=not args.no_strict)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out_bytes)
    # Re-parse written file as self-check
    check = parse_nab(out_bytes)
    print(
        f"[replace] Wrote {out_path} ({len(out_bytes)} B, sha256={sha256_bytes(out_bytes)}, "
        f"replaced={sorted(replacements)}, models={check['n_models']})"
    )
    return 0


OCB_REMAP_BOILERPLATE = struct.pack(
    "<6I", 0x08010E4E, 0xFF000000, 0x08010E4F, 0x01000000, 0x08010E50, 0x01100000
)
SH_PIPE_PREAMBLE = struct.pack(
    "<6I", 0x08015580, 0x00000002, 0x08010E02, 0x00000701, 0x48000000, 0x00000701
)


def sanitize_vpmn_ocb_remap(raw_nb: bytes) -> tuple[bytes, dict]:
    """Losslessly strip TIM-VX's 24-byte GL.OCB_REMAP boilerplate from op[1..N-1] command buffers (SH/NN/TP).

    Idempotent: returns raw_nb unchanged when no non-init GL.OCB_REMAP state loads are present.
    """
    if raw_nb[:4] != VPMN_MAGIC:
        raise ValueError(f"Invalid VPMN magic: {raw_nb[:4]!r}")
    pre_info = parse_vpmn_info(raw_nb)
    if pre_info["ocb_remap_op_clobbers"] == 0:
        return bytes(raw_nb), {"stripped_cmd_buffers": 0, "shifted_cmd_patches": 0, "already_clean": True}

    buf = bytearray(raw_nb)
    s190_off, s190_sz = struct.unpack_from("<2I", buf, 0x190)
    dtab_off, dtab_sz = struct.unpack_from("<2I", buf, 0x198)
    data_off, data_sz = struct.unpack_from("<2I", buf, 0x1A0)
    s1c0_off, _s1c0_sz = struct.unpack_from("<2I", buf, 0x1C0)
    n_ops = s190_sz // 24
    n_dtab = dtab_sz // 8

    cmd_didxs: set[int] = set()
    coeff_didxs: set[int] = set()
    for oi in range(n_ops):
        otype, _sub_idx, _lyr, d_idx, p_start, p_cnt = struct.unpack_from("<6I", buf, s190_off + oi * 24)
        if oi > 0 and otype in (1, 2, 3):
            if d_idx >= n_dtab:
                raise ValueError(f"op[{oi}] d_idx {d_idx} out of range (n_dtab={n_dtab})")
            cmd_didxs.add(d_idx)
        for k in range(p_cnt):
            pt, _doff, st, idx, _soff, _tr, _nm = struct.unpack_from("<7I", buf, s1c0_off + (p_start + k) * 28)
            if pt == 1 and st in (5, 6, 7) and idx != 0xFFFFFFFF:
                coeff_didxs.add(idx)
    if 0 in cmd_didxs:
        raise ValueError("Non-init op unexpectedly references buf[0] INIT_STATES")
    overlap = cmd_didxs & coeff_didxs
    if overlap:
        raise ValueError(f"Command buffer dtab indices overlap coefficients: {sorted(overlap)[:5]}")

    stripped_dtabs: dict[int, int] = {}
    patched_p0 = 0
    for oi in range(1, n_ops):
        otype, _sub_idx, _lyr, d_idx, p_start, p_cnt = struct.unpack_from("<6I", buf, s190_off + oi * 24)
        if otype not in (1, 2, 3):
            continue
        roff, sz = struct.unpack_from("<2I", buf, dtab_off + d_idx * 8)
        if roff + sz > data_sz:
            raise ValueError(f"op[{oi}] command buffer out of bounds")
        fo = data_off + roff
        if d_idx not in stripped_dtabs:
            cmd = bytes(buf[fo : fo + sz])
            if cmd[:24] == OCB_REMAP_BOILERPLATE:
                ocb_off = 0
            elif otype == 1 and cmd[:24] == SH_PIPE_PREAMBLE and cmd[24:48] == OCB_REMAP_BOILERPLATE:
                ocb_off = 24
            else:
                raise ValueError(
                    f"op[{oi}] (otype={otype}) dtab[{d_idx}] does not contain expected 24B OCB_REMAP boilerplate"
                )
            if cmd.find(OCB_REMAP_BOILERPLATE, ocb_off + 24) != -1:
                raise ValueError(f"op[{oi}] dtab[{d_idx}] contains multiple OCB_REMAP blocks")
            if sz <= ocb_off + 24 or (sz - 24) % 8 != 0:
                raise ValueError(f"op[{oi}] dtab[{d_idx}] unexpected command buffer size {sz}")
            new_cmd = cmd[:ocb_off] + cmd[ocb_off + 24 :]
            buf[fo : fo + len(new_cmd)] = new_cmd
            buf[fo + len(new_cmd) : fo + sz] = b"\x00" * 24
            struct.pack_into("<2I", buf, dtab_off + d_idx * 8, roff, sz - 24)
            stripped_dtabs[d_idx] = ocb_off
        ocb_off = stripped_dtabs[d_idx]
        for k in range(p_cnt):
            pe_off = s1c0_off + (p_start + k) * 28
            pt, doff = struct.unpack_from("<2I", buf, pe_off)
            if pt == 0:
                if doff < ocb_off + 24:
                    raise ValueError(
                        f"op[{oi}] PATCH_TYPE_COMMAND dest_off {doff:#x} precedes stripped OCB block {ocb_off + 24:#x}"
                    )
                new_doff = doff - 24
                cmd_word = struct.unpack_from("<I", buf, fo + new_doff - 4)[0]
                if otype == 2:
                    valid_cmd = cmd_word == 0x08010428
                elif otype == 3:
                    valid_cmd = cmd_word == 0x0801042E
                else:  # otype == 1 (SH)
                    valid_cmd = cmd_word == 0x0801040A or (
                        (cmd_word & 0xFFFF0000) == 0x08040000 and 0xD800 <= (cmd_word & 0xFFFF) <= 0xD8FF
                    )
                if not valid_cmd:
                    raise ValueError(f"op[{oi}] (otype={otype}) unexpected command word {cmd_word:#x} after shift")
                struct.pack_into("<I", buf, pe_off + 4, new_doff)
                patched_p0 += 1

    out = bytes(buf)
    vinfo = parse_vpmn_info(out)
    if vinfo["ocb_remap_op_clobbers"] != 0:
        raise ValueError(f"Post-sanitize check still found {vinfo['ocb_remap_op_clobbers']} OCB_REMAP loads")
    return out, {
        "stripped_cmd_buffers": len(stripped_dtabs),
        "shifted_cmd_patches": patched_p0,
        "already_clean": False,
    }


def cmd_sanitize_nb(args: argparse.Namespace) -> int:
    raw = Path(args.input).read_bytes()
    out_bytes, stats = sanitize_vpmn_ocb_remap(raw)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out_bytes)
    print(f"[sanitize-nb] Wrote {out_path} ({len(out_bytes)} B, sha256={sha256_bytes(out_bytes)}, {stats})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-dat", help="Extract default.nab + .rsc from unencrypted nflasha15 ext2 or decrypted UDTRFIRM (no keys bundled)")
    p_ext.add_argument("--dat", default=None, help="Path to unencrypted nflasha15 ext2 image or decrypted UDTRFIRM")
    p_ext.add_argument("--ext2", default=None, help="Path to unencrypted nflasha15 ext2 partition image")
    p_ext.add_argument("--out-dir", required=True, help="Output directory")
    p_ext.set_defaults(func=cmd_extract_dat)

    p_ext2 = sub.add_parser("extract-ext2", help="Extract default.nab + .rsc directly from unencrypted nflasha15 ext2 image")
    p_ext2.add_argument("--ext2", default=None, help="Path to unencrypted nflasha15 ext2 partition image")
    p_ext2.add_argument("--dat", default=None, help="Alias for --ext2")
    p_ext2.add_argument("--out-dir", required=True, help="Output directory")
    p_ext2.set_defaults(func=cmd_extract_dat)

    p_ins = sub.add_parser("inspect", help="Inspect default.nab")
    p_ins.add_argument("--nab", required=True)
    p_ins.add_argument("-v", "--verbose", action="store_true")
    p_ins.set_defaults(func=cmd_inspect)

    p_unp = sub.add_parser("unpack", help="Unpack default.nab to slot_XX.nb files")
    p_unp.add_argument("--nab", required=True)
    p_unp.add_argument("--out-dir", required=True)
    p_unp.set_defaults(func=cmd_unpack)

    p_rep = sub.add_parser("replace", help="Replace slot(s) inside default.nab")
    p_rep.add_argument("--nab", "--stock", dest="nab", required=True, help="Input stock default.nab")
    p_rep.add_argument("--slot", action="append", help="Replacement in form ID=PATH (repeatable)")
    p_rep.add_argument("--out", required=True, help="Output custom default.nab path")
    p_rep.add_argument("--no-strict", action="store_true", help="Skip strict tensor contract validation")
    p_rep.set_defaults(func=cmd_replace)

    p_san = sub.add_parser("sanitize-nb", help="Strip 24B GL.OCB_REMAP boilerplate from op[1..N-1] command buffers (SH/NN/TP)")
    p_san.add_argument("--in", dest="input", required=True, help="Input .nb path")
    p_san.add_argument("--out", required=True, help="Output sanitized .nb path")
    p_san.set_defaults(func=cmd_sanitize_nb)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
