from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, Mapping, Sequence, TypeVar

from latent_edit.codec.chembl_solver_24bit_codebook import ProductionCodebook
from latent_edit.codec.chembl_solver_24bit_codec import (
    InsertSelection24,
    SiteSelection24,
    decode_insert,
    encode_insert,
)
from latent_edit.codec.chembl_solver_codec_v2_site_ordering import (
    decode_site_v2,
    encode_site_v2,
)
from latent_edit.codec.chembl_solver_codec_v2_manifest import (
    ACTION_MAPPING_V2,
    ACTION_SLICE_V2,
    CODEC_V2_VERSION,
    INSERT_SLICE_V2,
    SITE_SLICE_V2,
    TARGET_SLICE_V2,
    TOTAL_BITS_V2,
)
from latent_edit.data.chembl_ae_dataset import SiteCandidate


class CodecV2ErrorCode(str, Enum):
    INVALID_BIT_LENGTH = "INVALID_BIT_LENGTH"
    NON_BINARY_BIT_VALUE = "NON_BINARY_BIT_VALUE"
    RESIDUAL_RESERVED_INVALID = "RESIDUAL_RESERVED_INVALID"
    NONE_TARGET_NONCANONICAL = "NONE_TARGET_NONCANONICAL"
    TARGET_SELECTOR_OUT_OF_RANGE = "TARGET_SELECTOR_OUT_OF_RANGE"
    TARGET_NOT_APPLICABLE = "TARGET_NOT_APPLICABLE"
    UNEXPECTED_INTERNAL_ERROR = "UNEXPECTED_INTERNAL_ERROR"


class CodecV2ContractError(ValueError):
    def __init__(self, code: CodecV2ErrorCode, detail: str) -> None:
        super().__init__(f"{code.value}: {detail}")
        self.code = code
        self.detail = detail


T = TypeVar("T")


@dataclass(frozen=True)
class CodecV2Result(Generic[T]):
    success: bool
    value: T | None
    error_code: CodecV2ErrorCode | None
    detail: str | None

    @classmethod
    def ok(cls, value: T) -> "CodecV2Result[T]":
        return cls(True, value, None, None)

    @classmethod
    def fail(cls, code: CodecV2ErrorCode, detail: str) -> "CodecV2Result[T]":
        return cls(False, None, code, detail)


@dataclass(frozen=True)
class Codec27Bits:
    values: tuple[int, ...]

    @property
    def bit_string(self) -> str:
        return "".join(str(value) for value in self.values)

    @property
    def integer(self) -> int:
        return int(self.bit_string, 2)


@dataclass(frozen=True)
class ResidualCommandV2:
    action: str
    action_bits: str
    target_selector: int
    target_bits: str
    target_class_count: int


@dataclass(frozen=True)
class MaterializedEditV2:
    parent_identifier: str
    selected_candidate: SiteCandidate
    site: SiteSelection24
    insert: InsertSelection24
    residual: ResidualCommandV2
    canonical_edit_script: tuple[tuple[str, Any], ...]
    codec_version: str = CODEC_V2_VERSION

    def script_dict(self) -> dict[str, Any]:
        value = dict(self.canonical_edit_script)
        value["removed_atoms"] = list(value["removed_atoms"])
        return value


@dataclass(frozen=True)
class EncodeResultV2:
    bits: Codec27Bits
    site: SiteSelection24
    insert: InsertSelection24
    residual: ResidualCommandV2
    codec_version: str = CODEC_V2_VERSION


@dataclass(frozen=True)
class DecodeResultV2:
    bits: Codec27Bits
    edit: MaterializedEditV2


def _strict_binary(values: Sequence[Any], *, length: int) -> tuple[int, ...]:
    if len(values) != length:
        raise CodecV2ContractError(CodecV2ErrorCode.INVALID_BIT_LENGTH, f"expected {length}, found {len(values)}")
    result: list[int] = []
    for position, value in enumerate(values):
        if value in ("0", "1"):
            result.append(int(value))
            continue
        if isinstance(value, bool):
            result.append(int(value))
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise CodecV2ContractError(CodecV2ErrorCode.NON_BINARY_BIT_VALUE, f"position={position}")
        if value not in (0, 1):
            raise CodecV2ContractError(CodecV2ErrorCode.NON_BINARY_BIT_VALUE, f"position={position}, value={value!r}")
        result.append(int(value))
    return tuple(result)


def parse_bits27(values: Sequence[Any] | str) -> Codec27Bits:
    source: Sequence[Any] = list(values) if isinstance(values, str) else values
    return Codec27Bits(_strict_binary(source, length=TOTAL_BITS_V2))


def encode_residual_command_v2(
    action: str,
    target_selector: int,
    target_class_count: int,
) -> ResidualCommandV2:
    semantic = str(action)
    selector = int(target_selector)
    count = int(target_class_count)
    if semantic not in {"NONE", "SET_E", "SET_Z"}:
        raise CodecV2ContractError(CodecV2ErrorCode.RESIDUAL_RESERVED_INVALID, semantic)
    if semantic == "NONE":
        if selector != 0:
            raise CodecV2ContractError(CodecV2ErrorCode.NONE_TARGET_NONCANONICAL, f"selector={selector}")
        selector = 0
    else:
        if count <= 0:
            raise CodecV2ContractError(CodecV2ErrorCode.TARGET_NOT_APPLICABLE, f"target_class_count={count}")
        if selector < 0 or selector >= count or selector >= 8:
            raise CodecV2ContractError(
                CodecV2ErrorCode.TARGET_SELECTOR_OUT_OF_RANGE,
                f"selector={selector}, target_class_count={count}",
            )
    action_bits = {"NONE": "00", "SET_E": "01", "SET_Z": "11"}[semantic]
    target_bits = f"{selector:03b}"
    return ResidualCommandV2(semantic, action_bits, selector, target_bits, count)


def decode_residual_command_v2(
    target_values: Sequence[Any] | str,
    action_values: Sequence[Any] | str,
    *,
    target_class_count: int,
) -> ResidualCommandV2:
    target_source: Sequence[Any] = list(target_values) if isinstance(target_values, str) else target_values
    action_source: Sequence[Any] = list(action_values) if isinstance(action_values, str) else action_values
    target_bits = _strict_binary(target_source, length=3)
    action_bits = _strict_binary(action_source, length=2)
    action_string = "".join(str(value) for value in action_bits)
    action = ACTION_MAPPING_V2[action_string]
    if action == "RESERVED_INVALID":
        raise CodecV2ContractError(CodecV2ErrorCode.RESIDUAL_RESERVED_INVALID, action_string)
    return encode_residual_command_v2(action, int("".join(str(value) for value in target_bits), 2), target_class_count)


def encode_27bit(
    *,
    parent: str,
    candidates: Sequence[SiteCandidate],
    canonical_edit_script: Mapping[str, Any],
    codebook: ProductionCodebook,
    residual_action: str,
    target_selector: int,
    target_class_count: int,
) -> EncodeResultV2:
    target_site = __import__("json").dumps(
        {
            "attachment_atom": canonical_edit_script.get("attachment_atom"),
            "removed_atoms": sorted(str(value) for value in canonical_edit_script.get("removed_atoms", [])),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    site = encode_site_v2(parent, candidates, target_site)
    insert = encode_insert(str(canonical_edit_script["inserted_fragment"]), codebook)
    residual = encode_residual_command_v2(residual_action, target_selector, target_class_count)
    bits = parse_bits27("".join(map(str, site.bits)) + insert.bit_string + residual.target_bits + residual.action_bits)
    return EncodeResultV2(bits, site, insert, residual)


def decode_27bit(
    *,
    parent_identifier: str,
    parent: str,
    candidates: Sequence[SiteCandidate],
    bits: Sequence[Any] | str,
    codebook: ProductionCodebook,
    target_class_count: int,
) -> DecodeResultV2:
    vector = parse_bits27(bits)
    site, candidate = decode_site_v2(parent, candidates, vector.values[SITE_SLICE_V2])
    insert = decode_insert(vector.values[INSERT_SLICE_V2], codebook)
    residual = decode_residual_command_v2(
        vector.values[TARGET_SLICE_V2],
        vector.values[ACTION_SLICE_V2],
        target_class_count=target_class_count,
    )
    script = (
        ("attachment_atom", candidate.attachment_atom),
        ("inserted_fragment", insert.fragment_representation),
        ("new_bond_type", "SINGLE"),
        ("removed_atoms", tuple(candidate.removed_atoms)),
        ("schema_version", "canonical_non_stereo_edit.v1"),
    )
    edit = MaterializedEditV2(str(parent_identifier), candidate, site, insert, residual, script)
    return DecodeResultV2(vector, edit)
