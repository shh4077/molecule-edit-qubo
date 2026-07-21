from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping

from rdkit import Chem

from latent_edit.codec.chembl_solver_24bit_replay import (
    _mapped_cip_state,
    _new_attachment_bond,
    _set_candidate_cip,
)
from latent_edit.codec.chembl_solver_codec_v2_target_audit import (
    StableTargetKey,
    endpoint_maps,
    stable_target_key,
    strict_product_reload,
)
from latent_edit.data.stereo_identity import stable_atom_ref
from latent_edit.data.stereo_preserving_replay import replay_deterministic_stereo


@dataclass(frozen=True)
class ResidualTargetMemberV2:
    target_identity: str
    endpoint_maps: tuple[int, int]
    endpoint_stable_references: tuple[str, str]
    key: StableTargetKey
    products: tuple[str, ...]


@dataclass(frozen=True)
class ResidualTargetClassV2:
    selector: int
    class_identity: str
    canonical_product: str
    representative_key: StableTargetKey
    members: tuple[ResidualTargetMemberV2, ...]


@dataclass(frozen=True)
class ResidualTargetContextV2:
    parent_smiles: str
    script: Mapping[str, Any]
    action: str
    base_product_smiles: str
    parent_atom_count: int
    attachment_endpoint_maps: tuple[int, int] | None
    classes: tuple[ResidualTargetClassV2, ...]

    @property
    def target_class_count(self) -> int:
        return len(self.classes)


def _class_identity(product: str, representative: ResidualTargetMemberV2) -> str:
    payload = f"{representative.target_identity}\t{product}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_residual_target_context_v2(
    parent_smiles: str,
    script: Mapping[str, Any],
    action: str,
) -> ResidualTargetContextV2:
    if action not in {"NONE", "SET_E", "SET_Z"}:
        raise ValueError(f"unsupported residual action: {action}")
    base = replay_deterministic_stereo(parent_smiles, dict(script))
    if not base.success or base.mapped_product is None or base.product_smiles is None:
        raise ValueError(f"base deterministic replay failed: {base.failure_reason}")
    base_product = strict_product_reload(base.product_smiles)[1]
    if action == "NONE":
        return ResidualTargetContextV2(
            parent_smiles=str(parent_smiles),
            script=dict(script),
            action=action,
            base_product_smiles=base_product,
            parent_atom_count=int(base.parent_atom_count),
            attachment_endpoint_maps=None,
            classes=(),
        )

    product = Chem.Mol(base.mapped_product)
    parent_atom_count = int(base.parent_atom_count)
    core_map = int(str(script["attachment_atom"]).split(":", 1)[1])
    attachment = _new_attachment_bond(
        product,
        parent_atom_count=parent_atom_count,
        core_map=core_map,
    )
    if attachment is None:
        raise ValueError("new parent-insert attachment bond is not uniquely identifiable")
    desired = action[-1]
    members: list[ResidualTargetMemberV2] = []
    for bond in product.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        bond_index = int(bond.GetIdx())
        if _mapped_cip_state(product, bond_index) == desired:
            continue
        generated = _set_candidate_cip(
            product,
            bond_index=bond_index,
            desired=desired,
            parent_atom_count=parent_atom_count,
        )
        candidate_products = tuple(sorted({strict_product_reload(value)[1] for value in generated}))
        if not candidate_products:
            continue
        key = stable_target_key(
            product,
            attachment=attachment,
            target=bond,
            parent_atom_count=parent_atom_count,
        )
        maps = endpoint_maps(bond)
        members.append(
            ResidualTargetMemberV2(
                target_identity=key.checksum(),
                endpoint_maps=maps,
                endpoint_stable_references=tuple(
                    stable_atom_ref(value, parent_atom_count) for value in maps
                ),
                key=key,
                products=candidate_products,
            )
        )

    product_members: dict[str, list[ResidualTargetMemberV2]] = defaultdict(list)
    for member in members:
        for candidate_product in member.products:
            product_members[candidate_product].append(member)
    raw_classes: list[tuple[StableTargetKey, str, tuple[ResidualTargetMemberV2, ...]]] = []
    for candidate_product, values in product_members.items():
        ordered_members = tuple(sorted(values, key=lambda value: value.key.order_tuple()))
        raw_classes.append((ordered_members[0].key, candidate_product, ordered_members))
    raw_classes.sort(key=lambda value: value[0].order_tuple())
    classes = tuple(
        ResidualTargetClassV2(
            selector=selector,
            class_identity=_class_identity(candidate_product, values[0]),
            canonical_product=candidate_product,
            representative_key=key,
            members=values,
        )
        for selector, (key, candidate_product, values) in enumerate(raw_classes)
    )
    if len(classes) > 6:
        raise ValueError(f"observed target class count exceeds Phase A maximum: {len(classes)}")
    return ResidualTargetContextV2(
        parent_smiles=str(parent_smiles),
        script=dict(script),
        action=action,
        base_product_smiles=base_product,
        parent_atom_count=parent_atom_count,
        attachment_endpoint_maps=endpoint_maps(attachment),
        classes=classes,
    )


def selector_for_observed_product_v2(
    context: ResidualTargetContextV2,
    observed_product_smiles: str,
) -> int:
    expected = strict_product_reload(observed_product_smiles)[1]
    if context.action == "NONE":
        if expected != context.base_product_smiles:
            raise ValueError("NONE residual context does not reproduce observed product")
        return 0
    matches = [value.selector for value in context.classes if value.canonical_product == expected]
    if len(matches) != 1:
        raise ValueError(f"observed product target class count is {len(matches)}")
    return int(matches[0])


def apply_residual_selector_v2(
    context: ResidualTargetContextV2,
    selector: int,
) -> str:
    value = int(selector)
    if context.action == "NONE":
        if value != 0:
            raise ValueError("NONE action requires canonical target selector 000")
        return context.base_product_smiles
    if value < 0 or value >= len(context.classes):
        raise ValueError(
            f"residual target selector out of range: selector={value}, target_class_count={len(context.classes)}"
        )
    return strict_product_reload(context.classes[value].canonical_product)[1]
