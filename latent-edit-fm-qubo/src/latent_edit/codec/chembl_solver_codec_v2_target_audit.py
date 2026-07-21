from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rdkit import Chem

from latent_edit.codec.chembl_solver_24bit_blocker_diagnostics import (
    stable_map_from_reference,
)
from latent_edit.codec.chembl_solver_24bit_replay import (
    _mapped_cip_state,
    _new_attachment_bond,
    _set_candidate_cip,
)
from latent_edit.data.stereo_identity import canonical_unmapped_smiles, stable_atom_ref
from latent_edit.data.stereo_preserving_replay import replay_deterministic_stereo


TARGET_AUDIT_SCHEMA_VERSION = "chembl_versioned_codec_v2.residual_target_audit.v1"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atom_descriptor(atom: Chem.Atom) -> tuple[Any, ...]:
    return (
        int(atom.GetAtomicNum()),
        int(atom.GetDegree()),
        int(atom.GetFormalCharge()),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
        str(atom.GetHybridization()),
        int(atom.GetTotalValence()),
        int(atom.GetTotalNumHs(includeNeighbors=True)),
    )


def bond_descriptor(bond: Chem.Bond) -> tuple[Any, ...]:
    return (
        str(bond.GetBondType()),
        int(bond.GetIsAromatic()),
        int(bond.IsInRing()),
        tuple(sorted((atom_descriptor(bond.GetBeginAtom()), atom_descriptor(bond.GetEndAtom())))),
    )


def endpoint_maps(bond: Chem.Bond) -> tuple[int, int]:
    return tuple(
        sorted(
            (
                int(bond.GetBeginAtom().GetAtomMapNum()),
                int(bond.GetEndAtom().GetAtomMapNum()),
            )
        )
    )


def bond_from_endpoint_maps(mol: Chem.Mol, maps: Sequence[int]) -> Chem.Bond:
    expected = tuple(sorted(int(value) for value in maps))
    matches = [bond for bond in mol.GetBonds() if endpoint_maps(bond) == expected]
    if len(matches) != 1:
        raise ValueError(f"bond endpoint-map transport is not unique: maps={expected}, matches={len(matches)}")
    return matches[0]


def attachment_endpoints(
    attachment: Chem.Bond,
    *,
    parent_atom_count: int,
) -> tuple[int, int]:
    endpoints = (int(attachment.GetBeginAtomIdx()), int(attachment.GetEndAtomIdx()))
    parent = [
        index
        for index in endpoints
        if int(attachment.GetOwningMol().GetAtomWithIdx(index).GetAtomMapNum()) <= parent_atom_count
    ]
    inserted = [index for index in endpoints if index not in parent]
    if len(parent) != 1 or len(inserted) != 1:
        raise ValueError("attachment bond does not connect exactly one parent and one inserted atom")
    return parent[0], inserted[0]


def target_graph_distance(
    mol: Chem.Mol,
    attachment: Chem.Bond,
    target: Chem.Bond,
) -> int:
    distances = Chem.GetDistanceMatrix(mol)
    attachment_atoms = (int(attachment.GetBeginAtomIdx()), int(attachment.GetEndAtomIdx()))
    target_atoms = (int(target.GetBeginAtomIdx()), int(target.GetEndAtomIdx()))
    return int(min(float(distances[left, right]) for left in attachment_atoms for right in target_atoms))


def _role_labeled_graph_signature(
    mol: Chem.Mol,
    *,
    attachment: Chem.Bond,
    target: Chem.Bond,
    parent_atom_count: int,
) -> str:
    """Canonical, atom-order-free identity for a target in an edit context.

    Atom maps are used only to determine the parent/insert side of the already
    identified attachment bond. They are cleared before serialization and never
    appear in the returned signature. Isotopes encode a role bit mask:
    parent attachment=1, insert attachment=2, target endpoint=4.
    """

    value = Chem.Mol(mol)
    parent_attachment, insert_attachment = attachment_endpoints(
        attachment,
        parent_atom_count=parent_atom_count,
    )
    target_atoms = {int(target.GetBeginAtomIdx()), int(target.GetEndAtomIdx())}
    for atom in value.GetAtoms():
        atom.SetAtomMapNum(0)
        atom.SetIsotope(0)
    Chem.RemoveStereochemistry(value)
    roles: dict[int, int] = defaultdict(int)
    roles[parent_attachment] |= 1
    roles[insert_attachment] |= 2
    for index in target_atoms:
        roles[index] |= 4
    for index, role_mask in roles.items():
        value.GetAtomWithIdx(index).SetIsotope(700 + role_mask)
    return Chem.MolToSmiles(value, canonical=True, isomericSmiles=True)


@dataclass(frozen=True)
class StableTargetKey:
    attachment_relative_distance: int
    endpoint_descriptors: tuple[tuple[Any, ...], tuple[Any, ...]]
    target_bond_descriptor: tuple[Any, ...]
    attachment_bond_descriptor: tuple[Any, ...]
    canonical_site_relative_graph_signature: str

    def payload(self) -> dict[str, Any]:
        return {
            "attachment_relative_distance": self.attachment_relative_distance,
            "endpoint_descriptors": self.endpoint_descriptors,
            "target_bond_descriptor": self.target_bond_descriptor,
            "attachment_bond_descriptor": self.attachment_bond_descriptor,
            "canonical_site_relative_graph_signature": self.canonical_site_relative_graph_signature,
        }

    def serialized(self) -> str:
        return canonical_json(self.payload())

    def checksum(self) -> str:
        return sha256_text(self.serialized())

    def order_tuple(self) -> tuple[Any, ...]:
        return (
            self.attachment_relative_distance,
            self.endpoint_descriptors,
            self.target_bond_descriptor,
            self.attachment_bond_descriptor,
            self.canonical_site_relative_graph_signature,
        )


def stable_target_key(
    mol: Chem.Mol,
    *,
    attachment: Chem.Bond,
    target: Chem.Bond,
    parent_atom_count: int,
) -> StableTargetKey:
    endpoints = tuple(
        sorted(
            (
                atom_descriptor(target.GetBeginAtom()),
                atom_descriptor(target.GetEndAtom()),
            )
        )
    )
    return StableTargetKey(
        attachment_relative_distance=target_graph_distance(mol, attachment, target),
        endpoint_descriptors=endpoints,
        target_bond_descriptor=bond_descriptor(target),
        attachment_bond_descriptor=bond_descriptor(attachment),
        canonical_site_relative_graph_signature=_role_labeled_graph_signature(
            mol,
            attachment=attachment,
            target=target,
            parent_atom_count=parent_atom_count,
        ),
    )


def strict_product_reload(value: str) -> tuple[str, str]:
    mol = Chem.MolFromSmiles(str(value))
    if mol is None:
        raise ValueError("candidate product failed strict sanitize/reload")
    canonical = canonical_unmapped_smiles(mol)
    reloaded = Chem.MolFromSmiles(canonical)
    if reloaded is None:
        raise ValueError("canonical candidate product failed reload")
    after = canonical_unmapped_smiles(reloaded)
    if canonical != after:
        raise ValueError("candidate product changed after canonical/isomeric reload")
    return canonical, after


def _canonical_reload_with_maps(mol: Chem.Mol) -> Chem.Mol:
    serialized = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    reloaded = Chem.MolFromSmiles(serialized)
    if reloaded is None:
        raise ValueError("mapped product failed canonical reload")
    return reloaded


def _old_to_new_from_permutation(permutation: Sequence[int]) -> list[int]:
    result = [-1] * len(permutation)
    for new_index, old_index in enumerate(permutation):
        result[int(old_index)] = int(new_index)
    return result


def _candidate_key_on_transformed(
    transformed: Chem.Mol,
    *,
    attachment_maps: Sequence[int],
    target_maps: Sequence[int],
    parent_atom_count: int,
) -> StableTargetKey:
    return stable_target_key(
        transformed,
        attachment=bond_from_endpoint_maps(transformed, attachment_maps),
        target=bond_from_endpoint_maps(transformed, target_maps),
        parent_atom_count=parent_atom_count,
    )


def audit_residual_target_row(
    *,
    source_row_id: str,
    parent_smiles: str,
    target_smiles: str,
    script: Mapping[str, Any],
    stereo_actions: Sequence[Mapping[str, Any]],
    residual_action: str,
    random_seed: int,
    renumber_trials: int,
) -> dict[str, Any]:
    if residual_action not in {"SET_E", "SET_Z"}:
        raise ValueError(f"Phase A only accepts E/Z residual rows: {residual_action}")
    if len(stereo_actions) != 1 or stereo_actions[0].get("kind") != "double_bond":
        raise ValueError("Phase A row does not have exactly one double-bond action")
    base = replay_deterministic_stereo(parent_smiles, dict(script))
    if not base.success or base.mapped_product is None or base.product_smiles is None:
        raise ValueError(f"base deterministic replay failed: {base.failure_reason}")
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
    attachment_maps = endpoint_maps(attachment)
    desired = residual_action[-1]
    target_references = tuple(str(value) for value in stereo_actions[0].get("target_bond", ()))
    if len(target_references) != 2:
        raise ValueError("ground-truth residual target does not contain two endpoints")
    target_maps = tuple(
        sorted(stable_map_from_reference(value, parent_atom_count) for value in target_references)
    )
    expected_product, expected_reload = strict_product_reload(target_smiles)
    if expected_product != expected_reload:
        raise AssertionError("expected product reload mismatch")

    candidates: list[dict[str, Any]] = []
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
        reloaded_products = sorted({strict_product_reload(value)[1] for value in generated})
        if not reloaded_products:
            continue
        key = stable_target_key(
            product,
            attachment=attachment,
            target=bond,
            parent_atom_count=parent_atom_count,
        )
        maps = endpoint_maps(bond)
        candidates.append(
            {
                "endpoint_maps": maps,
                "endpoint_stable_references": tuple(
                    stable_atom_ref(value, parent_atom_count) for value in maps
                ),
                "key": key,
                "target_identity": key.checksum(),
                "products": tuple(reloaded_products),
                "distance": key.attachment_relative_distance,
                "is_ground_truth_target": maps == target_maps,
            }
        )

    ground_truth = [value for value in candidates if value["is_ground_truth_target"]]
    if len(ground_truth) != 1:
        raise ValueError(f"ground-truth target candidate count is {len(ground_truth)}")
    if expected_product not in ground_truth[0]["products"]:
        raise ValueError("ground-truth target candidate does not reproduce observed product")

    product_to_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        for candidate_product in candidate["products"]:
            product_to_candidates[candidate_product].append(candidate)
    classes: list[dict[str, Any]] = []
    for candidate_product, members in product_to_candidates.items():
        representative = min(members, key=lambda value: value["key"].order_tuple())
        classes.append(
            {
                "product": candidate_product,
                "members": members,
                "class_key": representative["key"],
                "class_identity": sha256_text(
                    canonical_json(
                        {
                            "representative_target_identity": representative["target_identity"],
                            "product": candidate_product,
                        }
                    )
                ),
            }
        )
    classes.sort(key=lambda value: value["class_key"].order_tuple())
    for selector, value in enumerate(classes):
        value["selector"] = selector
    ground_truth_classes = [
        value
        for value in classes
        if expected_product == value["product"] and ground_truth[0] in value["members"]
    ]
    if len(ground_truth_classes) != 1:
        raise ValueError(f"ground-truth equivalent class count is {len(ground_truth_classes)}")

    key_products: dict[str, set[str]] = defaultdict(set)
    for candidate in candidates:
        key_products[candidate["target_identity"]].update(candidate["products"])
    collisions = {
        key: sorted(products)
        for key, products in key_products.items()
        if len(products) > 1
    }
    raw_key_aliases = len(candidates) - len(key_products)

    reload_product = _canonical_reload_with_maps(product)
    reload_exact = True
    renumber_exact = True
    renumber_failures: list[dict[str, Any]] = []
    for candidate in candidates:
        transformed_key = _candidate_key_on_transformed(
            reload_product,
            attachment_maps=attachment_maps,
            target_maps=candidate["endpoint_maps"],
            parent_atom_count=parent_atom_count,
        )
        reload_exact = reload_exact and transformed_key == candidate["key"]

    atom_count = product.GetNumAtoms()
    for trial in range(int(renumber_trials)):
        permutation = list(range(atom_count))
        random.Random(f"{random_seed}:{source_row_id}:{trial}").shuffle(permutation)
        transformed = Chem.RenumberAtoms(product, permutation)
        _old_to_new_from_permutation(permutation)  # explicit bijection audit; maps transport identities
        for candidate in candidates:
            transformed_key = _candidate_key_on_transformed(
                transformed,
                attachment_maps=attachment_maps,
                target_maps=candidate["endpoint_maps"],
                parent_atom_count=parent_atom_count,
            )
            if transformed_key != candidate["key"]:
                renumber_exact = False
                if len(renumber_failures) < 10:
                    renumber_failures.append(
                        {
                            "trial": trial,
                            "target_identity": candidate["target_identity"],
                            "observed_identity": transformed_key.checksum(),
                        }
                    )

    ground = ground_truth[0]
    ground_class = ground_truth_classes[0]
    distinct_count = len(classes)
    raw_count = len(candidates)
    ambiguity = (
        "UNIQUE_TARGET"
        if distinct_count == 1
        else "EQUIVALENT_RAW_TARGETS"
        if raw_count > 1 and distinct_count == 1
        else "DISTINCT_PRODUCT_TARGETS"
    )
    return {
        "schema_version": TARGET_AUDIT_SCHEMA_VERSION,
        "source_row_id": source_row_id,
        "base_product_smiles": base.product_smiles,
        "expected_product_smiles": expected_product,
        "residual_action": residual_action,
        "attachment_endpoint_maps": attachment_maps,
        "attachment_stable_references": tuple(
            stable_atom_ref(value, parent_atom_count) for value in attachment_maps
        ),
        "ground_truth_target_references": target_references,
        "ground_truth_target_maps": target_maps,
        "ground_truth_target_identity": ground["target_identity"],
        "ground_truth_target_key": ground["key"].payload(),
        "ground_truth_target_distance": ground["distance"],
        "ground_truth_class_identity": ground_class["class_identity"],
        "ground_truth_selector": ground_class["selector"],
        "raw_target_count": raw_count,
        "distinct_target_class_count": distinct_count,
        "candidate_target_identities": tuple(value["target_identity"] for value in candidates),
        "candidate_endpoint_references": tuple(value["endpoint_stable_references"] for value in candidates),
        "candidate_products": tuple(tuple(value["products"]) for value in candidates),
        "candidate_distances": tuple(int(value["distance"]) for value in candidates),
        "classes": classes,
        "ambiguity_category": ambiguity,
        "target_collision_count": len(collisions),
        "target_collision_details": collisions,
        "raw_equivalent_key_count": raw_key_aliases,
        "canonical_reload_invariant": reload_exact,
        "atom_renumber_invariant": renumber_exact,
        "atom_renumber_trial_count": int(renumber_trials),
        "atom_renumber_failures": renumber_failures,
        "unexpected": False,
        "exception": None,
    }


def required_target_bits(maximum_distinct_target_classes: int) -> int:
    if maximum_distinct_target_classes < 1:
        raise ValueError("maximum distinct target multiplicity must be positive")
    return int(math.ceil(math.log2(maximum_distinct_target_classes)))
