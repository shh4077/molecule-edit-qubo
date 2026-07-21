from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from typing import Any, Sequence

from rdkit import Chem

from latent_edit.codec.chembl_solver_24bit_codec import (
    CodecContractError,
    CodecErrorCode,
    SiteSelection24,
)
from latent_edit.data.chembl_ae_dataset import SiteCandidate
from latent_edit.data.parent_local_site_ordering import (
    CandidateChemicalKey,
    OrderedCandidate,
    _candidate_indices,
    _map_cleared_molecule,
    candidate_chemical_key,
)


@dataclass(frozen=True)
class CanonicalTransportSiteKeyV2:
    """Invariant orbit of every frozen v1 key reachable by automorphism."""

    frozen_v1_key_orbit: tuple[tuple[Any, ...], ...]

    def as_tuple(self) -> tuple[Any, ...]:
        return self.frozen_v1_key_orbit

    def serialized(self) -> str:
        return json.dumps(self.frozen_v1_key_orbit, sort_keys=True, separators=(",", ":"))

    def checksum(self) -> str:
        return hashlib.sha256(self.serialized().encode("utf-8")).hexdigest()

    def contains_frozen_v1_key(self, value: CandidateChemicalKey) -> bool:
        return value.as_tuple() in self.frozen_v1_key_orbit

    @property
    def orbit_size(self) -> int:
        return len(self.frozen_v1_key_orbit)


def _canonical_transport_keys(
    parent: str | Chem.Mol,
    candidates: Sequence[SiteCandidate],
) -> tuple[Any, ...]:
    """Return each frozen v1-key orbit across graph-isomorphic transport.

    The existing v1 key fields are preserved exactly. Automorphisms are used
    only to transport each directed cut into one canonical parent graph. No
    atom/bond index, map number, or new chemical tie-break enters the key.
    Orbit-equivalent candidates deliberately remain chemically equivalent;
    their raw array position is not promoted into a semantic site identity.
    """

    mol = _map_cleared_molecule(parent)
    canonical_mol = Chem.MolFromSmiles(
        Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    )
    if canonical_mol is None:
        raise ValueError("canonical parent failed to reload")
    matches = mol.GetSubstructMatches(
        canonical_mol,
        uniquify=False,
        useChirality=True,
        maxMatches=1000,
    )
    if not matches:
        raise ValueError("canonical parent is not graph-isomorphic to input parent")
    inverses = [
        {int(target): int(query) for query, target in enumerate(match)}
        for match in matches
    ]
    result: list[Any] = []
    for candidate in candidates:
        core, boundary, removed = _candidate_indices(mol, candidate)
        keys = []
        for inverse in inverses:
            if not all(index in inverse for index in (core, boundary, *removed)):
                continue
            transported = replace(
                candidate,
                attachment_atom=f"parent:{inverse[core] + 1}",
                removed_atoms=tuple(
                    f"parent:{index + 1}"
                    for index in sorted(inverse[value] for value in removed)
                ),
            )
            try:
                keys.append(candidate_chemical_key(canonical_mol, transported))
            except Exception:
                continue
        if not keys:
            raise ValueError("candidate could not be transported to canonical parent graph")
        result.append(
            CanonicalTransportSiteKeyV2(
                tuple(sorted({value.as_tuple() for value in keys}))
            )
        )
    return tuple(result)


@lru_cache(maxsize=150_000)
def _ordered_string_parent(
    parent: str,
    candidates: tuple[SiteCandidate, ...],
) -> tuple[OrderedCandidate, ...]:
    return _order_uncached(parent, candidates)


def _order_uncached(
    parent: str | Chem.Mol,
    candidates: Sequence[SiteCandidate],
) -> tuple[OrderedCandidate, ...]:
    if not candidates:
        raise ValueError("v2 parent-local ordering requires at least one candidate")
    keys = _canonical_transport_keys(parent, candidates)
    values = [(position, candidate, keys[position]) for position, candidate in enumerate(candidates)]
    values.sort(key=lambda value: value[2].as_tuple())
    return tuple(
        OrderedCandidate(
            candidate=candidate,
            original_position=position,
            slot=slot,
            chemical_key=key,
            equivalent_group=f"equiv-{key.checksum()}",
        )
        for slot, (position, candidate, key) in enumerate(values)
    )


def order_parent_local_candidates_v2(
    parent: str | Chem.Mol,
    candidates: Sequence[SiteCandidate],
) -> tuple[OrderedCandidate, ...]:
    if isinstance(parent, str):
        return _ordered_string_parent(str(parent), tuple(candidates))
    return _order_uncached(parent, candidates)


def ordering_signature_v2(ordered: Sequence[OrderedCandidate]) -> str:
    payload = "\n".join(
        f"{value.slot}\t{value.equivalent_group}\t{value.candidate.signature}"
        for value in ordered
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def encode_site_v2(
    parent: str | Chem.Mol,
    candidates: Sequence[SiteCandidate],
    target_site: str,
) -> SiteSelection24:
    if not candidates:
        raise CodecContractError(CodecErrorCode.SITE_TARGET_NOT_FOUND, "parent has no site candidates")
    if len(candidates) > 7:
        raise CodecContractError(CodecErrorCode.SITE_CANDIDATE_OVERFLOW, f"candidate_count={len(candidates)}")
    ordered = order_parent_local_candidates_v2(parent, candidates)
    matches = [
        value
        for value in ordered
        if value.candidate.signature == str(target_site) or value.candidate.site_id == str(target_site)
    ]
    if not matches:
        raise CodecContractError(CodecErrorCode.SITE_TARGET_NOT_FOUND, str(target_site))
    if len(matches) != 1:
        raise CodecContractError(CodecErrorCode.SITE_TARGET_AMBIGUOUS, str(target_site))
    selected = matches[0]
    bits = tuple(1 if position == selected.slot else 0 for position in range(7))
    return SiteSelection24(
        slot_index=int(selected.slot),
        candidate_count=len(ordered),
        canonical_site_identifier=selected.candidate.signature,
        site_ordering_signature=ordering_signature_v2(ordered),
        bits=bits,
    )


def decode_site_v2(
    parent: str | Chem.Mol,
    candidates: Sequence[SiteCandidate],
    values: Sequence[Any],
) -> tuple[SiteSelection24, SiteCandidate]:
    bits = tuple(int(value) for value in values)
    if len(bits) != 7:
        raise CodecContractError(CodecErrorCode.INVALID_BIT_LENGTH, f"site bits={len(bits)}")
    if any(value not in (0, 1) for value in bits):
        raise CodecContractError(CodecErrorCode.NON_BINARY_BIT_VALUE, str(bits))
    if sum(bits) == 0:
        raise CodecContractError(CodecErrorCode.SITE_NO_ACTIVE, "site vector is all zero")
    if sum(bits) > 1:
        raise CodecContractError(CodecErrorCode.SITE_MULTIPLE_ACTIVE, f"active_count={sum(bits)}")
    if not candidates:
        raise CodecContractError(CodecErrorCode.SITE_TARGET_NOT_FOUND, "parent has no site candidates")
    if len(candidates) > 7:
        raise CodecContractError(CodecErrorCode.SITE_CANDIDATE_OVERFLOW, f"candidate_count={len(candidates)}")
    ordered = order_parent_local_candidates_v2(parent, candidates)
    active = bits.index(1)
    if active >= len(ordered):
        raise CodecContractError(
            CodecErrorCode.SITE_SLOT_OUT_OF_RANGE,
            f"active_slot={active}, candidate_count={len(ordered)}",
        )
    selected = ordered[active]
    return (
        SiteSelection24(
            slot_index=active,
            candidate_count=len(ordered),
            canonical_site_identifier=selected.candidate.signature,
            site_ordering_signature=ordering_signature_v2(ordered),
            bits=bits,
        ),
        selected.candidate,
    )
