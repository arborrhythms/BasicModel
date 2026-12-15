"""Bounded input features for the ordinary grammar controller's MLP.

No interpreter, learned policy, memory or executor lives here. References are
alpha-renamed before categorical metadata is encoded: allocator magnitudes and
namespace spellings cannot supply arithmetic or cross-row information.
"""
import json

import torch
from torch.nn import functional as F

METADATA_BYTES = 64
# One polarity, then binding/scope bytes: eight bits + occupancy per byte
# and one overflow bit per field. No grammatical-mode coordinates remain.
METADATA_WIDTH = 1 + 2 * (9 * METADATA_BYTES + 1)
_BYTE_FEATURES = tuple(tuple((byte >> bit) & 1 for bit in range(8)) + (1,)
                       for byte in range(256))


def context_width(width):
    return 9 * width + 15 + 3 * METADATA_WIDTH + 2 * (3 * width + 7) + 3 * width + 7


def semantic_metadata(meanings):
    """Polarity and bounded, ordered binding/scope categorical bytes.

    Bytes are eight independent binary categories plus an occupancy bit, not
    a scalar ordinal. Each field has an explicit overflow bit. Native typed
    references become local aliases, seeded by the nine canonical roles; this
    retains binding equality and structure without exposing address values.
    """
    aliases = {}

    def address(value):
        if value not in aliases:
            aliases[value] = len(aliases)
        return ('reference', value[0], aliases[value])

    def freeze(value, depth=0):
        if depth > 16:
            return ('depth_limit',)
        if isinstance(value, tuple):
            if (value and isinstance(value[0], str)
                    and value[0] in ('sym', 'ltm', 'thought', 'constituent')):
                return address(value)
            return tuple(freeze(item, depth + 1) for item in value[:64])
        return value

    for meaning in meanings:
        for ref in meaning.role_refs:
            if ref is not None:
                address(ref)

    def field(value):
        raw = json.dumps(freeze(value), ensure_ascii=False,
                         separators=(',', ':')).encode('utf-8')
        # Address aliasing and JSON are native metadata work. Materialize
        # their exact categorical bits once instead of issuing tensor
        # writes and a small host-to-device copy for every byte.
        values = [bit for byte in raw[:METADATA_BYTES] for bit in _BYTE_FEATURES[byte]]
        values.extend([0] * (9 * max(0, METADATA_BYTES - len(raw))))
        values.append(len(raw) > METADATA_BYTES)
        return values

    if not meanings:
        return ()
    rows = [[meaning.polarity] +
        field(tuple(item for item in meaning.bindings if not (
            isinstance(item, tuple) and len(item) == 2 and item[0] in
            ('_evidence_pair', '_open_references', '_thought_witnesses', '_chunk_when',
             '_producing_operation', '_query_relation', '_query_exclude',
             '_formation_records', '_formation_reason', '_reference_mentions',
             '_reference_sites', '_unresolved_operands', '_intuition_terms',
             '_intuition_selected', '_intuition_field', '_intuition_firings')))) + field(meaning.scope)
        for meaning in meanings]
    like = meanings[0].roles
    if all(m.roles.device == like.device and m.roles.dtype == like.dtype for m in meanings):
        return like.new_tensor(rows).unbind()
    return tuple(m.roles.new_tensor(row) for m, row in zip(meanings, rows))


def attend_meanings(query, records, *, incomplete=False, reader=None, work=None, space_id=1):
    """Attention over detached, actually observed full role payloads.

    Records contain (meaning, signed evidence). The query remains live; no
    desired answer or current training target is accepted by this interface.
    """
    width = int(query.roles.shape[-1])
    if not records:
        empty = query.roles.new_zeros(3 * width + 7)
        empty[-1] = float(incomplete)
        return empty
    keys, values = [], []
    for meaning, trust in records:
        if meaning.roles.shape[-1] != width:
            raise ValueError('thought memory and request must have the same full width')
        roles = meaning.roles.detach().to(query.roles)
        mask = meaning.role_mask.to(roles)
        roles = roles * mask[:, None]
        keys.append(roles.reshape(-1))
        trust_t = (trust.detach().to(device=roles.device, dtype=roles.dtype)
                   if torch.is_tensor(trust) else roles.new_tensor(float(trust)))
        tail = torch.stack((
            roles.new_tensor(float(meaning.polarity)),
            trust_t,
            roles.new_tensor(1.),
            roles.new_tensor(float(incomplete)),
        ))
        values.append(torch.cat((roles.reshape(-1), mask, tail)))
    keys = torch.stack(keys)
    q = (query.roles * query.role_mask.to(query.roles)[:, None]).reshape(-1)
    scores = F.normalize(keys, dim=-1) @ F.normalize(q, dim=0)
    result = torch.softmax(scores, dim=0) @ torch.stack(values)
    if reader is not None:
        observation = reader(concept_q=q[None], symbol_q=None,
            spaces=[dict(id=space_id, keys=keys)], work=None if work is None else (work,))
        if observation is not None:
            # Only semantic content is consumed. Occupancy, evidence and the
            # incomplete flag retain their original measured meanings.
            result = torch.cat((reader.consume(result[None, :3*width],
                observation['content'])[0], result[3*width:]))
    return result
