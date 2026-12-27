"""One immutable trial value shared by reconstruction and answer readers."""
from dataclasses import dataclass, fields
import torch
from torch import nn
from torch.nn import functional as F


def unique_seen_rows(candidates, capacity):
    """Sorted distinct opening observations per page, padded with -1."""
    if not candidates.shape[1]:
        return candidates.new_full((len(candidates), 1), -1)
    pad = torch.iinfo(candidates.dtype).max
    rows = candidates.masked_fill(candidates < 0, pad).sort(1).values
    repeated = rows[:, 1:] == rows[:, :-1]
    rows = rows.masked_fill(F.pad(repeated, (1, 0)), pad).sort(1).values
    if rows.shape[1] > capacity:
        torch._assert_async((rows[:, capacity] == pad).all(),
                            'registered sentence exceeds constructed seen capacity')
        rows = rows[:, :capacity]
    return rows.masked_fill(rows == pad, -1)


def bounded_seen_rows(own_rows, activated, activated_scores, capacity, n_rows):
    """Retain every distinct sentence word plus the strongest opened concepts up to ``capacity``."""
    own_unique = unique_seen_rows(own_rows, capacity)
    if activated is None or activated.shape[1] == 0:
        return F.pad(own_unique, (0, capacity - own_unique.shape[1]), value=-1)
    B = own_unique.shape[0]
    ev = activated_scores.new_full((B, n_rows + 1), -torch.inf)
    in_bounds = (activated >= 0) & (activated < n_rows)
    idx = torch.where(in_bounds, activated, n_rows)
    val = torch.where(in_bounds, activated_scores, -torch.inf)
    ev.scatter_reduce_(1, idx, val, reduce="amax", include_self=True)
    own_in_bounds = (own_unique >= 0) & (own_unique < n_rows)
    ev.scatter_(1, torch.where(own_in_bounds, own_unique, n_rows), -torch.inf)
    k = min(capacity, n_rows)
    if k > 0:
        top_vals, top_rows = ev[:, :n_rows].topk(k, dim=1, sorted=True)
        top_rows = torch.where(torch.isfinite(top_vals), top_rows, -1)
        merged = torch.cat((own_unique, top_rows), 1)
    else:
        merged = own_unique
    order = (merged < 0).to(torch.long).argsort(dim=1, stable=True)
    compacted = merged.gather(1, order)
    if compacted.shape[1] < capacity:
        compacted = F.pad(compacted, (0, capacity - compacted.shape[1]), value=-1)
    return compacted[:, :capacity]


def primed_selection(seen, heat, capacity, limit):
    """Append the strongest additional rows after the fixed seats for seen symbols."""
    selected = F.pad(seen, (0, capacity - seen.shape[1]), value=-1)
    k = min(limit, heat.shape[1])
    if not k:
        return selected, selected >= 0
    # All padding writes land beyond the inventory. Repeated writes put the
    # same value there, including on a page with no lexical observations.
    scores = F.pad(heat.masked_fill(heat <= 1, -torch.inf), (0, 1), value=-torch.inf)
    scores.scatter_(1, seen.masked_fill(seen < 0, heat.shape[1]), -torch.inf)
    values, extra = scores[:, :-1].contiguous().topk(k, dim=1, sorted=True)
    extra = torch.where(torch.isfinite(values), extra, -1)
    return torch.cat((selected, extra), 1), F.pad(selected >= 0, (0, k))


def readback_scores(leaf, codes, priming, *, percept_width=None, meaning_start=None):
    """Read native surface identity by scale-free perceptual cosine and priming.

    Generic field callers without a perceptual band retain their signed
    activation times cosine score. For a non-unit code c the least-squares
    activation is (leaf.c)/(c.c). Multiplying it by the signed cosine preserves
    an excluded word's identity without assuming a unit code. A zero code has
    no direction and scores zero. The codes and the recovered leaf stay live.
    """
    if meaning_start is not None:
        # Both positive symbols share one signless form. Neither lane is
        # evidence about which word this is, and both/neither are not aliases.
        percept_width = meaning_start if percept_width is None else percept_width
    if percept_width is not None:
        # The sign is the leaf's activation, not its surface identity. On
        # native nonnegative percepts, absolute cosine reads either pole of
        # that identity without using code length or context as evidence.
        return F.cosine_similarity(leaf[:, None, :percept_width],
                                   codes[..., :percept_width], dim=-1).abs() * priming
    square = codes.square().sum(-1)
    nonzero = square > 0
    denominator = torch.where(nonzero, square, torch.ones_like(square))
    activation = (leaf[:, None] * codes).sum(-1) / denominator
    cosine = F.cosine_similarity(leaf[:, None], codes, dim=-1)
    return torch.where(nonzero, activation * cosine * priming, 0.)


@torch.no_grad()
def readback_decisions(words, counts, bank, active):
    """Code, priming, or exact tie, using the same leaves without re-decoding."""
    valid = bank.terminal_valid
    result = []
    for position in range(words.shape[1]):
        code = readback_scores(words[:, position], bank.codes, torch.ones_like(bank.weights),
                               percept_width=bank.percept_width, meaning_start=bank.meaning_start)
        weighted = readback_scores(words[:, position], bank.codes, bank.weights,
                                   percept_width=bank.percept_width, meaning_start=bank.meaning_start)
        code = code.masked_fill(~valid, -torch.inf)
        weighted = weighted.masked_fill(~valid, -torch.inf)
        for b in range(words.shape[0]):
            if not bool(active[b]) or position >= int(counts[b]) or not bool(valid[b].any()):
                continue
            winner, neutral = int(weighted[b].argmax()), int(code[b].argmax())
            code_ties = int(((code[b] == code[b].max()) & valid[b]).sum())
            weighted_ties = int(((weighted[b] == weighted[b].max()) & valid[b]).sum())
            decision = ('tie' if weighted_ties > 1 else
                        'priming' if code_ties > 1 or winner != neutral else 'code')
            result.append(dict(batch_row=b, position=position, decided_by=decision,
                winner_row=int(bank.rows[b, winner]), code_winner_row=int(bank.rows[b, neutral]),
                code_ties=code_ties, weighted_ties=weighted_ties,
                changed_winner=winner != neutral,
                winner_priming=float(bank.weights[b, winner]),
                winner_code_score=float(code[b, winner]), best_code_score=float(code[b].max())))
    return result


@dataclass(frozen=True)
class PrimedSymbols:
    rows: torch.Tensor
    codes: torch.Tensor
    weights: torch.Tensor
    own: torch.Tensor
    bytes: torch.Tensor | None
    byte_valid: torch.Tensor | None
    percept_width: int | None = None
    forms: torch.Tensor | None = None
    meaning_start: int | None = None
    normalize_reader: bool = False
    type_families: object = None
    form_wholes: object = None
    surface_present: torch.Tensor | None = None
    primitive_support: torch.Tensor | None = None
    verb_groups: torch.Tensor | None = None

    def __post_init__(self):
        # Each lexical table belongs to these candidate rows. WholeSpace's
        # structural bank is separate and is rebuilt by walk_bank after joins.
        for name in ('codes', 'weights', 'own', 'bytes', 'byte_valid',
                     'forms', 'surface_present', 'primitive_support', 'verb_groups'):
            table = getattr(self, name)
            if table is not None and table.shape[:self.rows.ndim] != self.rows.shape:
                raise ValueError(f'PrimedSymbols.{name} leading shape {tuple(table.shape[:self.rows.ndim])} '
                                 f'differs from rows {tuple(self.rows.shape)}')

    @property
    def valid(self):
        return self.rows >= 0

    @property
    def terminal_valid(self):
        """Only a row with a lexical realization can end a word walk."""
        present = self.surface_present
        if present is None:
            present = self.byte_valid.any(-1)
        return self.valid & present

    def reader_value(self, value, *, reference=None):
        """Shared snapshot scales retain an affine read, including the sum control.

        Each block uses one maximum norm over the frozen bank (all streams).
        Never normalize each composed root: that would make a mean nonlinear.
        """
        if not self.normalize_reader or self.meaning_start is None:
            return value
        reference = self.codes * self.valid[..., None] if reference is None else reference
        boundary = self.meaning_start
        result = []
        for start, end in ((0, boundary), (boundary, value.shape[-1])):
            block = reference[..., start:end].detach()
            scale = block.norm(dim=-1).amax().clamp_min(1.)
            result.append(value[..., start:end] / scale)
        return torch.cat(result, -1)


@dataclass(frozen=True)
class SentenceUnderstanding:
    root: torch.Tensor
    end_slots: torch.Tensor
    end_depth: torch.Tensor
    roots: torch.Tensor
    depths: torch.Tensor
    word_values: torch.Tensor
    word_rows: torch.Tensor
    word_valid: torch.Tensor
    primed: PrimedSymbols
    sentence: torch.Tensor
    constituents: torch.Tensor | None = None
    constituent_valid: torch.Tensor | None = None
    constituent_families: torch.Tensor | None = None
    percept_expected: torch.Tensor | None = None
    open_field: object | None = None
    extension: tuple = ()
    understanding_field: object | None = None
    meaning_root: torch.Tensor | None = None
    meaning_slots: torch.Tensor | None = None
    meaning_depth: torch.Tensor | None = None
    packed_parse: tuple | None = None
    scene_idea: torch.Tensor | None = None

    @property
    def idea_root(self):
        return self.root if self.meaning_root is None else self.meaning_root

    @property
    def idea_slots(self):
        return self.end_slots if self.meaning_slots is None else self.meaning_slots

    @property
    def idea_depth(self):
        return self.end_depth if self.meaning_depth is None else self.meaning_depth

    _FIELD_NAMES = ('root', 'end_slots', 'end_depth', 'roots', 'depths', 'word_values', 'word_rows',
                    'word_valid', 'primed', 'sentence', 'constituents', 'constituent_valid',
                    'constituent_families', 'percept_expected', 'open_field', 'extension',
                    'understanding_field', 'meaning_root', 'meaning_slots', 'meaning_depth', 'packed_parse', 'scene_idea')

    def reader_features(self, *, attention=None, live=False):
        """Fixed linear summaries with the selected training boundary.

        The numeric reader is affine in the root, end slots and echoic bank.
        Neither the compose journal nor original per-word values are evidence
        for an answer. The code/activation product is fixed at this boundary.
        """
        forms = self.primed.codes if self.primed.forms is None else self.primed.forms
        bank = (forms.detach() * self.primed.weights.detach()[..., None]
                * self.primed.valid[..., None]).sum(1)
        positions = torch.arange(self.idea_slots.shape[1], device=self.root.device)
        end = self.idea_slots * (positions[None] < self.idea_depth[:, None])[..., None]
        root = self.primed.reader_value(self.idea_root)
        end = self.primed.reader_value(end)
        bank = self.primed.reader_value(bank, reference=bank)
        from AttentionCredit import fixed_input
        value = torch.cat((root, end.flatten(1), bank), -1)
        return value if live else fixed_input(value, attention)

    def detached(self):
        from SentenceBoundary import detached
        return type(self)(**{name: detached(getattr(self, name))
                            if name in ('open_field', 'extension', 'understanding_field', 'packed_parse') or torch.is_tensor(getattr(self, name))
                            else getattr(self, name) for name in self._FIELD_NAMES})


class SentenceRecordReader(nn.Module):
    """Answer-owned affine reading of the rest of a concluded record."""
    def __init__(self, dimension, output_size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(int(output_size), 5*int(dimension)))

    def forward(self, record, *, attention=None, live=False):
        return F.linear(record.reader_features(attention=attention, live=live), self.weight)
