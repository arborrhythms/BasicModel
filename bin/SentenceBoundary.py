"""Cut completed sentence writes while preserving the batch perception graph."""
from dataclasses import fields, is_dataclass, replace
from types import MappingProxyType
import torch
from Meaning import ConceptualMeaning, frozen_metadata


def _stored_fields(value):
    """A dataclass's init fields as kept. A record that converts lazily on
    read (it defines ``_copy_with``) is read past its conversion; any other
    is read plainly, which a captured graph can trace."""
    names = [f.name for f in value.__dataclass_fields__.values() if f.init]
    if hasattr(value, '_copy_with'):
        return {name: object.__getattribute__(value, name) for name in names}
    return {name: getattr(value, name) for name in names}


def detached(value):
    from Understanding import ConceptualField
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, ConceptualMeaning):
        # Ordinary tensor.detach drops occupancy metadata on the mask.
        return value.detached()
    if isinstance(value, ConceptualField):
        return value.detached()
    if hasattr(value, 'mapped'):
        # A view over a path's looks (:class:`SentenceAttends.LookFields`).
        return value.mapped(detached)
    if isinstance(value, dict):
        return {key: detached(item) for key, item in value.items()}
    if isinstance(value, MappingProxyType):
        return MappingProxyType({key: detached(item) for key, item in value.items()})
    if isinstance(value, tuple) and hasattr(value, '_fields'):
        return type(value)(*(detached(item) for item in value))
    if type(value) is tuple and frozen_metadata(value):
        return value
    if isinstance(value, (tuple, list)):
        return type(value)(detached(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        # Detach stored values without invoking ThoughtRecord's lazy
        # float conversion or re-validating tensors on the host.
        updated = {name: detached(item) for name, item in _stored_fields(value).items()}
        if hasattr(value, '_copy_with'):
            return value._copy_with(**updated)
        return replace(value, **updated)
    return value


def released(value):
    """``value`` with each tensor that carries an autograd graph replaced by
    its detached value. A part that carries no graph is returned as the same
    object; a tuple, list, mapping or dataclass is rebuilt only where a part
    of it changed. Modules are returned as they are."""
    from Understanding import ConceptualField
    if torch.is_tensor(value):
        return value.detach() if value.grad_fn is not None else value
    if isinstance(value, ConceptualField):
        if any(torch.is_tensor(getattr(value, f.name)) and getattr(value, f.name).grad_fn is not None
               for f in fields(value)):
            return value.detached()
        return value
    if hasattr(value, 'mapped'):
        return value.mapped(released)
    if isinstance(value, (dict, MappingProxyType)):
        items = {key: released(item) for key, item in value.items()}
        if all(items[key] is item for key, item in value.items()):
            return value
        return MappingProxyType(items) if isinstance(value, MappingProxyType) else type(value)(items)
    if isinstance(value, (tuple, list)):
        if type(value) is tuple and frozen_metadata(value):
            return value
        items = [released(item) for item in value]
        if all(new is old for new, old in zip(items, value)):
            return value
        return type(value)(*items) if hasattr(value, '_fields') else type(value)(items)
    if is_dataclass(value) and not isinstance(value, type):
        changed = {name: new for name, old in _stored_fields(value).items()
                   for new in (released(old),) if new is not old}
        if not changed:
            return value
        if hasattr(value, '_copy_with'):
            return value._copy_with(**changed)
        return replace(value, **changed)
    return value


def finish(model, sub, sym, perception_sub, perception_sym, written, perception_presences):
    """Only sentence-produced state is severed; pre-loop slabs remain live."""
    trace = model._reconstruction_stack()
    for owner, names in ((trace, ('_choice_values', '_choice_action_records',
            '_choice_log_probabilities', '_forward_losses', '_chunk_state', '_case_state')),
        (model, ('_tensor_pushed_ideas', '_tensor_sentence_roots_live', '_sentence_roots',
            '_attention_words', '_attention_greedy', '_word_expectation',
            '_last_decoder_trace', '_last_output_walk_trace',
            '_last_decoder_comparison',
            '_sentence_expectation_comparison', '_sentence_gradient_objectives',
            '_sentence_open_fields', '_sentence_look_fields', '_sentence_done_fields', '_sentence_done_field', '_sentence_operators', '_sentence_fields',
            '_input_reconstructions',
            '_sentence_order_zero_reverse', '_sentence_target', '_last_path_comparison',
            '_path_comparisons', '_sentence_walk_residuals',
            '_sentence_output_walk_credits', '_sentence_order_zero_field', '_last_answer_construction',
            '_last_closing_thoughts', '_intuition_bracket',
            '_concept_prediction', '_last_mtm_flushed_rows'))):
        for name in names:
            if hasattr(owner, name):
                setattr(owner, name, detached(getattr(owner, name)))

    # Reverse carriers are modules, so recursive value detachment does not
    # traverse their transient native activity. These are sentence writes.
    for carrier in (getattr(model, '_sentence_order_zero_reverse', None),):
        if carrier is not None:
            for name in ('_radix_activity', '_reconstruction_percepts'):
                if hasattr(carrier, name):
                    setattr(carrier, name, detached(getattr(carrier, name)))

    for space in model.conceptualSpaces:
        stm = getattr(space, 'stm', None)
        if stm is not None:
            from Memory import STMChunks
            # Include inactive capacity rows: set_state would concatenate
            # their old graph back onto the detached active prefix.
            if hasattr(stm, 'strata'):
                for store in stm.strata.recent_stores:
                    store.slots = store.slots.detach()
            for field in STMChunks.FIELDS:
                name = '_live_' + field
                stm._assign_live(stm, name, getattr(stm, name).detach())
            ms = getattr(stm, 'proprioception', None)
            if ms is not None and getattr(ms, 'cognitive_state', None) is not None:
                ms.set_cognitive_state(ms.cognitive_state)
    if getattr(model, 'training', False) and '_last_sentence_field' in model.__dict__:
        model.__dict__['_last_sentence_field'] = None
        carrier = space.subspace
        for name in ('_concept_activations', '_concept_codes'):
            if hasattr(carrier, name):
                setattr(carrier, name, detached(getattr(carrier, name)))
        for name in ('_percept_field', '_cs_open_field', '_cs_field_wires'):
            if hasattr(space, name):
                setattr(space, name, detached(getattr(space, name)))
    if getattr(model.percept_expectation, 'last_arrival', None) is not None:
        model.percept_expectation.last_arrival = detached(model.percept_expectation.last_arrival)
    # Publishing the chosen syntax replaces this slab with sentence writes.
    # Preserve any pre-loop perception values at positions not yet written.
    presences = model.symbolSpace._word_reference_presences
    if torch.is_tensor(presences):
        model.symbolSpace._word_reference_presences = (presences.detach() if perception_presences is None else
            torch.where(written[..., None], presences.detach(), perception_presences))

    def cut(state, perception, *, word_slab=False):
        result = []
        for index, (value, original) in enumerate(zip(state, perception, strict=True)):
            mask = written if word_slab and index == 1 else written.any(-1)
            while mask.ndim < value.ndim:
                mask = mask.unsqueeze(-1)
            result.append(torch.where(mask, value.detach(), original))
        return tuple(result)
    return cut(sub, perception_sub, word_slab=True), cut(sym, perception_sym)
