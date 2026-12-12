"""Hold a walk's thought effects at its owner's scoring boundary."""
import torch


def _copy_containers(value):
    """Copy mutable scratch containers while retaining each live graph."""
    from collections import deque
    if isinstance(value,deque):return deque(value)
    if isinstance(value,list):return [_copy_containers(v) for v in value]
    if isinstance(value,dict):return {k:_copy_containers(v) for k,v in value.items()}
    return value


def _detached(value):
    """Detach a fork's values without retaining an earlier policy graph."""
    from collections import deque
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _detached(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, deque)):
        return type(value)(_detached(item) for item in value)
    if callable(getattr(value, 'detached', None)):
        return value.detached()
    if callable(getattr(value, 'snapshot', None)):
        return value.snapshot(detach=True)
    return value


class ThoughtSnapshot:
    """Snapshot only the declared thought-effect owners, never model weights.

    History records are immutable and knowing writes fresh field tensors.
    Their old graphs remain safe to restore without detaching the kept
    policy's credit.
    """
    def __init__(self,model, *, detach=False):
        memory=model._what_memory()
        self.model = model
        from MemoryActivity import snapshot
        self.activity = snapshot()
        self.clock = model.when_time.detach().clone()
        self.clock_host = None if torch.compiler.is_compiling() else model.present()
        store = getattr(getattr(model, 'symbolSpace', None), 'ltm_store', None)
        # The store's count of row names: a name once issued is never reissued.
        self.store_names = None if store is None else (store, store.names_issued.detach().clone())
        self.store_names_host = (
            None if (store is None or torch.compiler.is_compiling() or not hasattr(store, '_names_issued_value'))
            else store._names_issued_value()
        )
        from Memory import STMChunks
        stm = getattr(getattr(model, 'conceptualSpace', None), 'stm', None)
        if torch.compiler.is_compiling():
            owners = []
        else:
            owners=[(memory,('_what_slots','_what_closure_pressure','_thought_held','_episode_live','_thought_next_id','_address_sources')),
                    (model,('expectation_gain', '_answer_attention_obs', '_last_answer_construction',
                            '_last_output_comparison', '_last_output_walk_trace',
                            '_sentence_answer_cost', '_sentence_answer_predictions',
                            '_sentence_answer_raw_cost'))]
        if stm is not None:
            if hasattr(stm, 'proprioception'):
                owners.append((stm.proprioception, ('last_where',)))
            owners.append((stm, tuple('_live_' + name for name in STMChunks.FIELDS) +
                           ('_thought_contents', '_active_batch', '_live_max_depth_host')))
        conceptual = (model._concept_owner() if hasattr(model, '_concept_owner') else
                      getattr(model, 'conceptualSpace', None))
        self.field_owner = conceptual
        if conceptual is not None:
            owners.append((conceptual, ('_percept_field', '_cs_field_where', '_cs_field_when',
                                       '_cs_field_wires', '_cs_field_concept_ids')))
        carrier=getattr(getattr(model,'conceptualSpace',None),'subspace',None)
        if carrier is not None:
            owners.append((carrier,tuple(name for name in vars(carrier)
                if name.startswith('_concept_'))))
        copy = _detached if detach else _copy_containers
        from ThoughtStrata import snapshot
        self.thought_strata = None if stm is None else (stm, snapshot(stm._thought_stores))
        self.saved=[(owner,{name:copy(getattr(owner,name)) for name in names if hasattr(owner,name)},names)
                    for owner,names in owners if owner is not None]
        for owner, values, names in self.saved:
            if '_live_chunk_truth' in values:
                values['_live_chunk_truth'] = values['_live_chunk_truth'].clone()
            if '_thought_contents' in names:
                from ThoughtChunks import _snapshot_meta_cache
                values['_thought_meta_snap'] = _snapshot_meta_cache(owner)

    def restore(self, *, effects_only=False):
        if not effects_only:
            self.model.set_present(self.clock if self.clock_host is None else self.clock_host)
            if self.store_names is not None:
                store, names = self.store_names
                store.names_issued.copy_(names)
                if self.store_names_host is not None and hasattr(store, '_record_names_issued'):
                    store._record_names_issued(self.store_names_host)
        if self.thought_strata is not None and not effects_only:
            from ThoughtStrata import restore
            stm, snapshot = self.thought_strata
            restore(stm._thought_stores, snapshot)
        if not effects_only:
            # Activity addresses belong to this trial's restored rows. A
            # different path can have left a smaller transient content bank.
            from MemoryActivity import restore
            restore(self.activity)
        for owner,values,names in self.saved:
            if effects_only and ('_what_slots' in names or '_thought_contents' in names
                                 or '_concept_activations' in names):
                continue
            if '_thought_contents' in names:
                from Memory import STMChunks
                owner.set_state(tuple(values['_live_' + name] for name in STMChunks.FIELDS))
                owner.ensure_batch(values['_active_batch'])
                owner._live_max_depth_host = values['_live_max_depth_host']
                owner._thought_contents = values['_thought_contents']
                from ThoughtChunks import _restore_meta_cache
                _restore_meta_cache(owner, owner.state, values.get('_thought_meta_snap'))
                continue
            # A trial may introduce a knowing carrier for the first time.
            dynamic=tuple(name for name in vars(owner) if name.startswith('_concept_')) if any(name.startswith('_concept_') for name in names) else ()
            for name in set(names)|set(dynamic):
                if name in values:object.__setattr__(owner,name,_copy_containers(values[name]))
                elif name in vars(owner):delattr(owner,name)
