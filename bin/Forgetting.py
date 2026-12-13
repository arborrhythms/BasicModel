"""The forgetting of Sleep: one activity pass over the retained history and
its relation table. Nothing else forgets (Alec, 2026-12-11)."""
from dataclasses import dataclass, fields, is_dataclass
import math
import warnings
import torch


@dataclass(frozen=True)
class ForgettingConfig:
    enabled: bool = True
    high_water: float = .9
    low_water: float = .7

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.high_water,self.low_water)):
            raise ValueError('forgetting water marks must be finite')
        if not 0 <= self.low_water < self.high_water <= 1:
            raise ValueError('invalid forgetting water marks')

    @classmethod
    def from_xml(cls):
        from util import TheXMLConfig
        defaults=cls()
        names=dict(enabled='forgetting',high_water='forgetHighWater',low_water='forgetLowWater')
        values={}
        for item in fields(cls):
            default=getattr(defaults,item.name)
            value=TheXMLConfig.get('architecture.'+names[item.name],default=default)
            if isinstance(default,bool) and isinstance(value,str):
                if value.lower() not in ('true','false','1','0'):
                    raise ValueError('forgetting boolean must be true or false')
                value=value.lower() in ('true','1')
            values[item.name]=type(default)(value)
        return cls(**values)


def _live_occurrences(value, namespace):
    pending, found, seen = [value], set(), set()
    while pending:
        item=pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if is_dataclass(item) and not isinstance(item,type):
            pending.extend(getattr(item,field.name) for field in fields(item))
        elif isinstance(item,dict):
            pending.extend(item.values())
        elif isinstance(item,(list,tuple)):
            if len(item)==3 and item[:2]==('ltm',namespace) and type(item[2]) is int:
                found.add(tuple(item))
            else:
                pending.extend(item)
    return found


@torch.no_grad()
def forget_parts(parts, config, *, retained=(), now=None):
    """Decay once; remove the least active unreferenced, nonpermanent pairs."""
    from MemoryActivity import decay
    from Memory import RELATION
    rows=parts.indices().tolist()
    decay(parts,rows)
    if len(rows) < math.ceil(config.high_water*parts.capacity):
        return None
    target=math.floor(config.low_water*parts.capacity)
    protected={row for row in rows if float(parts.activity[row])==1.}
    protected.update(int(ref[1]) for ref in retained
        if ref[:1]==('sym',) and parts.contains(ref[1]))
    protected.update(value for kind,value in parts.protected_references() if kind==RELATION)
    # Positioned occurrence edges are structural, not observations that
    # can decay independently of their parent. The whole pass drops them.
    if hasattr(parts, 'position'):
        protected.update(row for row in rows if int(parts.position[row]))
    alive=set(rows)
    for row in sorted(rows,key=lambda row:(float(parts.activity[row]),row)):
        if len(alive)<=target:
            break
        if row not in protected:
            alive.remove(row)
    parts.retain(sorted(alive))
    return dict(before=len(rows),after=len(alive),target=target,protected=len(protected),
                target_reached=len(alive)<=target)


@torch.no_grad()
def forget(store, config=None, *, open_sentence=False, retained_occurrences=()):
    """One pass, run by Sleep. Every row's activity decays; a table at its
    high water is brought down to its low water."""
    config=config or ForgettingConfig()
    if not config.enabled or open_sentence or torch.compiler.is_compiling():
        return None
    # A pass that fell short of its low water is finished by the next.
    pressure=len(store)>=math.ceil(config.high_water*store.capacity) or bool(store.forget_pending)
    from Memory import OCCURRENCE, RELATION
    from MemoryActivity import decay
    references=set(retained_occurrences)
    # A standalone store may have been recalled by an explicit working
    # memory in another stream. Its live names still protect the whole tree.
    from RecalledTrees import protected as pinned_names
    references.update(('ltm', store.address_domain, name) for name in pinned_names(store))
    mtm=getattr(store.owner(),'mtm',None)
    if mtm is not None:
        references.update(_mtm_roots(mtm, store))
    store.last_part_forgetting_report=forget_parts(store.parts,config,retained=references)
    decay(store,range(len(store)))
    target=math.floor(config.low_water*store.capacity)
    n=len(store)
    protected={row for row in range(n) if float(store.activity[row])==1.}
    # What is forgotten is a remembered sentence: its head, the idea no
    # whole holds, with everything under it. A whole's hold on a part is
    # counted, so a part goes when its last whole goes. Every other
    # reference pins its idea, and with it the sentence it is in: a relation
    # with an end outside this store or one another relation names, a row's
    # referent, and a live thought or expectation root.
    parts=store.parts
    parts._index()
    transitions=parts.__dict__.get('_transition_rows') or ()
    pairs=parts.reference_pairs([row for row in sorted(parts._endpoints) if row not in transitions])
    named={value for kind,value in parts.protected_references() if kind==RELATION}
    named.update(ref[1] for ref in references if ref[:1]==('sym',))
    count=[0]*n
    held={}                      # whole -> [(relation, part)]
    for relation,(left,right) in pairs.items():
        ends=[store.location(('ltm',store.address_domain,value)) if kind==OCCURRENCE else None
              for kind,value in (left,right)]
        if None not in ends and relation not in named:
            count[ends[0]]+=1
            held.setdefault(ends[1],[]).append((relation,ends[0]))
        else:
            protected.update(index for index in ends if index is not None)
    references.update(ref for row in range(n) if (ref:=store.referent_of(row)) is not None)
    for reference in references:
        if reference[:2]==('ltm',store.address_domain):
            index=store.location(reference)
            if index is None:
                raise ValueError('forgetting retained reference is unavailable')
            protected.add(index)
    alive=set(range(n))
    cutoff=None
    dropped_relations=set()
    if pressure:
        # Least active head first, and among equals the older.
        heads=sorted((row for row in alive if not count[row]),
                     key=lambda row:(float(store.activity[row]),store.row_name(row)))
        for head in heads:
            if len(alive)<=target:
                break
            under,pending=[head],[head]
            while pending:
                for _,part in held.get(pending.pop(),()):
                    count[part]-=1
                    if not count[part]:
                        under.append(part);pending.append(part)
            if any(row in protected for row in under):
                # A pinned idea keeps its sentence whole.
                for row in under:
                    for _,part in held.get(row,()):
                        count[part]+=1
                continue
            cutoff=float(store.activity[head])
            alive.difference_update(under)
            for row in under:
                dropped_relations.update(relation for relation,_ in held.pop(row,()))
    if dropped_relations:
        parts.retain([row for row in sorted(parts._endpoints) if row not in dropped_relations])
    store.compact_rows(sorted(alive))
    store.forget_passes.add_(1)
    store.forget_pending.fill_(len(store)>target if pressure else False)
    report=dict(before=n,after=len(store),target=target,cutoff=cutoff,
                protected=len(protected),referenced=sum(1 for row in alive if count[row]),
                relations_dropped=len(dropped_relations),target_reached=len(store)<=target if pressure else True)
    store.last_forgetting_report=report
    from util import TheMessage
    TheMessage(f'[LTM forgetting] {report}')
    if not report['target_reached']:
        warnings.warn('activity pass cannot reach low water while preserving retained references',RuntimeWarning)
    return report


def _mtm_roots(pool, store):
    """Keep live references from this store, including alternative timelines."""
    return {ref for ref in pool.retained_references(store.address_domain)
            if ref[0] == 'sym' or store.location(ref) is not None}


def sleep_pass(model, *, config=None):
    """The pass over a model's LTM, with the roots that are live on it."""
    store=getattr(getattr(model,'symbolSpace',None),'ltm_store',None)
    if store is None:
        return None
    roots=_live_occurrences(getattr(model,'_last_understanding',None),store.address_domain)
    memory=getattr(model.symbolSpace,'what_memory',None)
    if memory is not None:
        roots.update(memory.retained_ltm_occurrences(store.address_domain))
    # Some shared stores have a different conceptual owner from the model.
    owner=model._concept_owner() if callable(getattr(model,'_concept_owner',None)) else getattr(model,'conceptualSpace',None)
    pool=getattr(owner,'mtm',None)
    if pool is not None and pool is not getattr(store.owner(), 'mtm', None):
        roots.update(_mtm_roots(pool, store))
    discourse=getattr(model.symbolSpace,'expectation',None)
    if discourse is not None:
        for chain in getattr(discourse,'_inter_context_occurrences',()):
            roots.update(ref for ref in chain if ref is not None)
    result=forget(store,config or ForgettingConfig.from_xml(),
        open_sentence=getattr(model,'_open_sentence_slot',None) is not None,
        retained_occurrences=roots)
    if result is not None:
        truth=getattr(model.symbolSpace,'truth_layer',None)
        if truth is not None:
            truth.sync_from_ltm()
        __import__('IntervalLog').observe_forgetting(model, result)
    return result

