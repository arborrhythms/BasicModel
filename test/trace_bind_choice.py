"""CPU-only tap for stage5_round_trace.py. Run with its normal arguments.

Writes ``<trace>.tap``, one JSON record per event, for following an
antecedent choice from the reading to its settlement:

``input``           the sentences of each presented batch
``attach``/``finish``  a join's operand and result content, and the seat that answered it (held out only)
``round``           a bind's reservation: eligible hubs, their features and weights
``close_bindings``  the content the journal hands the close for each bind
``site``/``score``/``choose``  the resolver's site content, each candidate's content and features, its logits and pick
``settle_bind``/``route``/``settle``/``distill``  the error and mass that reach the links and the target scorer
``scorer``          the target scorer's parameters at the end

It reads detached values outside compilation and supplies no labels.
"""
import json, runpy, sys
import torch

def install(sink):
    def emit(**kw):
        sink.write(json.dumps(kw) + '\n'); sink.flush()
    def r(t):
        return [round(float(v), 5) for v in t.flatten().tolist()]
    import IdentityCredit, TemporaryPools, Spaces, ReferenceClose
    state = dict(text=None)
    for name in dir(Spaces):
        cls = getattr(Spaces, name)
        if isinstance(cls, type) and 'prepInput' in cls.__dict__:
            inner = cls.__dict__['prepInput']
            def wrapped(self, batch, inner=inner):
                state['text'] = list(batch) if isinstance(batch, (list, tuple)) else None
                emit(kind='input', text=state['text'])
                return inner(self, batch)
            setattr(cls, 'prepInput', wrapped)
    bind_round = IdentityCredit.bind_round
    def traced_round(carry, scorer, gate, value, where, truth, order, capacity=None, superposition=None, episode=None):
        out = bind_round(carry, scorer, gate, value, where, truth, order, capacity=capacity, superposition=superposition, episode=episode)
        if bool(gate.any()):
            hubs, seats, orders, reserved, ticks = carry[5], carry[6], carry[2], carry[4], carry[11]
            edges, phi = out[7], out[8]
            for b in gate.nonzero().flatten().tolist():
                fresh = (out[4][b] & ~reserved[b]).nonzero().flatten().tolist()
                elig = (hubs[b] & (orders[b] == order[b]) & (seats[b] > 0)).nonzero().flatten().tolist()
                rec = dict(kind='round', train=bool(scorer.training), lane=b, order=int(order[b]), fresh=fresh,
                           hubs=hubs[b].nonzero().flatten().tolist(), hub_orders=r(orders[b][hubs[b]]),
                           eligible=elig, ticks=r(ticks[b][hubs[b]]), value_mass=round(float(value[b].float().sum()), 4))
                if fresh:
                    f = fresh[0]
                    rec['weights'] = {str(j): round(float(edges[b, f, j]), 5) for j in elig + [f]}
                    rec['features'] = {str(j): r(phi[b, f, j]) for j in elig}
                emit(**rec)
        return out
    IdentityCredit.bind_round = traced_round
    cls = TemporaryPools.BindSymbolLinks
    settle = cls.settle_links
    def traced_settle(self, outcome, mass, *, step=None, rate=.5):
        valid = self.link_valid
        outcome_b = torch.as_tensor(outcome).expand_as(mass) if torch.as_tensor(outcome).ndim < mass.ndim or torch.as_tensor(outcome).shape != mass.shape else outcome
        routed = valid & (mass > 0) & (outcome_b != 0)
        before = self.sigma_weight.clone()
        out = settle(self, outcome, mass, step=step, rate=rate)
        if bool(routed.any()):
            idx = routed.nonzero().tolist()[:12]
            emit(kind='settle', n=int(routed.sum()), step_active=bool(step is not None and step.active),
                 rows=[dict(at=i, outcome=round(float(outcome_b[tuple(i)]), 5), mass=round(float(mass[tuple(i)]), 5),
                            w0=round(float(before[tuple(i)]), 5), w1=round(float(self.sigma_weight[tuple(i)]), 5),
                            fresh=bool(self.link_is_fresh[tuple(i)]), phi=r(self.link_target_features[tuple(i)])) for i in idx])
        return out
    cls.settle_links = traced_settle
    route = cls.route
    def traced_route(self, mass, error, *, cost, rebate, step=None, pending=False, **kwargs):
        if bool((mass > 0).any()):
            emit(kind='route', pending=pending, mass=r(mass[mass > 0])[:8], error=r(error)[:16], cost=float(cost), rebate=float(rebate))
        return route(self, mass, error, cost=cost, rebate=rebate, step=step, pending=pending, **kwargs)
    cls.route = traced_route
    sb = IdentityCredit.settle_bind
    def traced_sb(step, critic, witness, active, error, *, cost, rebate, links=None):
        emit(kind='settle_bind', active=int(active.sum()), error=r(error)[:16], links=links is not None,
             pending=None if links is None else int(links.link_pending.sum()))
        return sb(step, critic, witness, active, error, cost=cost, rebate=rebate, links=links)
    IdentityCredit.settle_bind = traced_sb
    am = IdentityCredit.attach_mention
    def traced_am(owner, site, choices, features, *a, **k):
        emit(kind='attach_mention', choices=len(choices), features=[r(f) for f in features][:6])
        return am(owner, site, choices, features, *a, **k)
    IdentityCredit.attach_mention = traced_am
    distill = IdentityCredit.BindTargetCritic.distill
    def traced_distill(self, step, features, target, mask):
        if bool(mask.any()):
            idx = mask.nonzero().tolist()[:8]
            emit(kind='distill', n=int(mask.sum()), rows=[dict(phi=r(features[tuple(i)]), target=round(float(target[tuple(i)]), 5),
                 score=round(float(self(features[tuple(i)][None].float()).flatten()[0]), 5)) for i in idx])
        out = distill(self, step, features, target, mask)
        return out
    IdentityCredit.BindTargetCritic.distill = traced_distill
    RC = ReferenceClose.ReferenceClose
    ftb = RC.finish_thought_bind
    def traced_ftb(self, plan, *, logits=None):
        out = ftb(self, plan, logits=logits)
        d = plan.get('decision')
        emit(kind='thought_bind', n=len(plan['candidates']), selected=None if d is None else d['selected'],
             logits=None if d is None else r(d['logits']), features=[r(f) for f in plan['features']][:6])
        return out
    RC.finish_thought_bind = traced_ftb
    ch = RC.choose
    def traced_choose(self, plan, choices, features, logits, **kw):
        out = ch(self, plan, choices, features, logits, **kw)
        if len(choices) > 1:
            pool = self.components.owner.mtm
            def when(c):
                e = pool.entries.get(pool.token_of(c)); return None if e is None else e.when
            emit(kind='choose', stream=plan.get('stream'), text=state['text'], n=len(choices), selected=out[0],
                 choices=[repr(c)[:30] for c in choices], when=[when(c) for c in choices],
                 logits=r(logits), features=[r(f) for f in features])
        return out
    RC.choose = traced_choose
    so = RC.score_order
    def traced_so(self, content, predicate, cue, role, individuals, **kw):
        out = so(self, content, predicate, cue, role, individuals, **kw)
        if kw.get('anaphoric') and len(individuals) > 1:
            owner = self.components.owner
            derived = getattr(owner.similarity_codebook, 'mereology', None)
            pw = None if derived is None else int(derived.percept_event_width)
            c = self.coordinates(content).float()
            rows = []
            for identity, cand in individuals.items():
                raw = cand['content'].detach().float()
                v = self.coordinates(cand['content']).float().to(c)
                w = min(len(v), len(c))
                rows.append(dict(id=repr(identity)[:28], raw_mass=round(float(raw.sum()), 4), raw_width=int(raw.numel()),
                                 mass=round(float(v.sum()), 4), nz=int((v > 0).sum()),
                                 meet_content=round(float(torch.minimum(c[:w], v[:w]).sum()), 4),
                                 meet_predicate=None if predicate is None else round(float(torch.minimum(predicate.float()[:w].to(v), v[:w]).sum()), 4),
                                 keys=sorted(k for k in cand.keys() if k != 'content')[:12]))
            emit(kind='score', text=state['text'], stream=kw.get('stream'), percept_width=pw,
                 content_raw=round(float(content.detach().float().sum()), 4), content_width=int(content.numel()),
                 content_mass=round(float(c.sum()), 4), content_nz=int((c > 0).sum()),
                 predicate_mass=None if predicate is None else round(float(predicate.float().sum()), 4),
                 member_order=kw.get('member_order'), rows=rows)
        return out
    RC.score_order = traced_so
    import ChunkJournal
    cb = ChunkJournal.close_bindings
    def traced_cb(lang, buffer):
        out = cb(lang, buffer)
        values, sources = lang[19], lang[20]
        emit(kind='close_bindings', values_shape=list(values.shape), value_mass=[round(float(v), 2) for v in values.float().sum(-1).flatten().tolist()][:16],
             source_cols=sources[..., 0].flatten().tolist()[:16] if sources.size(1) else [], frame_mass=round(float(out[19].float().sum()), 2), buffer_width=int(buffer.size(-1)))
        return out
    ChunkJournal.close_bindings = traced_cb
    st_ = RC.sites
    def traced_sites(self, clause, **kw):
        out = st_(self, clause, **kw)
        for site in out:
            node = site['node']; req = node.reference_request
            emit(kind='site', mode=req.get('mode'), compose_bind=req.get('compose_bind'), keys=sorted(req.keys()),
                 point_mass=None if node.point is None else round(float(node.point.detach().float().sum()), 3),
                 content_mass=None if req.get('content') is None else round(float(req['content'].detach().float().sum()), 3),
                 record_mass=None if req.get('record') is None else round(float(req['record'].detach().float().sum()), 3))
        return out
    RC.sites = traced_sites
    import GraphTree
    from Memory import STMChunks as C
    at_ = GraphTree._attach_tree
    def traced_attach(model, chooser, rule, column, before, lang, contracts):
        out = at_(model, chooser, rule, column, before, lang, contracts)
        if not model.training and bool((rule >= 0).any()):
            tree, node, applied, source = out[0], out[2], out[5], out[7]
            top = C.at(before)
            language = model.attention.control
            names = [r.method_name for r in language._compose_binary_rules] + [r.method_name for r in language._compose_unary_rules]
            for b in (rule >= 0).nonzero().flatten().tolist():
                depth = int(before[C.DEPTH][b])
                emit(kind='attach', lane=b, rule=names[int(rule[b])] if int(rule[b]) < len(names) else int(rule[b]), applied=bool(applied[b]),
                     depth=depth, top_mass=round(float(C.gather(before[C.BUFFER], top.clamp_min(0))[b].float().sum()), 3),
                     source_mass=round(float(C.gather(before[C.BUFFER], source.clamp_min(0))[b].float().sum()), 3),
                     node_mass=None if int(node[b]) < 0 else round(float(tree[C.BUFFER][b, int(node[b])].float().sum()), 3),
                     all_mass=[round(float(v), 2) for v in before[C.BUFFER][b].float().sum(-1).tolist() if v != 0][:12])
        return out
    GraphTree._attach_tree = traced_attach
    fin = GraphTree.finish
    def traced_finish(model, grammar, node, place, ascent, seed):
        out = fin(model, grammar, node, place, ascent, seed)
        if not model.training and bool((node >= 0).any()):
            peak = GraphTree.result_peak(ascent[0], ascent[6], seed, place)
            tree = out[2][0]
            owner = model._concept_owner()
            codes = owner.similarity_codebook.lookup_rows(peak.row.clamp_min(0), streams=True)
            bidx = torch.arange(len(node), device=node.device)
            lit = seed[bidx, peak.row.clamp_min(0)].ne(0).any(-1) if seed.ndim == 3 else seed[bidx, peak.row.clamp_min(0)].ne(0)
            emit(kind='finish', node=node.tolist(), row=peak.row.tolist(), code_mass=[round(float(v), 3) for v in codes.float().sum(-1).tolist()],
                 stimulus=lit.tolist(), evidence=[round(float(v), 4) for v in peak.evidence.float().sum(-1).tolist()],
                 mass=[None if int(n) < 0 else round(float(tree[C.BUFFER][b, int(n)].float().sum()), 3) for b, n in enumerate(node.tolist())])
        return out
    GraphTree.finish = traced_finish
    def params():
        import gc
        for o in gc.get_objects():
            if isinstance(o, IdentityCredit.BindTargetCritic):
                emit(kind='scorer', pi=r(o.cost_pi), sigma=r(o.cost_sigma), bias=r(o.bias)); break
    state['params'] = params
    return state

if __name__ == '__main__':
    trace = sys.argv[sys.argv.index('--trace') + 1]
    with open(trace + '.tap', 'x') as sink:
        st = install(sink)
        try:
            runpy.run_path('test/stage5_round_trace.py', run_name='__main__')
        finally:
            st['params']()
