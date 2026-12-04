"""The shared, bounded inverse menu for stored ideas and sentence generation.

The word bank supplies terminals. Optional structural candidates supply
nonterminals; neither a compose journal nor a desired output enters a menu.
All binary hypotheses are checked through their actual forward kernel.
"""
from typing import NamedTuple
from functools import wraps
import torch

# Eight menu lanes followed by the legal-action mask used by credit.
WALK_FEATURE_WIDTH = 9


class InverseMenu(NamedTuple):
    left: torch.Tensor
    right: torch.Tensor
    admissible: torch.Tensor
    exact: torch.Tensor
    form_residual: torch.Tensor
    meaning_residual: torch.Tensor
    stack_effect: torch.Tensor
    occupation: torch.Tensor | None = None

    @property
    def features(self):
        occupation = (self.left.new_zeros(*self.left.shape[:-1], 3)
                      if self.occupation is None else self.occupation)
        values = torch.cat((self.form_residual[..., None], self.meaning_residual,
            self.exact.to(self.left)[..., None], self.stack_effect[..., None], occupation), -1).detach()
        # An unavailable inverse can have an infinite residual. It is not a
        # scoring observation: a later logit mask cannot prevent 0 * inf in
        # the scorer's weight gradient, even when its forward logits are finite.
        values = torch.where(self.admissible[..., None], values, 0.)
        torch._assert_async(torch.isfinite(values).all(),
                            'an admissible generation menu requires finite features')
        return values


EXACT_RESIDUAL_TOLERANCE = 1e-8


def verb_groups(verbs, table):
    """The same declared group lookup for kept and proposed verb operands."""
    if table is None:
        return torch.full_like(verbs, -1)
    keys, assigned = table
    return torch.where(verbs[..., None] == keys, assigned, -1).amax(-1)


class ActionCandidates(NamedTuple):
    """Ephemeral proposals from the supplied bank, never input provenance."""
    codes: torch.Tensor
    valid: torch.Tensor
    objects: torch.Tensor
    object_present: torch.Tensor
    groups: torch.Tensor

    def context(self, value, form_width):
        codes = self.codes.reshape(self.codes.shape[0], *([1]*(value.ndim-2)),
                                  *self.codes.shape[-2:])
        valid = self.valid.reshape(self.valid.shape[0], *([1]*(value.ndim-2)), -1)
        match = (value[..., None, :form_width] == codes[..., :form_width]).all(-1) & valid
        index = match.long().argmax(-1)
        batch = torch.arange(value.shape[0], device=value.device).reshape(-1, *([1]*(value.ndim-2)))
        present = match.any(-1)
        return dict(object_value=self.objects[batch, index],
                    object_present=present & self.object_present[batch, index],
                    group=torch.where(present, self.groups[batch, index], -1))


def candidate_action_context(op, right, action_candidates=None):
    op = getattr(op, 'gl', op)
    if (getattr(op, 'meaning_action', None) is None or op.rule_name == 'modifier'
            or action_candidates is None):
        return None
    return action_candidates.context(right, op.meaning_layout[0])


@torch.no_grad()
def propose_actions(language, basis, valid, *, groups=None, terminal_valid=None,
                      constituents=None, constituent_valid=None, limit=16, whole_bank=None):
    """Propose a VP's verb/object from active concepts before the free walk.

    Lift's right child is a verb phrase; its object is the right child of
    that phrase, not lift's subject. A lexical verb has no proposed object.
    The bounded native VP search supplies that operand for structural codes.
    These temporary tensors live only for this walk and allocate no memory rows.
    """
    binary = language._generate_binary_ops
    actions = [getattr(op, 'gl', op) for op in binary
               if getattr(getattr(op, 'gl', op), 'meaning_action', None) is not None
               and getattr(getattr(op, 'gl', op), 'rule_name', None) != 'modifier']
    if not actions or basis is None or basis.shape[1] == 0:
        return None
    width = actions[0].meaning_layout[0]
    groups = torch.full_like(valid, -1, dtype=torch.long) if groups is None else groups
    terminals = valid if terminal_valid is None else valid & terminal_valid
    lexical = ActionCandidates(basis, terminals, torch.zeros_like(basis),
                               torch.zeros_like(valid), groups)
    codes, available, _ = inverse_basis(basis[:, 0], basis, valid, None,
                                       constituents, constituent_valid)
    vp_ops = [getattr(op, 'gl', op) for op in binary
              if getattr(getattr(op, 'gl', op), 'clause_form', None) == 'VP']
    B, M, D = codes.shape
    objects = torch.zeros_like(codes)
    present = torch.zeros_like(available)
    assigned = torch.full_like(available, -1, dtype=torch.long)
    if M == 0:
        return ActionCandidates(codes, available, objects, present, assigned)

    def _run_vp_step(value, avail_i, direct, obj, has_object, group):
        best = value.new_full(direct.shape, torch.inf)
        cand_mask = available & (~direct & avail_i)[:, None]
        for op in vp_ops:
            verb, candidate, found = language._bounded_binary_reconstruction(
                op, value, torch.zeros_like(value), direct, torch.zeros_like(direct),
                codes, cand_mask, limit,
                require_progress=True, whole_bank=whole_bank)
            folded = native_recompose(op, value, verb, candidate,
                                      form_width=width, whole_bank=whole_bank)
            form, lanes = absolute_residual(value, folded, width, numeric=False)
            residual = form + lanes.mean(-1)
            torch._assert_async((~found | torch.isfinite(residual)).all(),
                                'a proposed verb phrase requires a finite residual')
            use = found & (residual < best)
            obj = torch.where(use[:, None], candidate, obj)
            group = torch.where(use, lexical.context(verb, width)['group'], group)
            has_object = has_object | found
            best = torch.where(use, residual, best)
        return obj, has_object, group

    if torch.compiler.is_compiling():
        def step(i, objs, pres, asgn):
            idx = i.reshape(1, 1).expand(B, 1)
            value = codes.gather(1, idx[..., None].expand(B, 1, D))[:, 0]
            avail_i = available.gather(1, idx)[:, 0]
            context = lexical.context(value, width)
            direct = ((value[:, None, :width] == basis[..., :width]).all(-1) & terminals).any(-1)
            obj, has_object, group = _run_vp_step(
                value, avail_i, direct,
                torch.zeros_like(value), torch.zeros_like(direct), context['group'])
            objs = objs.scatter(1, idx[..., None].expand(B, 1, D), obj[:, None])
            pres = pres.scatter(1, idx, has_object[:, None])
            asgn = asgn.scatter(1, idx, group[:, None])
            return i + 1, objs, pres, asgn

        _, objects, present, assigned = torch.while_loop(
            lambda i, objs, pres, asgn: i < M,
            step,
            (torch.zeros((), dtype=torch.long, device=codes.device), objects, present, assigned),
        )
        return ActionCandidates(codes, available, objects, present, assigned)

    direct_chunks = []
    group_chunks = []
    chunk = 64
    basis_head = basis[:, None, :, :width]
    term_view = terminals[:, None, :]
    for start in range(0, M, chunk):
        c_head = codes[:, start:start + chunk, None, :width]
        match = (c_head == basis_head).all(-1) & term_view
        d_chunk = match.any(-1)
        direct_chunks.append(d_chunk)
        group_chunks.append(torch.where(d_chunk, groups.gather(1, match.long().argmax(-1)), -1))
    direct_all = torch.cat(direct_chunks, dim=1)
    assigned = torch.cat(group_chunks, dim=1)
    if vp_ops:
        for i in (~direct_all & available).any(0).nonzero().flatten().tolist():
            obj, has_object, group = _run_vp_step(
                codes[:, i], available[:, i], direct_all[:, i],
                objects[:, i], present[:, i], assigned[:, i])
            objects[:, i] = obj
            present[:, i] = has_object
            assigned[:, i] = group
    return ActionCandidates(codes, available, objects, present, assigned)


def absolute_residual(parent, recovered, form_width=None, *, numeric):
    """Per-lane MSE in the native cube or numeric asinh chart."""
    width = parent.shape[-1] if form_width is None else form_width
    if numeric:
        parent, recovered = parent.asinh(), recovered.asinh()
    def error(start, end):
        return (recovered[..., start:end] - parent[..., start:end]).square().mean(-1)
    form = error(0, width)
    if width == parent.shape[-1]:
        return form, torch.zeros(*form.shape, 2, device=form.device, dtype=form.dtype)
    middle = width + (parent.shape[-1]-width)//2
    return form, torch.stack((error(width, middle), error(middle, parent.shape[-1])), -1)


def in_cube(value):
    return (torch.isfinite(value).all(-1) & ((value >= 0) & (value <= 1)).all(-1))


def empty_menu(parent, lefts, rights, available):
    zeros = parent.new_zeros(available.shape)
    return InverseMenu(torch.stack(lefts,1), torch.stack(rights,1),
        torch.zeros_like(available), torch.zeros_like(available), zeros,
        parent.new_zeros(*available.shape,2), zeros)


def native_recompose(op, parent, left, right=None, *, form_width=None,
                     whole_bank=None, case_bank=None, action_context=None):
    """The proposal's actual forward map, with its native count witnesses."""
    op = getattr(op,'gl',op)
    if form_width is not None:
        if right is None:
            whole = None if whole_bank is None else whole_bank.read_presence(left)
            view = (case_bank.for_values(left,form_width=form_width) if case_bank is not None
                and callable(getattr(op,'compose_case_meaning',None)) else None)
            return op.compose_blocks(op.compose,left,whole=whole,case_view=view,
                                     action_context=action_context)
        from FormCentroids import fit
        ratio, whole = fit(parent[..., :form_width],left,right,whole_bank)
        view = (case_bank.for_values(right,form_width=form_width) if case_bank is not None
            and callable(getattr(op,'compose_case_meaning',None)) else None)
        return op.compose_blocks(op.compose,left,right,counts=(ratio,1-ratio),whole=whole,
                                 case_view=view,action_context=action_context)
    if right is None:
        return op.compose(left)
    if getattr(op,'inverse_kind',None)=='case_search':
        if case_bank is None:
            # No proposal exists in this domain. The inverse's unavailable
            # flag excludes this row; no case code is invented for scoring.
            return torch.zeros_like(parent)
        from CaseSelection import select_cases, fold_cases
        codes=case_bank.codes if case_bank.codes.ndim==3 else case_bank.codes[None]
        li=(codes-left[:,None]).square().sum(-1).argmin(-1)
        ri=(codes-right[:,None]).square().sum(-1).argmin(-1)
        return fold_cases(select_cases(case_bank,case_bank.ids[li],case_bank.ids[ri]))
    folded=left if getattr(op,'reconstructs_left',False) else op.compose(left,right)
    if getattr(op,'same_reference_idempotent',False):
        from MeaningCodes import repeated_symbol
        folded=torch.where(left.eq(right).all(-1)[:,None],repeated_symbol(left,form_width),folded)
    return folded


def eligibility_menu(parent,lefts,rights,available,binary,unary,proposals,recomposed,
                     exact_pairs,singular,terminal,terminal_available,form_width,*,
                     whole_bank=None,case_bank=None,cube_domain=True,action_candidates=None):
    """Admissibility preserves domain and witnesses; exactness measures error."""
    forms, meanings = [], []
    for value in recomposed:
        f,m=absolute_residual(parent,value,form_width,numeric=not cube_domain)
        forms.append(f); meanings.append(m)
    exact = [exact_pairs[:,i] for i in range(len(binary))]
    for offset,wrapped in enumerate(unary):
        index=len(binary)+offset
        value=lefts[index]
        domain=in_cube(value) if cube_domain else torch.isfinite(value).all(-1)
        valid=available[:,index]&domain&value.ne(parent).any(-1)
        safe=torch.where(valid[:,None],value,.5)
        folded=native_recompose(wrapped,parent,safe,form_width=form_width,
            whole_bank=whole_bank,case_bank=case_bank,
            action_context=candidate_action_context(wrapped,safe,action_candidates))
        f,m=absolute_residual(parent,folded,form_width,numeric=not cube_domain)
        proposals.append(valid); forms.append(f); meanings.append(m)
        exact.append(valid & (f <= EXACT_RESIDUAL_TOLERANCE) & (m <= EXACT_RESIDUAL_TOLERANCE).all(-1))
    # An exact terminal retains its original activation and both meaning lanes.
    # An approximate STOP emits an admitted native code, never the arbitrary top.
    terminal=torch.where(singular[:,None],parent,terminal)
    lefts=list(lefts); lefts[-1]=terminal
    domain=in_cube(terminal) if cube_domain else torch.isfinite(terminal).all(-1)
    valid=terminal_available & domain & (parent.ne(0).any(-1) if cube_domain else True)
    f,m=absolute_residual(parent,terminal,form_width,numeric=not cube_domain)
    proposals.append(valid); forms.append(f); meanings.append(m); exact.append(singular)
    admissible=torch.stack(proposals,1)&available
    exact=torch.stack(exact,1)
    # Preserve the existing pair-first exact reading. Approximate alternatives
    # are available only when no exact pair or terminal already explains it.
    exact_pairs = exact_pairs & available[:, :len(binary)]
    singular = singular & available[:, -1]
    compound=exact_pairs.any(-1)
    resolved=compound|singular
    strict=torch.cat((exact_pairs,torch.zeros_like(available[:,len(binary):-1]),
                      (singular&~compound)[:,None]),-1)
    if cube_domain:
        admissible=torch.where(resolved[:,None],strict,admissible)
    forms, meanings = torch.stack(forms,1), torch.stack(meanings,1)
    torch._assert_async((~admissible | (torch.isfinite(forms) & torch.isfinite(meanings).all(-1))).all(),
                        'an admissible generation proposal requires a finite absolute residual')
    exact = exact & admissible
    effects=parent.new_zeros(available.shape)
    effects[:,:len(binary)]=1; effects[:,-1]=-1
    return InverseMenu(torch.stack(lefts,1),torch.stack(rights,1),admissible,exact,forms,meanings,effects)


def selected_residual(language,parent,left,right,choice,active,*,form_width=None,
                      whole_bank=None,case_bank=None,numeric=False,action_candidates=None):
    """A fresh pullback through only the selected native recomposition."""
    binary,unary=language._generate_binary_ops,language._generate_unary_ops
    total=parent.new_zeros(len(parent),3)
    compiling=torch.compiler.is_compiling()
    if compiling:
        # Conditional kernels consume dense [B,D] planes. Separate streams
        # must not share the stride of a selected pair's [B,2,D] carrier.
        operands = torch.stack((parent, left, right), dim=0)
    indices=range(len(binary)+len(unary)) if compiling else choice[active].unique().tolist()
    for index in indices:
        if index >= len(binary)+len(unary):
            continue
        use=active & (choice==index)
        op=(binary if index<len(binary) else unary)[index if index<len(binary) else index-len(binary)]
        def apply(p,a,b,mask):
            # Unselected rows may be padding, outside this operator's domain.
            p=torch.where(mask[:,None],p,.5)
            a=torch.where(mask[:,None],a,.5); b=torch.where(mask[:,None],b,.5)
            folded=native_recompose(op,p,a,b if index<len(binary) else None,
                form_width=form_width,whole_bank=whole_bank,case_bank=case_bank,
                action_context=candidate_action_context(op,b,action_candidates))
            f,m=absolute_residual(p,folded,form_width,numeric=numeric)
            return torch.where(mask[:,None],torch.cat((f[:,None],m),-1),0.)
        if compiling:
            def selected(values, mask):
                return apply(values[0], values[1], values[2], mask)
            cost = torch.cond(use.any(), selected,
                lambda values, mask: values.new_zeros(values.shape[1], 3), (operands, use))
        else:
            cost = apply(parent, left, right, use)
        total = total + cost
    stop=active & (choice==len(binary)+len(unary))
    f,m=absolute_residual(torch.where(stop[:,None],parent,.5),
                          torch.where(stop[:,None],left,.5),form_width,numeric=numeric)
    return total+torch.where(stop[:,None],
        torch.cat((f[:,None],m),-1),0.)


def walk_residual(steps, frontier, initial, depth, *, form_width=None, numeric=False):
    """Chosen errors plus unresolved stack energy, separately in each lane."""
    valid=torch.arange(frontier.shape[1],device=frontier.device)[None]<depth[:,None]
    frontier=torch.where(valid[...,None],frontier,0.)
    if numeric:
        frontier=frontier.asinh()
    width=initial.shape[-1] if form_width is None else form_width
    blocks=[(0,width)]
    if width<initial.shape[-1]:
        middle=width+(initial.shape[-1]-width)//2
        blocks.extend(((width,middle),(middle,initial.shape[-1])))
    energy=[frontier[...,start:end].square().mean(-1).sum(-1) for start,end in blocks]
    energy.extend(torch.zeros_like(energy[0]) for _ in range(3-len(energy)))
    return steps.sum(1)+torch.stack(energy,-1)


@torch.no_grad()
def lexical_candidates(owner,root,*,limit,chunk_size=256,retain_bytes=True):
    """One root-conditioned scan; bounded chunks/top-k, never a per-step scan."""
    from SentenceUnderstanding import PrimedSymbols,readback_scores
    if limit<1 or chunk_size<1:
        raise ValueError('lexical retrieval needs positive bounds')
    if root.ndim==3:
        mask=root.ne(0).any(-1)
        root=root.sum(1)/mask.sum(-1,keepdim=True).clamp_min(1)
    B,D=root.shape
    rows=sorted({row for cid in owner.interpret.lexical_identities()
                 if (row:=owner._concept_row_of(cid)) is not None
                 and owner.word_surface_for_row(row)})
    width=getattr(getattr(owner.similarity_codebook,'mereology',None),'percept_event_width',None)
    heat=owner.relevance_weights(batch=B)
    best=root.new_full((B,limit),-torch.inf)
    selected=torch.full((B,limit),-1,dtype=torch.long,device=root.device)
    chunks=0
    for start in range(0,len(rows),chunk_size):
        ids=selected.new_tensor(rows[start:start+chunk_size])[None].expand(B,-1)
        codes=owner.similarity_codebook.lookup_rows(ids,streams=True).detach()
        codes=owner.interpret.lexical_atoms(ids,codes)
        weights=torch.ones_like(ids,dtype=root.dtype) if heat is None else heat.gather(1,ids)
        scores=readback_scores(root,codes,weights,meaning_start=width)
        candidates=torch.cat((selected,ids),1)
        scores=torch.cat((best,scores),1)
        best,indices=scores.topk(limit,dim=1,sorted=True)
        selected=candidates.gather(1,indices)
        chunks+=1
    valid=selected>=0
    codes=owner.similarity_codebook.lookup_rows(selected.clamp_min(0),streams=True).detach()
    codes=owner.interpret.lexical_atoms(selected,codes)
    codes=torch.where(valid[...,None],codes,0.)
    weights=torch.ones_like(best) if heat is None else heat.gather(1,selected.clamp_min(0))
    weights=torch.where(valid,weights,0.)
    surfaces=[[owner.word_surface_for_row(row) if row>=0 else None for row in batch]
              for batch in selected.cpu().tolist()]
    from WordSurfaces import stage
    byte,byte_valid,present,support=stage(surfaces,owner.word_surface_capacity,
        device=root.device,eos=True,retain_bytes=retain_bytes)
    report=dict(vocabulary=len(rows),chunks=chunks,chunk_size=chunk_size,limit=limit,
                rows=selected.cpu().tolist())
    bank = PrimedSymbols(selected,codes,weights,torch.zeros_like(valid),byte,byte_valid,
                         meaning_start=width,surface_present=present,primitive_support=support)
    # Diagnostics follow retrieval; supplied forms never enter its score or
    # shortlist. One native lexical terminal supplies an exact spelling route.
    model = getattr(owner, '_model', None)
    supplied = getattr(model, '_supplied_training_forms', ())
    report['supplied_forms'] = [dict(form=raw.decode('utf8', 'surrogateescape'),
        admitted=owner.interpret.word_for_form(raw) is not None,
        shortlisted=[raw in row for row in surfaces],
        exact_route_available=[any(form == raw and bool(bank.terminal_valid[b, i])
            for i, form in enumerate(row)) for b, row in enumerate(surfaces)])
        for raw in supplied]
    observe = getattr(model, '_lexical_admission_sink', None)
    if observe is not None:
        observe(report)
    return bank,report


def walk_bank(model,root,bank):
    """Stage the lexical shortlist at the eager entrance to one compiled walk."""
    from dataclasses import replace
    import time
    started=time.monotonic()
    identity=getattr(getattr(getattr(model,'perceptualSpace',None),'percept_store',None),'identity',None)
    retain_bytes=identity is None
    lexical,report=lexical_candidates(model._concept_owner(),root,
        limit=model.reconstruction_basis_limit,retain_bytes=retain_bytes)
    report['elapsed_seconds']=time.monotonic()-started
    model._last_lexical_retrieval=report
    if bank is None:
        result=lexical
    else:
        # Keep structural candidates; lexical availability is independent of
        # current heat. Duplicate identities are harmless to exact STOP.
        support=bank.primitive_support
        if support is None:
            from WordSurfaces import primitive_support
            support=primitive_support(bank.bytes,bank.byte_valid)
        if retain_bytes and bank.bytes.shape[-1] != lexical.bytes.shape[-1]:
            raise ValueError('walk surfaces must share the constructed wordSurfaceCapacity')
        result=replace(bank,rows=torch.cat((bank.rows,lexical.rows),1),
            codes=torch.cat((bank.codes,lexical.codes),1),weights=torch.cat((bank.weights,lexical.weights),1),
            own=torch.cat((bank.own,lexical.own),1),
            bytes=torch.cat((bank.bytes,lexical.bytes),1) if retain_bytes else None,
            byte_valid=torch.cat((bank.byte_valid,lexical.byte_valid),1) if retain_bytes else None,
            surface_present=torch.cat((bank.terminal_valid,lexical.terminal_valid),1),
            primitive_support=torch.cat((support,lexical.primitive_support),1),
            verb_groups=None,
            forms=None if bank.forms is None else torch.cat((bank.forms,lexical.codes),1))
    from FormCentroids import candidates
    groups = None
    language = model.languageSpace
    speech = getattr(language, 'parts_of_speech', None)
    if speech is not None:
        speech.prepare_values()
    if getattr(language, 'verb_action', lambda: None)() is not None:
        owner = model._concept_owner()
        ids = result.rows.new_tensor([[owner.concept_id_at_row(int(row)) or -1
            for row in stream] for stream in result.rows.cpu().tolist()])
        table = language.verb_group_table(owner.components.reference_close, ids, result.codes)
        groups = verb_groups(ids, table)
    return replace(result,form_wholes=candidates(model.wholeSpace,result,owner=model._concept_owner()),verb_groups=groups)


class TypeFamilies(NamedTuple):
    """A, B and native property wholes, in their existing conceptual chart."""
    codes: torch.Tensor
    valid: torch.Tensor
    families: torch.Tensor


def preserve_operator_activations(function):
    """Keep a host-side stored read from replacing live diagnostic state.

    Native numerical kernels publish detached activations during eager
    composition. Their values are useful to the owning forward, but inverse
    candidate evaluation must not publish them as another observed event.
    """
    @wraps(function)
    def read(language, *args, **kwargs):
        if torch.compiler.is_compiling():
            # Numerical kernels already omit host activation publication in a HOP.
            return function(language, *args, **kwargs)
        saved = {}
        for op in (*language._generate_binary_ops, *language._generate_unary_ops):
            for module in (op.modules() if isinstance(op, torch.nn.Module) else (op,)):
                if 'activation' in getattr(module, '__dict__', {}):
                    saved[id(module)] = (module, module.activation)
        try:
            return function(language, *args, **kwargs)
        finally:
            for module, activation in saved.values():
                module.activation = activation
    return read


@torch.no_grad()
def determiner_expansions(language, parent, order, basis, orders, *, binding=None):
    """Realize a lower-order referent through a higher-order description.

    A determiner need not change the point: increasing the description's
    order is progress in this inverse. Native order and binding facts supply
    that context; neither a recorded operation nor its probability is read.
    Marker words are ranked by the existing compose grammar on each pair.
    A bare point, without an order mismatch, licenses no such expansion.
    """
    rules = getattr(language, '_generate_binary_rules', ())
    compose = getattr(language, '_compose_binary_rules', ())
    layer = getattr(getattr(language, 'language_layer', None), 'operation_layer', None)
    if layer is None or not len(basis):
        return {}
    distance = (basis - parent).norm(dim=-1)
    descriptions = (distance <= 1e-4 * max(1., float(parent.norm()))) & (orders == order + 1)
    if not bool(descriptions.any()):
        return {}
    result = {}
    for index, rule in enumerate(rules):
        mode = getattr(rule, 'determiner_mode', None)
        if mode not in ('mint', 'bind') or (binding is not None and mode != binding):
            continue
        key = language._generate_rule_key(rule, 2)
        matches = [i for i, candidate in enumerate(compose)
                   if language._generate_rule_key(candidate, 2) == key]
        if len(matches) != 1:
            continue
        operation = matches[0]
        op = language._generate_binary_ops[index]
        description = basis[descriptions.nonzero()[0, 0]]
        # This is a bounded reverse application of the ordinary learned
        # word/operator association, with no names or vocabulary table.
        pairs = torch.stack((basis, description.expand_as(basis)), 1)
        folded = op.compose(pairs[:, 0], pairs[:, 1])
        _, scores = layer.chooser.score_binary(
            pairs[..., :layer.d_model], folded[:, None, None, :layer.d_model],
            op_indices=torch.tensor([operation], device=basis.device))
        scores = scores.reshape(-1)
        finite = (torch.isfinite(scores) & torch.isfinite(basis).all(-1) & basis.ne(0).any(-1)
                  & (orders >= 0)
                  & ((folded-parent).norm(dim=-1) <= 1e-4 * max(1., float(parent.norm()))))
        if bool(finite.any()):
            marker = int(scores.masked_fill(~finite, -torch.inf).argmax())
            result[index] = (basis[marker], description, int(orders[marker]), order + 1)
    return result


class LiveConstituents:
    """An invocation-only, STM-sized inverse snapshot of composed wholes.

    Values are detached forward activations. No source positions, actions,
    child pointers or original words survive in this unordered candidate set.
    Its lifetime ends with the sentence trial; it never enters LTM.
    """
    def __init__(self, words, word_valid, capacity):
        self.words, self.word_valid = words.detach(), word_valid
        self.codes = words.new_zeros(words.shape[0], int(capacity), words.shape[-1])
        self.valid = torch.zeros(self.codes.shape[:2], device=words.device, dtype=torch.bool)

    def snapshot(self):
        return self.codes.detach().clone(), self.valid.clone()

    @torch.no_grad()
    def restore(self, snapshot, rows):
        codes,valid=snapshot
        if codes.shape!=self.codes.shape or valid.shape!=self.valid.shape:
            raise ValueError('inverse candidates must retain the constructed STM capacity')
        self.codes.copy_(torch.where(rows[:,None,None],codes,self.codes))
        self.valid.copy_(torch.where(rows[:,None],valid,self.valid))

    @torch.no_grad()
    def observe(self, state, rows, support):
        from Memory import STMChunks
        indices = STMChunks.stack_indices(state)
        occupied = ((torch.arange(indices.shape[1], device=indices.device) < state[STMChunks.DEPTH][:, None])
                    & (indices >= 0))
        eligible = occupied & rows[:, None]
        if support is not None:
            eligible = eligible & (support.count_nonzero(-1) >= 2)
        candidates = STMChunks.gather(state[STMChunks.BUFFER], indices.clamp_min(0))
        novel = candidates.ne(0).any(-1) & candidates.isfinite().all(-1)
        known = (self.word_valid[:, None] &
                 self.words[:, None].eq(candidates[:, :, None]).all(-1)).any(-1)
        offer = eligible & novel & ~known
        # Keep admission sequential within a stream. An earlier admission
        # can evict an older duplicate before its next appearance.
        codes, valid = self.codes, self.valid
        for slot in range(candidates.shape[1]):
            value = candidates[:, slot:slot+1]
            add = offer[:, slot] & ~(valid & codes.eq(value).all(-1)).any(-1)
            shifted = torch.cat((codes[:, 1:], value), 1)
            codes = torch.where(add[:, None, None], shifted, codes)
            valid = torch.where(add[:, None], torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), 1), valid)
        self.codes.copy_(codes)
        self.valid.copy_(valid)


def primed_family_rows(heat, members, limit):
    """Rank each page's active members, breaking equal heat by physical row."""
    groups = []
    for seats in members:
        values = heat.index_select(1, seats)
        active = values > 1
        order = values.masked_fill(~active, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :limit]
        chosen = torch.where(active.gather(1, order), seats[order], -1)
        groups.append(torch.nn.functional.pad(chosen, (0, limit - chosen.shape[1]), value=-1))
    return torch.cat(groups, 1)


@torch.no_grad()
def primed_type_families(space, heat, *, limit):
    """Snapshot existing types by family, without minting or reading episodes.

    Dictionary membership is learned. There is no word/POS table: A supplies
    objects, B supplies changes in A's coordinates, and other higher-order
    concepts supply property wholes. Cold and absent columns stay unavailable.
    Each family has the existing reconstruction candidate bound.
    """
    if heat.ndim == 1:
        heat = heat[None]
    B, _ = heat.shape
    book = space.similarity_codebook
    width = book.W.shape[-1]
    components = getattr(space, 'components', None)
    nouns = set(() if components is None else components.individual_ids)
    verbs = set(() if components is None else components.verbs.ids)
    layers = getattr(getattr(space, '_concept_allocator', None), '_layers', None)
    occupied = (range(heat.shape[1]) if layers is None else
                sorted({row for layer in layers.values() for row in layer._tensor_row_keys
                        if 0 <= row < heat.shape[1]}))
    grouped = [[], [], []]
    for row in occupied:
        identity = space.concept_id_at_row(row)
        if identity is not None:
            family = 0 if identity in nouns else 1 if identity in verbs else 2
            if family < 2 or space._row_order(row) > 0:
                grouped[family].append(row)
    members = tuple(torch.tensor(group, device=heat.device, dtype=torch.long) for group in grouped)
    rows = primed_family_rows(heat, members, int(limit))
    valid = rows >= 0
    if book.W.shape[0] > 0:
        codes = book.lookup_rows(rows.clamp_min(0),streams=True).detach()
        codes = torch.where(valid[..., None], codes, 0.)
    else:
        codes = heat.new_zeros(B, 3 * int(limit), width)
    families = torch.arange(3, device=heat.device).repeat_interleave(int(limit))
    return TypeFamilies(codes, valid, families)


def reconstruction_coverage(emitted, expected):
    """Post-read support audit; counts never enter the inverse's decisions.

    A projection can perfectly preserve a head while losing its modifier.
    Numerical recomposition alone cannot certify that reading as complete.
    """
    missing, excess = (expected - emitted).clamp_min(0), (emitted - expected).clamp_min(0)
    return missing, excess, (missing + excess) == 0


def inverse_basis(parent, basis, basis_valid, priming, constituents, constituent_valid):
    if constituents is not None:
        if basis is None or basis_valid is None or constituent_valid is None:
            raise ValueError('structural decoding requires explicit word and constituent masks')
        priming = torch.cat((torch.ones_like(basis_valid, dtype=parent.dtype)
                             if priming is None else priming,
                             constituent_valid.to(parent)), 1)
        basis = torch.cat((basis, constituents.detach()), 1)
        basis_valid = torch.cat((basis_valid, constituent_valid), 1)
    return basis, basis_valid, priming


@preserve_operator_activations
def selected_inverse(language, parent, choice, live, *, basis, basis_valid, priming=None,
                     limit=16, case_bank=None, constituents=None, constituent_valid=None,
                     require_symbols=True, whole_bank=None,action_candidates=None):
    """Pull back the hard choice without retaining every rejected inverse graph."""
    basis, basis_valid, priming = inverse_basis(
        parent, basis, basis_valid, priming, constituents, constituent_valid)
    binary, unary = language._generate_binary_ops, language._generate_unary_ops
    use_binary = live & (choice < len(binary))
    use_unary = live & (choice >= len(binary)) & (choice < len(binary) + len(unary))
    left, right = parent, parent
    compiling = torch.compiler.is_compiling()
    if binary and (compiling or bool(use_binary.any())):
        # reverse_binary_step dispatches only indices selected by a live row,
        # using conditional branches for a captured walk.
        a, b = language.reverse_binary_step(parent, choice, use_binary, ops=binary,
            basis=basis if require_symbols else None,
            basis_valid=basis_valid if require_symbols else None,
            basis_priming=priming, candidate_limit=limit,
            free=require_symbols, case_bank=case_bank, whole_bank=whole_bank,
            action_candidates=action_candidates)
        left = torch.where(use_binary[:, None], a, left)
        right = torch.where(use_binary[:, None], b, right)
    local = choice - len(binary)
    indices = range(len(unary)) if compiling else local[use_unary].unique(sorted=True).tolist()
    for index in indices:
        selected = use_unary & (local == index)
        # A different stream can select this operator. Only its own operand
        # belongs to the inverse's graph.
        operand = torch.where(selected[:, None], parent, .5)
        def apply(value, active):
            result, unavailable = language.generate_unary_step(value, torch.zeros_like(local), active,
                whole_bank=whole_bank, case_bank=case_bank, ops=(unary[index],), return_status=True)
            torch._assert_async((~active | ~unavailable).all(), 'selected unary inverse became unavailable')
            return result.clone()
        if compiling:
            # The stack top can be a strided view of a pair. Give both cond
            # branches the same physical layout that their compiled ABI sees.
            planes = torch.stack((parent, operand))
            a = torch.cond(selected.any(), lambda values, active: apply(values[1], active),
                lambda values, active: values[0].clone(), (planes, selected))
        else:
            a = apply(operand, selected)
        left = torch.where(selected[:, None], a, left)
    return left, right


class InverseMenuRead:
    """One eager CPU walk's bounded cache of exact, detached inverse menus.

    Parameters and dictionary snapshots stay fixed inside a walk. Repeated
    values can reuse their menu while the selected inverse builds its fresh
    pullback each time. A rejected inverse has no backward edge. Capacity
    is the existing stack capacity. Nothing survives the walk or enters a
    model checkpoint.
    """
    def __init__(self, language, capacity):
        self.language, self.capacity = language, int(capacity)
        self.entries, self.next = [], 0
        self.modules = {}
        for op in (*language._generate_binary_ops, *language._generate_unary_ops):
            for module in (op.modules() if isinstance(op, torch.nn.Module) else (op,)):
                self.modules[id(module)] = module

    def read(self, parent, live, **options):
        if not torch.is_grad_enabled():
            for source, active, result, activations in self.entries:
                if torch.equal(parent, source) and torch.equal(live, active):
                    for module, value in activations:
                        module.activation = value
                    return result
        result = inverse_menu(self.language, parent, live, **options)
        activations = tuple((module, module.activation) for module in self.modules.values()
                            if 'activation' in getattr(module, '__dict__', {}))
        entry = (parent.detach().clone(), live.clone(),
                 type(result)(*(value.detach() if torch.is_tensor(value) else value for value in result)), activations)
        if len(self.entries) < self.capacity:
            self.entries.append(entry)
        else:
            self.entries[self.next] = entry
        self.next = (self.next + 1) % self.capacity
        return result


def inverse_menu(language, parent, live, *, basis, basis_valid, priming=None,
                 limit=16, case_bank=None, constituents=None,
                 constituent_valid=None, constituent_families=None, require_symbols=True,
                 terminal_valid=None, whole_bank=None,action_candidates=None):
    from Language import LanguageSpace
    words, word_valid = basis, basis_valid
    terminals = word_valid if terminal_valid is None else word_valid & terminal_valid
    basis, basis_valid, priming = inverse_basis(
        parent, basis, basis_valid, priming, constituents, constituent_valid)
    # Families describe candidate types. Every type is admitted on either
    # side; recomposition and the learned generate policy decide orientation.
    binary, unary = language._generate_binary_ops, language._generate_unary_ops
    lefts, rights, missing = [], [], []
    for op in binary:
        if basis is None and require_symbols:
            left, right, unavailable = parent, parent, live
        else:
            left, right, unavailable = language.reverse_binary_step(
                parent, torch.zeros_like(live, dtype=torch.long), live,
                # This menu entry already owns one operator. Passing the
                # whole catalogue makes a compiled menu trace R dispatches
                # for each of R entries, even though its index is fixed.
                ops=(op,), basis=basis if require_symbols else None,
                basis_valid=basis_valid if require_symbols else None,
                basis_priming=priming, candidate_limit=limit,
                free=require_symbols, return_status=True, case_bank=case_bank, whole_bank=whole_bank,
                action_candidates=action_candidates)
        lefts.append(left); rights.append(right); missing.append(unavailable)
    for op in unary:
        value, unavailable = language.generate_unary_step(
            parent, torch.zeros_like(live, dtype=torch.long), live, return_status=True,
            whole_bank=whole_bank, case_bank=case_bank, ops=(op,))
        unavailable = unavailable | ~value.detach().ne(parent.detach()).any(-1)
        lefts.append(value); rights.append(parent); missing.append(unavailable)
    lefts.append(parent); rights.append(parent); missing.append(torch.zeros_like(live))
    available = ~torch.stack(missing, 1)
    if hasattr(language, 'available_rules'):
        # The final action emits one terminal and pops its operand. A grammar
        # declaring output admits that action when the curriculum opens it.
        output = (language.runs('output').reshape(1) if 'output' in getattr(language, 'generate_operators', ())
                  else torch.ones(1, dtype=torch.bool, device=available.device))
        taught = torch.cat((language.available_rules('generate_binary'),
                            language.available_rules('generate_unary'), output))
        available = available & taught[None]
    # Priming can name an unspelled structural whole. Keep it in the
    # forward search while restricting only STOP to lexical realizations.
    options = ({} if constituents is None and terminal_valid is None else
               dict(terminal_basis=words, terminal_valid=terminals))
    from GenerateOccupation import features as occupation_features
    if require_symbols:
        menu = LanguageSpace.decoder_eligibility(parent,lefts,rights,available,
            binary,basis,basis_valid,case_bank=case_bank,whole_bank=whole_bank,
            details=True,unary_ops=unary,action_candidates=action_candidates,**options)
        return menu._replace(occupation=occupation_features(language, parent, menu.left, menu.right))
    # A caller without symbolic guards still receives explicit residuals.
    layout=next((getattr(getattr(op,'gl',op),'meaning_layout',None)
        for op in (*binary,*unary) if getattr(getattr(op,'gl',op),'meaning_layout',None)),None)
    width=None if layout is None else layout[0]
    folded=[native_recompose(op,parent,lefts[i],rights[i],form_width=width,
        whole_bank=whole_bank,case_bank=case_bank,
        action_context=candidate_action_context(op,rights[i],action_candidates)) for i,op in enumerate(binary)]
    exact_pairs=[]
    for value in folded:
        f,m=absolute_residual(parent,value,width,numeric=True)
        exact_pairs.append((f<=EXACT_RESIDUAL_TOLERANCE)&(m<=EXACT_RESIDUAL_TOLERANCE).all(-1))
    exact_pairs=torch.stack(exact_pairs,1) if exact_pairs else available[:,:0]
    # Nonsymbolic numeric walks retain their declared inverse-domain flags;
    # numeric values are not membership coordinates in the cube.
    proposals=[available[:,i] for i in range(len(binary))]
    menu=eligibility_menu(parent,lefts,rights,available,binary,unary,
        proposals,folded,exact_pairs,available[:,-1],parent,available[:,-1],width,
        whole_bank=whole_bank,case_bank=case_bank,cube_domain=False,action_candidates=action_candidates)
    return menu._replace(occupation=occupation_features(language, parent, menu.left, menu.right))
