"""Identity lesson measurement; labels are consumed only after native closing.

The native observer records selected semantic references and written individual
rows. It never supplies a reading, reference, candidate or target to the model.
Missing references and candidate collisions stay in the unconditional denominator.
This cold baseline is not a learning or rule-retirement certificate.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path
import time

from identity_corpus import DEST, ROOT, curriculum


def load_split(split, directory=DEST):
    texts = [json.loads(s) for s in (directory/f'{split}.text.jsonl').read_text().splitlines()]
    labels = {r['id']:r for s in (directory/f'{split}.labels.jsonl').read_text().splitlines()
              for r in [json.loads(s)]}
    if len(labels)!=len(texts) or set(labels)!={r['id'] for r in texts}:
        raise ValueError('text/label IDs must match exactly')
    return texts, labels


def valid_reference(value):
    # Negative native occurrence addresses are valid; -1 and 0 are sentinels.
    return type(value) is int and value not in (-1,0)


def score_document(label, observation):
    refs = observation.get('references', {})
    result = dict(id=label['id'], family=label['family'], error=observation.get('error'),
                  binding=None, rows=None)
    probe=label['probe']
    if probe:
        candidates=[refs.get(mid) for mid in probe['candidates']]
        selected=refs.get(probe['mention'])
        complete=all(valid_reference(r) for r in candidates)
        distinct=complete and len(set(candidates))==len(candidates)
        selected_index=candidates.index(selected) if distinct and selected in candidates else None
        target_index=probe['candidates'].index(probe['target'])
        # An ID shared by two candidates cannot identify either one.
        result['binding']=dict(candidate_count=probe['candidate_count'],
            recency_rank=probe['recency_rank'], role=probe['role'],
            first_mention_rank=probe['first_mention_rank'], informative=probe['informative'],
            candidate_coverage=sum(valid_reference(r) for r in candidates)/len(candidates),
            collision=complete and not distinct, resolved=selected_index is not None,
            correct=selected_index==target_index if selected_index is not None else False,
            chance=1/len(candidates), selected_index=selected_index, target_index=target_index,
            selected_reference=selected, candidate_references=candidates)
        mentions={m['id']:m for m in label['mentions']}
        ranked=sorted(range(len(candidates)),key=lambda i:(mentions[probe['candidates'][i]]['sentence'],
                        mentions[probe['candidates'][i]]['word']),reverse=True)
        result['binding']['selected_recency_rank']=(None if selected_index is None else ranked.index(selected_index))
    pair=label['row_pair']
    if pair:
        values=[refs.get(mid) for mid in pair['mentions']]
        resolved=all(valid_reference(v) for v in values)
        actual=len(set(values)) if resolved else None
        result['rows']=dict(expected=pair['expected'], actual=actual, resolved=resolved,
                            correct=actual==pair['expected'], references=values)
    return result


def summarize(results):
    groups=defaultdict(list)
    for row in results:
        b=row.get('binding')
        if b:
            for name in ('all',f"family={row['family']}",f"candidates={b['candidate_count']}",
                         f"recency={b['recency_rank']}",f"role={b['role']}",
                         f"first_mention={b['first_mention_rank']}",
                         f"cell={b['candidate_count']}/{b['recency_rank']}/{b['role']}"):
                groups[name].append(b)
        if row.get('rows'):
            groups[f"rows={row['family']}/{row['rows']['expected']}"].append(row['rows'])
    summary={}
    for name, values in sorted(groups.items()):
        n=len(values); resolved=sum(v['resolved'] for v in values)
        summary[name]=dict(n=n, correct=sum(v['correct'] for v in values),
            accuracy=sum(v['correct'] for v in values)/n, resolved=resolved,
            coverage=resolved/n,
            conditional_accuracy=(sum(v['correct'] for v in values)/resolved if resolved else None))
        if 'candidate_count' in values[0]:
            summary[name].update(chance=sum(v['chance'] for v in values)/n,
                candidate_coverage=sum(v['candidate_coverage'] for v in values)/n,
                collisions=sum(v['collision'] for v in values),
                selects_recent=sum(v['selected_recency_rank']==0 for v in values)/n,
                informative=all(v['informative'] for v in values))
    return dict(documents=len(results), errors=sum(r.get('error') is not None for r in results), groups=summary)


def supplied_answers(doc, label):
    """The answer the output side is given for each sentence of ``doc``, or ``None``.

    Only a pronoun whose referent is named by a kind word of the same
    document is answered, with that word. The reader is never told which
    earlier mention it is: the word reaches the model as an output target
    alone, the way a math lesson's answer does.
    """
    answers = [None] * len(doc['sentences'])
    probe = label['probe']
    if probe and probe.get('informative'):
        mentions = {m['id']: m for m in label['mentions']}
        mention = mentions[probe['mention']]
        if mention['entity'] in {m['form'] for m in label['mentions'] if m['id'] != mention['id']}:
            answers[mention['sentence']] = mention['entity']
    return answers


def control_observation(label, policy):
    """Evaluator sanity controls. These are never native-model observations."""
    entities=list(dict.fromkeys(m['entity'] for m in label['mentions']))
    refs={m['id']:100+entities.index(m['entity']) for m in label['mentions']}
    probe=label['probe']
    if probe and policy=='recent':
        mentions={m['id']:m for m in label['mentions']}
        recent=max(probe['candidates'],key=lambda mid:(mentions[mid]['sentence'],mentions[mid]['word']))
        refs[probe['mention']]=refs[recent]
    return dict(references=refs)


def journal_requests(language, program):
    """Read selected identities from the kept journal, including discarded subtrees."""
    from Occurrence import operand_name
    if program.identity_actions is None:
        return {}
    def reference(handle):
        if handle <= 0:
            return -1
        kind, source, resolved = map(int, program.identity_origins[handle-1])
        if not resolved:
            return 0
        if kind == 2:
            return operand_name(source)
        if kind in (1,5):
            return source
        return -1 if kind in (3,4) else 0
    requests, stack = {}, []
    for at, (kind, local, leaf) in enumerate(program.actions.tolist()):
        if kind < 0:
            break
        if kind == 0:
            stack.append((leaf,))
            handle = int(program.identity_leaves[leaf])
            if handle:
                requests[leaf] = reference(handle)
            continue
        if kind == 3:
            stack[-2:] = reversed(stack[-2:])
            continue
        rule = (language._compose_binary_rules if kind == 1 else language._compose_unary_rules)[local]
        position = max(0,leaf) if kind == 2 else 0
        if position:
            stack.append(stack.pop(-1-position))
        arity = 1 if kind == 2 or rule.method_name == 'bind' else 2
        operands = stack[-arity:]
        del stack[-arity:]
        leaves = tuple(i for operand in operands for i in operand)
        if rule.method_name == 'bind' or getattr(rule,'order_delta',0):
            result, chosen = map(int, program.identity_actions[at,(0,4)])
            for i in leaves:
                if result > 0:
                    requests[i] = reference(chosen if chosen > 0 else result)
                else:
                    requests.pop(i,None)
        stack.append(leaves)
        if position:
            stack.insert(len(stack)-1-position,stack.pop())
    return requests


@contextmanager
def native_observer(model, *, documents=None):
    """Read-only taps on the chosen journal and the existing row writer.

    First/second mention offsets are *grading* provenance. Mode names never
    enter the metrics. The kept identity journal supplies the selections;
    the writer supplies actual addresses for newly retained occurrences.
    """
    import torch
    captured={}; current_doc_sid={}; close_audits={}
    model._reference_close_audit = {}
    source_leaves = {}
    observe=model._sentence_observation
    store=model.symbolSpace.ltm_store
    def _doc_sentence(b, sid):
        rows = getattr(model, '_sentence_sources', ())
        if b < len(rows) and rows[b]:
            from Occurrence import address_at
            return int(address_at(model, b, int(sid))[1]) - 1  # Occurrence reserves zero
        return int(sid)
    def _drain_close_audits():
        pending = getattr(model, '_reference_close_audit', None)
        if not pending:
            return
        for (aud_sid, aud_b), records in list(pending.items()):
            doc_sid = current_doc_sid.get(aud_b, int(aud_sid))
            close_audits[(doc_sid, aud_b)] = pending.pop((aud_sid, aud_b))
    def observation(state,sid,active,**kwargs):
        _drain_close_audits()
        value=observe(state,sid,active,**kwargs)
        if not kwargs.get('admit'):
            return value
        positions=model._parse_program(sid)[0]
        isp=model.inputSpace
        entries=value['entries']
        B=len(entries)
        rows = getattr(model, '_sentence_sources', ())
        for b,program in enumerate(entries):
            if active is not None and torch.is_tensor(active) and b < len(active) and not bool(active[b]):
                continue
            if program is None and rows and (b >= len(rows) or not rows[b]):
                continue
            doc_sid = _doc_sentence(b, sid)
            current_doc_sid[b] = doc_sid
            slot_records = captured.setdefault(doc_sid, [dict(tokens={}) for _ in range(B)])
            if len(slot_records) < B:
                slot_records.extend(dict(tokens={}) for _ in range(B - len(slot_records)))
            tokens={}
            if program is not None:
                source=isp._word_active_mask[b].nonzero().flatten().tolist()
                if documents is not None:
                    # The space cut emits separator leaves. The public corpus
                    # indexes words only, regardless of the order of pushes.
                    text = documents[b]['sentences'][doc_sid]
                    source = [pos for pos, (start, end) in zip(
                        source, isp._unit_span_fn(text), strict=True)
                        if text[start:end].strip()]
                requests=journal_requests(model.attention.control,program)
                addresses = getattr(program, 'source_positions', None)
                if addresses is None:
                    addresses = positions[b]
                for leaf,position in enumerate(addresses.tolist()):
                    if position<0 or leaf>=len(program.word_rows) or position not in source:
                        continue
                    word=source.index(position)
                    source_leaves[doc_sid, b, leaf] = word
                    reference=requests.get(leaf)
                    reason = (None if valid_reference(reference) else
                              'mint_awaits_row_write' if reference == -1 else
                              'selected_open_reference' if reference == 0 else
                              'no_individual_request')
                    tokens[word]=dict(reference=reference if valid_reference(reference) else None,
                        selected_reference=reference, missing_reason=reason,
                        word_id=int(program.word_ids[leaf]), source_position=position,
                        requested=leaf in requests,
                        source='selected' if valid_reference(reference) else 'unresolved')
            slot_records[b] = dict(tokens=tokens)
            if state is not None and program is None:
                from Memory import STMChunks
                depth = int(state[0][STMChunks.DEPTH][b])
                slot_records[b].update(depth=depth, rdepth=int(state[1][11][b, sid]),
                    pushed=int((positions[b] >= 0).sum()),
                    missing_reason=('unjoined_roots' if depth > 1 else
                                    'no_admitted_program' if depth else 'empty_reading'))
        return value
    def writing(write,target,clause,*args,**kwargs):
        row=write(clause,*args,**kwargs)
        b=kwargs.get('stream',-1)
        doc_sid=current_doc_sid.get(b)
        if doc_sid is not None and doc_sid in captured and 0<=b<len(captured[doc_sid]):
            written=kwargs.get('written_rows') or {}
            by_word, by_position = defaultdict(set), defaultdict(set)
            def visit(node):
                index=written.get(id(node))
                # A sentence and its owned NP can share an order and head.
                # Follow the writer's actual head reference instead of
                # counting the enclosing sentence as another individual.
                head=node.refs[0]
                child=(node.children[head[1]] if isinstance(head,tuple) else None)
                owns_head=(child is not None and child.reference_request and
                           child.subject_word_id==node.subject_word_id)
                if index is not None and node.reference_request and not owns_head:
                    from Occurrence import operand_name
                    address = operand_name(target.row_name(index)) if isinstance(index, int) else index[1]
                    if node.subject_word_id is not None and node.subject_word_id > 0:
                        by_word[node.subject_word_id].add(address)
                    for leaf in node.reference_request.get('leaves', ()):
                        position = source_leaves.get((doc_sid, b, leaf))
                        if position is not None:
                            by_position[position].add(address)
                for child in (*node.children,*node.companions): visit(child)
            visit(clause)
            for position, token in captured[doc_sid][b]['tokens'].items():
                # An empty lexicon assigns -1 to every leaf. Never give
                # unrelated mentions the same reference via that sentinel.
                matches = by_position.get(position, by_word.get(token['word_id'], set()))
                if (token['selected_reference']==-1 and token['requested']
                        and not valid_reference(token['reference'])):
                    if len(matches)==1:
                        token.update(reference=next(iter(matches)),source='written individual',
                                     missing_reason=None)
                    else:
                        token.update(missing_reason=('mint_not_retained_in_written_clause' if not matches
                                                     else 'ambiguous_written_individuals'),
                                     written_candidates=sorted(matches))
        return row
    import pytest
    from functools import partial
    from reading_fixtures import wrap_ltm_method
    patches=pytest.MonkeyPatch()
    model._sentence_observation=observation
    wrap_ltm_method(store,'write_clause',lambda write,target: partial(writing,write,target),patches)
    try: yield captured
    finally:
        # Grade after the document closes. Revision may have re-tied an
        # earlier occurrence; its address, not the initial choice, is final.
        _drain_close_audits()
        for (doc_sid, b), records in close_audits.items():
            for record in records:
                index = store.index_of_row(record['occurrence'])
                reference = None
                if index is not None:
                    occurrence = store.occurrence_of(index)
                    reference = model.conceptualSpace.mtm.token_of(occurrence) or record['reference']
                    if isinstance(reference, tuple):
                        from Occurrence import operand_name
                        reference = operand_name(reference[-1]) if reference[0] == 'ltm' else reference[-1]
                for leaf in record['leaves']:
                    word = source_leaves.get((doc_sid, b, leaf))
                    if word is None or doc_sid not in captured or b >= len(captured[doc_sid]):
                        continue
                    token = captured[doc_sid][b]['tokens'].get(word)
                    if token is not None:
                        token.update(reference=reference if valid_reference(reference) else None,
                            occurrence=record['occurrence'], source='document close',
                            missing_reason=(None if valid_reference(reference) else
                                'occurrence_no_longer_accessible' if index is None else record['missing_reason']))
        model._sentence_observation=observe; patches.undo()


def grade_capture(label, captured, batch_row):
    refs={}; provenance={}
    for mention in label['mentions']:
        entries=captured.get(mention['sentence'],())
        if batch_row >= len(entries):
            token = dict(reference=None, missing_reason='sentence_not_observed')
        else:
            record = entries[batch_row]
            word = record['tokens'].get(mention['word'])
            if word is None:
                token = dict(record, reference=None)
                del token['tokens']
                token.setdefault('missing_reason', 'leaf_not_admitted')
            else:
                token = dict(word)
        if token.get('missing_reason')=='mint_awaits_row_write':
            token['missing_reason']='no_clause_write_observed'
        refs[mention['id']]=token.get('reference')
        provenance[mention['id']]=token
    return dict(references=refs,provenance=provenance)


def run(args):
    import tempfile
    import traceback
    import warnings
    import pytest
    import torch
    import util
    from What import What
    from bounded_tests import source_snapshot
    from test_compiled_word_chunk import _tiny_canonical_model
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)  # Measurement reproducibility; never an assertion.
    stage = getattr(args, 'stage5', None)
    if not stage:
        util.TheCompileBackend='none'
    source=source_snapshot(ROOT)
    corpus_before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DEST.glob('*') if p.is_file()}
    texts,labels=load_split(args.split)
    train_texts,train_labels=load_split(args.train_split)
    supervise=bool(getattr(args,'supervise_answers',False))
    if stage:
        texts = [doc for doc in texts if labels[doc['id']]['family'] in
                 ('pronoun', 'determiner', 'determiner_conflict', 'same_kind')]
        if not texts:
            raise ValueError('empty Stage 5 evaluation split')
    if args.limit is not None: texts=texts[:args.limit]
    if getattr(args, 'length_order', True):
        # Shorter sentences first; ``--train-limit`` then keeps the shortest.
        train_texts=curriculum(train_texts)
    if args.train_limit is not None: train_texts=train_texts[:args.train_limit]
    args.out.mkdir(parents=True,exist_ok=True)
    results=[]; observed=[]; start=time.monotonic(); trained=0; failure=None
    from MemberCut import measurement_draws
    with measurement_draws(args.seed), tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        if stage:
            from bench_sentence_speed import _build_model_and_data
            from test_item10_sentence_bricks import _install_space_cut
            import xml.etree.ElementTree as ET
            xml = ET.parse(ROOT/'data'/'BasicModel_dev4096.xml')
            architecture = xml.find('architecture')
            flags = {
                     'bindTargetCritic': stage == 'bind',
                     'NormalizeConcepts': args.normalize_concepts,
                     'twoWayPump': args.two_way_pump,
                     'fourCortices': args.four_cortices,
                     'normalizationUnexplainedMass': args.unexplained_mass}
            for key, enabled in flags.items():
                node = architecture.find(key)
                if node is None:
                    parent, _, name = key.rpartition('/')
                    node = ET.SubElement(architecture.find(parent) if parent else architecture, name)
                node.text = str(enabled).lower()
            if args.attention_heads is not None:
                if args.attention_heads < 1:
                    raise ValueError('--attention-heads must be positive')
                heads_node = architecture.find('attentionHeads')
                if heads_node is None:
                    heads_node = ET.SubElement(architecture, 'attentionHeads')
                heads_node.text = str(int(args.attention_heads))
            config = args.out/'model.xml'
            xml.write(config, encoding='unicode')
            model, optimizer, device = _build_model_and_data(config, 'math_chain', args.seed)
            _install_space_cut(patch, model)
            from LocalLearning import LocalLearningSession
            if not isinstance(optimizer, LocalLearningSession):
                raise RuntimeError('unexpected optimizer on the local path')
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model=_tiny_canonical_model(Path(tmp),patch,input_width=128,word_buckets='64',
                    concept_rows=4096,training_overrides={'reconstructionPlacement':'eager'})
            (args.out/'model.xml').write_text((Path(tmp)/'tiny_chunk_model.xml').read_text())
            optimizer=model.getOptimizer(lr=.003) if args.epochs else None
            device = 'cpu'
        model._tensor_peer_while_eager=True; model.environment.checkpoint_every_batches=0
        model.inputSpace.data.has_supervised_outputs=False
        data=model.inputSpace.data
        decisions = Counter()
        if stage:
            # Count only held-out turns up to the first done per lane. The
            # action column survives a failed execution, unlike rule.
            from SentenceAttends import Attends
            run_loop = Attends._run_compose_loop
            def observe_choices(reader):
                result = run_loop(reader)
                if not model.training:
                    rounds = reader._compose_rounds
                    history = rounds.history
                    for live, actions in zip(reader.present.tolist(), history.action.T.tolist(), strict=True):
                        if live:
                            for action in actions:
                                if action < 0:
                                    break
                                decisions[action] += 1
                                if action == 1:
                                    break
                return result
            patch.setattr(Attends, '_run_compose_loop', observe_choices)
        plans=[('train',train_texts)]*args.epochs+[('evaluation',texts)]
        try:
            for epoch,(phase,selected) in enumerate(plans):
                training=phase=='train'
                if training:
                    model.begin_presentation()
                for offset in range(0,len(selected),args.batch_size):
                    batch=selected[offset:offset+args.batch_size]; B=len(batch)
                    # The model sees only the public text and opaque document
                    # addresses. Gold candidate lists/roles remain in the grader.
                    addresses=[]; indices=[]
                    split='train' if training else 'validation'
                    for doc in batch:
                        indices.append([])
                        for sid,_ in enumerate(doc['sentences']):
                            indices[-1].append(len(addresses))
                            addresses.append(dict(document=doc['id'],sentence=sid,document_key=doc['id'],
                                                  sentence_index=sid,split=split))
                    data.source_addresses={split:addresses}
                    answered=supervise and training
                    if answered:
                        # One answer per address, then a silent row for a lane
                        # whose document has already ended.
                        data.text_answers={split:[answer for doc in batch for answer in
                                                  supplied_answers(doc,train_labels[doc['id']])]+[None]}
                    data.has_supervised_outputs=answered
                    captured={}; error=None
                    try:
                        max_sents=max(len(doc['sentences']) for doc in batch)
                        with native_observer(model, documents=batch if stage else None) as captured,torch.no_grad(),warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            for s_idx in range(max_sents):
                                step_texts=[doc['sentences'][s_idx] if s_idx<len(doc['sentences']) else '' for doc in batch]
                                step_rows=[[indices[b][s_idx]] if s_idx<len(indices[b]) else [] for b in range(B)]
                                inputs=model.inputSpace.prepInput(step_texts)
                                model.runBatch(train=training,optimizer=optimizer,batchNum=offset//args.batch_size,
                                    batchSize=B,split=split,batch_override=(inputs,torch.empty(B,0,device=device)),source_rows=step_rows,
                                    questions=(tuple(What.supervised(step_rows[b][0] if step_rows[b] else len(addresses),split=split)
                                                     for b in range(B)) if answered else
                                               tuple(What.present(b,split=split) for b in range(B))))
                                if s_idx+1<max_sents:
                                    model.flush_word_buffers(); model.dispatch_sentence_soft_reset([False]*B)
                                    model.dispatch_soft_reset(); model.post_tick_compact()
                    except Exception:
                        error=traceback.format_exc()
                    if training:
                        if error is None: trained+=B
                    else:
                        for b,doc in enumerate(batch):
                            label=labels[doc['id']]
                            obs=grade_capture(label,captured,b) if error is None else dict(references={},error=error)
                            observed.append(dict(id=doc['id'],**obs)); results.append(score_document(label,obs))
                    progress=dict(phase=phase,epoch=epoch,completed=offset+B,selected=len(selected),
                                  trained=trained,error=error)
                    (args.out/'progress.json').write_text(json.dumps(progress)+'\n')
                    print(json.dumps(progress),flush=True)
                    # Failed native batches are not rerolled or bypassed. All
                    # remaining evaluation cases stay in the denominator.
                    if error is not None:
                        failure=error; break
                    model.flush_word_buffers(); model.dispatch_sentence_soft_reset([True]*B)
                    model.dispatch_per_row_reset([True]*B); model.dispatch_soft_reset(); model.post_tick_compact()
                if failure is not None:break
            if failure is not None:
                done={r['id'] for r in results}
                for doc in texts:
                    if doc['id'] in done:continue
                    obs=dict(references={},error='not run after native batch failure')
                    observed.append(dict(id=doc['id'],**obs)); results.append(score_document(labels[doc['id']],obs))
            component_columns=len(model._concept_owner().components.individual_ids)
        finally:model.End()
    controls={name:summarize([score_document(labels[d['id']],control_observation(labels[d['id']],name))
                            for d in texts]) for name in ('oracle','recent')}
    report=dict(stage5=stage, protocol='native text; no forced reading, binding label supervision or rule retirement',
        supervised_answers=supervise,
        seed=args.seed, split=args.split, selected=len(texts), train_split=args.train_split,
        epochs=args.epochs, length_order=bool(getattr(args, 'length_order', True)), training_documents=trained, requested_training_documents=len(train_texts)*args.epochs,
        failure=failure, corpus_sha256=corpus_before, seconds=time.monotonic()-start,
        source_manifest=source, component_columns=component_columns,
        held_out_actions=dict(decisions), summary=summarize(results), controls=controls, results=results)
    (args.out/'observations.json').write_text(json.dumps(observed,indent=2)+'\n')
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    assert source_snapshot(ROOT)==source,'source changed during measurement'
    assert {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DEST.glob('*') if p.is_file()}==corpus_before
    print(json.dumps(report['summary'],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=('eval','reversed_eval'),default='eval')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--unexplained-mass',action='store_true')
    parser.add_argument('--stage5', choices=('cost','bind'))
    parser.add_argument('--two-way-pump', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--four-cortices', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--attention-heads', type=int, default=None)
    parser.add_argument('--normalize-concepts', action='store_true')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--epochs',type=int,default=0)
    parser.add_argument('--train-split',choices=('train','biased_train'),default='train')
    parser.add_argument('--train-limit',type=int)
    parser.add_argument('--supervise-answers', action='store_true',
                        help='supply each training pronoun sentence its referent word as the output answer; evaluation is never answered')
    parser.add_argument('--length-order', action=argparse.BooleanOptionalAction, default=True,
                        help='teach shorter documents first (default); --no-length-order keeps the generator order')
    args = parser.parse_args()
    if args.seed is None:
        import secrets
        args.seed = secrets.randbits(32)
    run(args)
    if args.stage5:
        result = json.loads((args.out/'results.json').read_text())
        if result['failure'] or result['summary']['errors'] or result['training_documents'] != result['requested_training_documents']:
            raise SystemExit('incomplete Stage 5 measurement')
