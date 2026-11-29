"""Run the developmental curriculum, preserving assessed checkpoints and stage results."""
import argparse
import json
from pathlib import Path

import torch
from AgeChart import Question, early_lessons
from Assessment import assess_age, begin_echo_lesson, _text_row
from graded_lessons import ROOT, LEVELS
from pretrain_to_age import run as train_early, teach
from training_corpus import assembly_manifest_sha256, sha256_file


def checked_rows(directory, entry):
    path = directory / (entry.get('path') or entry['file'])
    if sha256_file(path) != entry['sha256']:
        raise ValueError(f'corpus hash mismatch: {path}')
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def questions(sentences, question=None, answer=None):
    if question is not None and answer is not None:
        yield Question(sentences[question], answer, context=tuple(sentences[:question]))
    else:
        for text in sentences:
            words = text.get('text') if isinstance(text, dict) else text
            yield Question(text, words or None)


def cohorts(local_root):
    data = ROOT/'data'
    spec = json.loads((data/'training-corpus.json').read_text())
    for stage in ('A1','A2','A3'):
        for file in spec['stages'][stage]['files']:
            if sha256_file(ROOT/file['path']) != file['sha256']:
                raise ValueError(f"staged file changed: {file['path']}")
    assembly = local_root/spec['stages']['B1']['path']
    manifest = assembly/'manifest.json'
    if assembly_manifest_sha256(manifest) != spec['stages']['B1']['manifest_sha256']:
        raise ValueError('developmental assembly differs from the frozen recipe')
    # AO-CHILDES repetition measures transfer of reading to real utterances.
    # It has no gold comprehension targets. Keep entire transcripts in their split.
    speech = {}
    for entry in json.loads(manifest.read_text())['shards']:
        stage = int(Path(entry['path']).stem.split('-')[-1])
        if 100 <= stage < 106:
            splits = dict(train=[], validation=[], test=[])
            seen = set()
            for row in checked_rows(assembly,entry):
                part, text = row['split'], row['text']
                if text in seen or len(text.encode()) > 64 or len(splits[part]) >= 32:
                    continue
                seen.add(text)
                splits[part].append(Question(text,text))
                if all(len(group) == 32 for group in splits.values()):
                    break
            speech[stage-100] = splits
    bands = {'words':0, 'interpret':1, 'clause':2, 'modifiers':3, 'prepositions':4, 'relations':5}
    for lesson in json.loads((data/'lessons/parts-of-speech.json').read_text())['stages']:
        splits = {}
        for part, name in [('documents','train'),('heldout','validation')]:
            splits[name] = [q for doc in lesson[part] for row in doc['records']
                            for q in questions(row['sentences'], row.get('question'),row.get('answer'))]
        yield lesson['name'], splits
        if lesson['name'] in bands:
            band = bands[lesson['name']]
            yield f'child-directed-{band}', speech[band]
    for kind in ('games','felt','math'):
        directory = data/kind
        files = json.loads((directory/'manifest.json').read_text())
        for entry in files.get('files',files.get('grades',[])):
            splits = dict(train=[], validation=[], test=[])
            for row in checked_rows(directory,entry):
                part = row['split']
                if part not in splits:
                    continue
                if kind == 'games':
                    q = Question(row['sources'][-1],row['target'],context=tuple(row['sources'][:-1]))
                    splits[part].append(q)
                elif kind == 'felt':
                    splits[part].extend(questions(row['entries'],row['question'],row['answer']))
                else:
                    d = row['document']
                    splits[part].extend(questions(d['sentences'],d['question'],d['answer']))
            yield str(entry.get('path') or entry['file']), splits
    manifest = json.loads((data/'math/manifest.json').read_text())
    entry = next(f for f in manifest['graded_lessons'] if f['file']=='exercises.jsonl')
    rows = list(checked_rows(data/'math',entry))
    for stage in LEVELS:
        yield stage,{part:[Question(r['text'],r['answer'],context=tuple(r['context']))
                           for r in rows if r['split']==part and r['stage']==stage]
                     for part in ('train','validation','test')}


    passages = json.loads((data/'lessons/passage-transfer.json').read_text())
    yield 'passage-transfer', {part:[Question(**row) for row in rows]
                               for part,rows in passages.items()}


def run(config, output, local_root, epochs, resume=None):
    from Models import BaseModel
    from data import Data
    output.mkdir(parents=True,exist_ok=False)
    def prepare(model, optimizer):
        from collections import defaultdict
        manifest = json.loads((ROOT/'data/math/manifest.json').read_text())
        entry = next(f for f in manifest['graded_lessons'] if f['file']=='cut.jsonl')
        groups = defaultdict(list)
        for row in checked_rows(ROOT/'data/math', entry):
            groups[row['stage']].append(Question(row['text'],row['text']))
        begin_echo_lesson(model)
        measurements = []
        probes = [('Felix',' ','rests','.'), ('x',' ','is',' ','five','.')]
        def cuts():
            result = []
            for parts in probes:
                raw = ''.join(parts).encode()
                spans = model.inputSpace._unit_span_fn(raw)
                observed = [raw[a:b].decode() for a,b in spans]
                result.append(dict(input=raw.decode(),expected=parts,observed=observed,
                                   passed=observed==list(parts)))
            return result
        observed_delimiters = {}
        delimiters = sorted({char for case in groups['delimiter'] for char in case.text
                             if char.isascii() and not char.isalnum()})
        def check_delimiters(count):
            for mark in delimiters:
                if mark in observed_delimiters:
                    continue
                # This held-out pair never occurs in the adjacent-pair cut recipe.
                parts = ('Felix',mark,'Anna')
                raw = ''.join(parts).encode()
                observed = [raw[a:b].decode() for a,b in model.inputSpace._unit_span_fn(raw)]
                if observed == list(parts):
                    observed_delimiters[mark] = count
        for stage in ('single','space','delimiter','digits','number-word'):
            repeats = model.perceptualSpace.chunk_promotion_threshold if stage=='single' else 1
            if stage == 'delimiter':
                check_delimiters(0)
                for start in range(0,len(groups[stage]),32):
                    block = groups[stage][start:start+32]
                    teach(model,block,optimizer)
                    check_delimiters(start+len(block))
                (output/'delimiters.json').write_text(json.dumps(
                    {mark:observed_delimiters.get(mark) for mark in delimiters},indent=2)+'\n')
            else:
                for _ in range(repeats):
                    teach(model,groups[stage],optimizer)
            measurements.append(dict(stage=stage,presentations=repeats*len(groups[stage]),cuts=cuts()))
            (output/'cut.json').write_text(json.dumps(measurements,indent=2)+'\n')
        recall = early_lessons('train')['one word']
        names = sorted({q.answer for q in recall})
        teach(model,[Question(name,name) for name in names],optimizer)
        teach(model,[q for q in recall if q.text==recall[0].text],optimizer)
    report = train_early(config,output/'early',1.,epochs,prepare=prepare,resume=resume)
    if report['status'] != 'passed':
        return report['status']
    model,_ = BaseModel.from_config(str(config),data=Data())
    stages = []
    def write():
        tmp = output/'stages.tmp'
        tmp.write_text(json.dumps(stages,indent=2)+'\n')
        tmp.replace(output/'stages.json')
    try:
        checkpoint = output/'early'/report['checkpoints'][-1]
        if not model.load_weights(str(checkpoint),require_match=True):
            raise ValueError('could not restore the assessed early reader')
        model._tensor_peer_while_eager = True
        optimizer = model.getOptimizer()
        previous_age = assess_age(model,all_rows=False)['age']
        for name,split in cohorts(local_root):
            # The chart reaches five years on this text model. Numeric XOR is
            # a separate model shape. Academic gates continue in their own units.
            if name=='linear-equations' and previous_age < 5.:
                remedial = train_early(config,output/'reading-age',5.,epochs,resume=checkpoint)
                if remedial['status']!='passed':
                    return remedial['status']
                checkpoint=output/'reading-age'/remedial['checkpoints'][-1]
                if not model.load_weights(str(checkpoint),require_match=True):
                    raise ValueError('could not restore the qualified reader')
                optimizer=model.getOptimizer()
                previous_age=assess_age(model,all_rows=False)['age']
            record = dict(stage=name,epochs=[],status='training')
            stages.append(record)
            write()
            for epoch in range(epochs):
                teach(model,split['train'],optimizer)
                held = [q for q in split.get('validation', ()) if q.answer is not None]
                if held:
                    with torch.compiler.set_stance('force_eager'):
                        result = _text_row(model,held)
                    record['epochs'].append(result)
                    if result['status'] == 'passed':
                        break
                    if not split['train'] or epoch+1 == epochs:
                        record['status']='unmet'
                        write()
                        return 'unmet'
                else:
                    if not split['train'] and not split.get('test'):
                        raise ValueError(f'{name} has no training or evaluation cases')
                    record['status']='training complete' if split.get('test') else 'practice only'
                    break
            test = [q for q in split.get('test', ()) if q.answer is not None]
            if test:
                with torch.compiler.set_stance('force_eager'):
                    record['test'] = _text_row(model,test)
                if record['test']['status'] != 'passed':
                    record['status']='unmet'
                    write()
                    return 'unmet'
            reading = assess_age(model,all_rows=False)
            record['age'] = reading['age']
            if reading['age'] < previous_age:
                record['status']='regressed'
                write()
                return 'regressed'
            previous_age = reading['age']
            path = output/f'stage-{len(stages):03d}.ckpt'
            model.save_weights(str(path))
            checkpoint = path
            record['checkpoint'] = path.name
            if record['status'] in ('training','training complete'):
                record['status']='passed'
            write()
        return 'course complete'
    finally:
        model.End()


if __name__ == '__main__':
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'data/MM_corpus_lessons.xml')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--local-root',type=Path,default=ROOT)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--resume-early',type=Path,help='continue the early lessons from a working checkpoint')
    parser.add_argument('--smoke',action='store_true',help='exercise one multimodal training step and one held-out read')
    args=parser.parse_args()
    if args.output is None:
        directory=ROOT/'output/education'
        directory.mkdir(parents=True,exist_ok=True)
        args.output=Path(tempfile.mkdtemp(dir=directory))/'run'
    print(f'Education report: {args.output}',flush=True)
    if args.smoke:
        from Models import BaseModel
        from data import Data
        from util import TheDevice
        from graded_lessons import exercises
        args.output.mkdir(parents=True,exist_ok=False)
        with torch.compiler.set_stance('force_eager'):
            model,_=BaseModel.from_config(str(args.model),data=Data())
            model._tensor_peer_while_eager=True
            try:
                cases = {}
                for part in ('train','validation'):
                    row=next(r for r in exercises() if r['stage']=='cardinality' and r['split']==part)
                    cases[part]=Question(row['text'],row['answer'])
                teach(model,[cases['train']],model.getOptimizer())
                report=_text_row(model,[cases['validation']])
                report.update(device=str(TheDevice.get()),training_presentations=1)
                (args.output/'smoke.json').write_text(json.dumps(report,indent=2)+'\n')
            finally:
                model.End()
        print('Completed the notebook training smoke check.',flush=True)
        raise SystemExit(0)
    status=run(args.model,args.output,args.local_root,args.epochs,args.resume_early)
    print(status,flush=True)
    raise SystemExit(0 if status=='course complete' else 1)
