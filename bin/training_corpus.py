"""The training corpus manifest and its held-out list (item 0.5 plan, section 8).

data/training-corpus.json names every stage in order with its files and
hashes, and lists every held-out set in one place. Part A is tracked data;
part B is local data recorded by hash. The held-out cost set of item 2.0
(H11) is the union of part A's validation splits, data/eval/heldout-cost.json.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path


def normalize(text):
    return ' '.join(text.lower().split())


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


ASSEMBLY_HASH_RULE = 'sha256 of compact sorted JSON excluding assembly_seconds'


def assembly_manifest_sha256(path):
    """Identify the recipe, implementation, sources and rows independently of build time."""
    manifest = json.loads(Path(path).read_text())
    del manifest['assembly_seconds']
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def units(root, *, include_extensions=True):
    """Every part A item as (kind, split, key, sentences), the unit of disjointness."""
    root = Path(root)
    out = []
    lessons = json.loads((root / 'data/lessons/parts-of-speech.json').read_text())
    for stage in lessons['stages']:
        for part, split in (('documents', 'train'), ('heldout', 'heldout')):
            for document in stage[part]:
                for record in document['records']:
                    out.append(('lessons', split, record['key'],
                                tuple(record['sentences']) + ((record['answer'],) if 'answer' in record else ())))
    games = json.loads((root / 'data/games/manifest.json').read_text())
    for entry in games['files']:
        for line in (root / 'data/games' / entry['path']).read_text().splitlines():
            row = json.loads(line)
            out.append(('games', row['split'], row['key'], tuple(row['sources']) + (row['target'],)))
    math = json.loads((root / 'data/math/manifest.json').read_text())
    for grade in math['grades']:
        for line in (root / 'data/math' / grade['file']).read_text().splitlines():
            row = json.loads(line)
            out.append(('math', row['split'], row['document']['key'], tuple(row['document']['sentences'])))
    if include_extensions:
        from AgeChart import early_lessons
        from graded_lessons import cut_probes
        cut = [json.loads(line) for line in (root/'data/math/cut.jsonl').read_text().splitlines()]
        for i, row in enumerate(cut):
            out.append(('cut', 'train', f"{row['stage']}-{i}", (row['text'],)))
        for mark, cases in cut_probes(cut).items():
            for i, parts in enumerate(cases):
                out.append(('cut', 'validation', f'{ord(mark)}-{i}', (''.join(parts),)))
        for split in ('train', 'heldout'):
            early = early_lessons(split, source=root/'data/lessons/early-age.json')
            for task, cases in early.items():
                for i, case in enumerate(cases):
                    out.append(('early', split, f'{task}-{i}', (*case.context, case.text)))
        passages = json.loads((root/'data/lessons/passage-transfer.json').read_text())
        for split, cases in passages.items():
            for i, case in enumerate(cases):
                out.append(('passages', split, str(i), (*case['context'], case['text'])))
        felt = json.loads((root/'data/felt/manifest.json').read_text())
        for entry in felt['files']:
            for line in (root/'data/felt'/entry['path']).read_text().splitlines():
                row = json.loads(line)
                out.append(('felt',row['split'],row['key'],tuple(row['entries'])))
        for kind in ('reading-subgoals', 'exercises'):
            path = root/'data/math'/f'{kind}.jsonl'
            for i, line in enumerate(path.read_text().splitlines()):
                row = json.loads(line)
                out.append((kind, row['split'], f"{row['stage']}-{i}",
                            (*row['context'], row['text'])))
    return out


HELD = ('heldout', 'validation', 'test', 'transfer', 'beyond', 'contrast', 'inference', 'witness', 'haystack', 'generalization')
VALIDATION = {kind: 'validation' for kind in
              ('cut', 'games', 'math', 'felt', 'exercises', 'reading-subgoals', 'passages')}
VALIDATION.update(early='heldout', lessons='heldout')


def unit_text(sentences):
    if any(isinstance(s,dict) for s in sentences):
        return json.dumps(sentences,sort_keys=True,separators=(',',':'))
    return normalize(' '.join(sentences))


def held_out_sentences(items):
    """Sentences that occur in held-out items and in no part A training item."""
    def texts(sentences):
        for s in sentences:
            text = s['text'] if isinstance(s,dict) else s
            if text:
                yield text
    trained = {normalize(s) for kind, split, key, sentences in items if split not in HELD for s in texts(sentences)}
    return sorted({normalize(s) for kind, split, key, sentences in items if split in HELD
                   for s in texts(sentences)} - trained)


def scan_assembly(sqlite_path, sentences):
    """How often each held-out-only sentence occurs in the developmental assembly.

    Recorded, not required to be zero: part B is read after part A's gate,
    so an occurrence matters only to a measurement of part A repeated after
    part B.
    """
    wanted = set(sentences)
    counts = {}
    rows = 0
    with closing(sqlite3.connect(f'file:{sqlite_path}?mode=ro', uri=True)) as connection:
        for (text,) in connection.execute('select text from sentences'):
            rows += 1
            key = normalize(text)
            if key in wanted:
                counts[key] = counts.get(key, 0) + 1
    return rows, counts


def freeze(root, local_root):
    root, local_root = Path(root), Path(local_root)
    assembly = local_root / 'data/corpus/assembly-01'
    shard = local_root / 'data/fineweb/shard_00000.parquet'
    for path in (assembly / 'manifest.json', assembly / 'assembly.sqlite', shard):
        if not path.is_file():
            raise FileNotFoundError(f'{path}: prepare part B before freezing its manifest')
    items = units(root)
    def hashed(path):
        return dict(path=str(path), sha256=sha256_file(root / path))
    validation = [dict(kind=kind, key=key, sha256=hashlib.sha256(unit_text(s).encode()).hexdigest(),
                       sentences=list(s))
                  for kind, split, key, s in items if split == VALIDATION[kind]]
    heldout_cost = dict(schema=1, source='the union of part A validation splits (plan sections 8, 9.1, H11)',
                        items=validation,
                        sha256=hashlib.sha256(json.dumps(validation, sort_keys=True).encode()).hexdigest())
    (root / 'data/eval').mkdir(parents=True, exist_ok=True)
    (root / 'data/eval/heldout-cost.json').write_text(json.dumps(heldout_cost, indent=1, sort_keys=True) + '\n')
    sentences = held_out_sentences(items)
    rows, counts = scan_assembly(assembly / 'assembly.sqlite', sentences)
    scan = dict(sentences_scanned=rows, held_out_sentences=len(sentences),
                held_out_digest=hashlib.sha256('\n'.join(sentences).encode()).hexdigest(),
                occurrences=dict(sorted(counts.items())))
    manifest = dict(
        schema=1,
        order=['A1', 'A2', 'A3', 'B1', 'B2', 'B3'],
        stages=dict(
            A1=dict(name='words only', lessons=['words', 'interpret'],
                    prelude=dict(source='data/math/cut.jsonl', group_by='stage',
                                 order=['single', 'space', 'delimiter', 'digits', 'number-word']),
                    files=[hashed('data/math/cut.jsonl'), hashed('data/lessons/early-age.json'),
                           hashed('data/lessons/parts-of-speech.json'), hashed('data/assessment/vocabulary-reference.json')]),
            A2=dict(name='simple sentences and synthetics',
                    lessons=['clause', 'ask', 'verb', 'modifiers', 'determiners', 'adverb',
                             'prepositions', 'relations'],
                    files=[hashed('data/lessons/parts-of-speech.json'), hashed('data/math/reading-subgoals.jsonl'),
                           hashed('data/games/manifest.json'),
                           hashed('data/felt/manifest.json')]),
            A3=dict(name='math', files=[hashed('data/math/manifest.json'), hashed('data/math/exercises.jsonl'), hashed('data/lessons/passage-transfer.json')]),
            B1=dict(name='developmental text', local=True, path='data/corpus/assembly-01/',
                    recipe=hashed('data/corpus-sources.json'),
                    manifest_hash_rule=ASSEMBLY_HASH_RULE,
                    manifest_sha256=assembly_manifest_sha256(assembly / 'manifest.json')),
            B2=dict(name='NanoChat base corpus', local=True, path='data/fineweb/',
                    shards_on_disk=['shard_00000.parquet'],
                    shard_sha256=sha256_file(shard),
                    split_rule='document index modulo 10: 0 to 7 train, 8 validation, 9 test '
                               '(Data.loadShards; bin/eval_nanochat_grammar.split_name)'),
            B3=dict(name='chat-stage mixture', prepared=False)),
        gate='part B starts only on Alec\'s word after the operator table of A3 (plan section 8)',
        heldout=[
            dict(name='cut.validation', source='data/math/cut.jsonl', rule='eight reserved nonadjacent pairs per delimiter'),
            dict(name='early recall and recognition', source='data/lessons/early-age.json'),
            dict(name='reading subgoals', source='data/math/reading-subgoals.jsonl'),
            dict(name='passage validation and test', source='data/lessons/passage-transfer.json'),
            dict(name='lessons.heldout', source='data/lessons/parts-of-speech.json'),
            dict(name='games.validation, games.test, games.transfer', source='data/games/manifest.json'),
            dict(name='felt validation, test, generalization and contrast', source='data/felt/manifest.json'),
            dict(name='academic and multimodal validation and test', source='data/math/exercises.jsonl'),
            dict(name='math.validation, math.test, math.beyond', source='data/math/manifest.json'),
            dict(name='next-word gate', source='data/eval/nanochat_grammar_gate.json',
                 sha256=sha256_file(root / 'data/eval/nanochat_grammar_gate.json'),
                 rule='its documents are test documents of shard_00000 under B2\'s split rule'),
            dict(name='held-out cost (H11)', source='data/eval/heldout-cost.json',
                 sha256=heldout_cost['sha256']),
            dict(name='item 8 tasks', built=True, source='data/eval/studies/causal-heldout.json',
                 sha256=sha256_file(root/'data/eval/studies/causal-heldout.json')),
            dict(name='6.5 learning tasks', built=True, source='data/eval/studies/learning-heldout.json',
                 sha256=sha256_file(root/'data/eval/studies/learning-heldout.json')),
        ],
        part_b_scan=scan)
    (root / 'data/training-corpus.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    return manifest


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Write data/training-corpus.json.')
    parser.add_argument('command', choices=['freeze'])
    parser.add_argument('--root', default='.')
    parser.add_argument('--local-root', default='.')
    args = parser.parse_args()
    result = freeze(args.root, args.local_root)
    scan = result['part_b_scan']
    print('held-out sentences found in the developmental assembly:',
          None if scan is None else sum(scan['occurrences'].values()), 'of', None if scan is None else scan['held_out_sentences'])
