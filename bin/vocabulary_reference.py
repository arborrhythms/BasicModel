"""Compare elicited vocabulary with the recorded Wordbank production samples."""
import argparse
import json
from pathlib import Path

from training_corpus import sha256_file

ROOT = Path(__file__).resolve().parents[1]
# Independent elicitation prompts. The source questionnaire supplies the
# vocabulary items and the reference data, not answers to these prompts.
ITEMS = {
    'banana': 'Name the long yellow fruit you peel.',
    'broom': 'What tool has bristles for sweeping a floor?',
    'clock': 'What on the wall tells you the time?',
    'fork': 'What utensil has prongs for picking up food?',
    'hammer': 'Which tool drives a nail into wood?',
    'nose': 'Which part of your face lets you smell?',
    'scissors': 'What tool has two blades for cutting paper?',
    'spoon': 'What utensil do you use to scoop soup?',
    'toothbrush': 'What brush do you use to clean your teeth?',
    'towel': 'What do you use to dry yourself after a bath?',
}


def freeze(root, local_root):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    recipe = root/'data/corpus-sources.json'
    directory = local_root/'data/corpus/assembly-01'
    manifest = json.loads((directory/'manifest.json').read_text())
    if sha256_file(recipe) != manifest['recipe_sha256']:
        raise ValueError('Wordbank assembly differs from the frozen recipe')
    instruments = []
    for source in manifest['sources']:
        if source['group'] != 'Wordbank vocabulary':
            continue
        filename = source['url'].rsplit('/', 1)[-1]
        path, = (directory/'sources').glob('*-' + filename)
        if sha256_file(path) != source['sha256']:
            raise ValueError(f'changed Wordbank input: {filename}')
        observations = {}
        for batch in pq.ParquetFile(path).iter_batches(
                columns=['item_definition', 'item_kind', 'age', 'produces']):
            table = pa.Table.from_batches([batch])
            selected = pc.and_(pc.is_in(table['item_definition'], value_set=pa.array(list(ITEMS))),
                               pc.equal(table['item_kind'], 'word'))
            table = table.filter(selected).drop_null()
            table = table.append_column('yes', pc.cast(table['produces'], pa.int64()))
            for row in table.group_by(['item_definition', 'age']).aggregate(
                    [('yes', 'sum'), ('yes', 'count')]).to_pylist():
                counts = observations.setdefault((row['age'], row['item_definition']), [0, 0])
                counts[0] += row['yes_sum']
                counts[1] += row['yes_count']
        by_month = {}
        for (month, word), (yes, total) in sorted(observations.items()):
            by_month.setdefault(month, {})[word] = dict(produced=yes, observed=total)
        instruments.append(dict(source=source['url'], sha256=source['sha256'], months=by_month))
    if not instruments or any(not i['months'] for i in instruments):
        raise ValueError('missing production observations')
    path = root/'data/assessment/vocabulary-reference.json'
    path.write_text(json.dumps(dict(prompts=ITEMS, instruments=instruments), indent=1) + '\n')


def compare(model, years):
    from AgeChart import Question
    from Assessment import _text_row
    spec = json.loads((ROOT/'data/assessment/vocabulary-reference.json').read_text())
    month = round(years * 12)
    report = dict(assessed_years=years, comparison_month=month, instruments=[])
    for instrument in spec['instruments']:
        observed = instrument['months'].get(str(month))
        if observed:
            report['instruments'].append(dict(source=instrument['source'], counts=observed))
    if report['instruments']:
        words = sorted(set().union(*(i['counts'] for i in report['instruments'])))
        cases = [Question(spec['prompts'][word], word) for word in words]
        report['elicited_naming'] = _text_row(model, cases)
    else:
        report['status'] = 'no human observations at this month'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze'])
    parser.add_argument('--local-root', type=Path, default=ROOT)
    freeze(ROOT, parser.parse_args().local_root)
