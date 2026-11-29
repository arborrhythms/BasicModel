"""Package the current trainer source and frozen inputs for a remote notebook kernel."""
import json
from pathlib import Path
import tarfile
import tempfile

from graded_lessons import ROOT
from training_corpus import assembly_manifest_sha256, sha256_file


def bundle(local_root, output):
    assembly = local_root/'data/corpus/assembly-01'
    manifest = assembly/'manifest.json'
    spec = json.loads((ROOT/'data/training-corpus.json').read_text())
    if assembly_manifest_sha256(manifest) != spec['stages']['B1']['manifest_sha256']:
        raise ValueError('developmental corpus manifest differs from the training plan')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp)/output.name
        with tarfile.open(pending,'w:gz',dereference=True) as archive:
            paths = list((ROOT/'bin').glob('*.py')) + list((ROOT/'bin').glob('*.metal'))
            for pattern in ('*.xml','*.grammar','*.xsd','*.json'):
                paths.extend((ROOT/'data').glob(pattern))
            for name in ('games','felt','math','lessons','assessment'):
                paths.extend(p for p in (ROOT/'data'/name).rglob('*') if p.is_file())
            paths.extend(ROOT / name for name in (
                'test/bounded_tests.py', 'data/eval/stage-models.json', 'data/eval/heldout-cost.json'))
            for path in paths:
                archive.add(path,arcname=path.relative_to(ROOT))
            archive.add(manifest,arcname=manifest.relative_to(local_root))
            for entry in json.loads(manifest.read_text())['shards']:
                if 100 <= int(Path(entry['path']).stem.split('-')[-1]) < 106:
                    path=assembly/entry['path']
                    if sha256_file(path)!=entry['sha256']:
                        raise ValueError(f'changed corpus shard: {path}')
                    archive.add(path,arcname=path.relative_to(local_root))
        pending.replace(output)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=ROOT/'output/colab/trainer.tar.gz')
    args=parser.parse_args()
    bundle(args.local_root,args.output)
    print(args.output)
