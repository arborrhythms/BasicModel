"""Blind, isolated checkpoint replays, with matched controls and optional distractor removal."""
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

from Assessment import qualify_checkpoint


def run(report, out):
    stage, = json.loads(report.read_text())['stages']
    modes = ['natural', 'no-stm', 'no-recall', 'no-decay']
    for single in ([False, True] if stage['stage'] == 'degraded_word' else [False]):
        for mode in modes:
            os.environ['BASICMODEL_STM_CONTROL'] = mode
            root = out / (('single-' if single else '')+mode)
            root.mkdir(parents=True, exist_ok=True)
            recipe = ET.parse(stage['config'])
            recipe.find('architecture/valuationTrace').text = str((root/'events.jsonl').resolve())
            recipe.write(root/'config.xml')
            tree = ET.parse(stage['test'])
            if single:
                for case in tree.getroot():
                    first, second, probe = case.findall('turn')
                    case.remove(second if first.findtext('text').startswith(probe.findtext('text')) else first)
            tree.write(root/'test.xml')
            result = qualify_checkpoint(root/'config.xml', stage['checkpoint'], root/'test.xml')
            (root/'result.json').write_text(json.dumps(result))
            print(root, result['passed'], result['total'], result['collapsed'], result['operators'], flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
