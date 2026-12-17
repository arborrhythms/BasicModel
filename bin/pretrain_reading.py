"""Compatibility imports and CLI for Teacher's reading course."""
from Teacher import Teacher, main
from TeachingMaterials import (ROOT, LESSON, load_lesson, batches, staged_input, words,
                               presentation, assessment, qualifies, measure)

train_reader = Teacher.train_reader


def run(config, lesson, output):
    # bench_item15 can supply a budgeted reader for this invocation.
    class Reader(Teacher):
        pass
    Reader.train_reader = staticmethod(train_reader)
    return Reader.pretrain_reading(config, lesson, output)

if __name__ == '__main__':
    import sys
    raise SystemExit(main(['--reading', *sys.argv[1:]]))
