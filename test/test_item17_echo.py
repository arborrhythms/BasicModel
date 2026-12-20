"""The echo test (round 6d of item 1.7, eighteenth pass, item 10; sigma-pi
§19.136): each of the lesson's 19 words alone is the input and the supplied
answer, with no mark or with its mark: what is put in is expected out. Four
cells, each a test of the suite asserting that what the model returns
spells its input, input to output on the model as it runs:

- with the lesson's compose rules, noun/verb generation and no thought rules, the word and the word with its
  mark, each read with the looks the sentence's path takes of itself (one
  for the word, two for the word and its mark); the answer returned
  (`BatchResult.outputPred`) is read;
- with no grammar (a model that reads, `_grammar_free_text_model`), the
  same two, read as one whole (one look); that model has no answer in
  words, so its cells are read by the text its reconstruction puts back.

The pair is supplied as a supervised question is: the data's answers table
(`text_answers['train']`, the text at the question's index) with
`has_supervised_outputs` true and the question `What.supervised(i)`. The
supplied answer enters only the cost (A); a measure takes no step
(`train=False`). Beside each reading, read only: the reconstruction's text,
R and A (the exploit path's `parts`), the input word each look took,
the extents of the last look's slots, whether the
sentence's state has a meaning (`entry.meaning`), the answer's meanings and
its source (`derivation`), and what the output field emitted. Taught by the
model's own training step on the same pairs, round by round, until every
text is echoed in two rounds running or for ``ROUNDS`` rounds (3 by
default; the measure's patience, no bar of a gate). The bounded worker records the run's random streams for replay."""
import os

import pytest
import torch

from Assessment import begin_echo_lesson
from SyntheticMath import ECHO_LEARNING_RATE
from test_item17_own_reading import COUNTING
from test_item17_places import LESSON, model_for, nominate, words_of

WORDS = words_of(LESSON) + COUNTING[:6]


def echo_model(tmp_path, monkeypatch, *, architecture_overrides=None, rules=None):
    """Keep the lesson comprehension grammar and a noun/verb output curriculum."""
    from pathlib import Path
    from xml.etree import ElementTree
    grammar = ElementTree.parse(Path(__file__).resolve().parents[1] / 'data' / 'complete.grammar')
    for section in grammar.iter('thought'):
        for rule in section.findall('rule'):
            section.remove(rule)
    # Named nouns are interpreted, and a verb can unfold its operands.
    # Both compete with emitting a terminal in the ordinary walk.
    for section in grammar.iter('generate'):
        for rule in section.findall('rule'):
            inverse = rule.text.split('=', 1)[1].strip().split('(', 1)[0]
            if inverse not in ('symbolize', 'interpret', 'verb'):
                section.remove(rule)
    path = tmp_path / 'echo.grammar'
    grammar.write(path)
    model = model_for(tmp_path, monkeypatch, rules=rules, grammar=path, architecture_overrides=architecture_overrides)
    assert not model.grammatical_thoughts.operations
    return model


def text(t):
    return bytes(int(v) for v in t.detach().reshape(-1).tolist() if 0 < int(v) < 256).decode('latin1')


def answer_text(value):
    if value is None or value.is_floating_point():
        return None
    return bytes(value.detach().reshape(-1).tolist()).rstrip(b'\0').decode('latin1')


class Observed:
    """Reads, never writes: the reconstruction's text, the answer's
    resolution, the emitted words and the sentence's two costs."""
    def __init__(self, model, monkeypatch):
        import SentenceField
        self.row = {}
        one, resolve, reverse = SentenceField.reconstruction, model._resolve_answer, model.reverseOutput
        import SentencePath
        finish = SentencePath.finish

        def reconstructed(model_, field, **kw):
            result = one(model_, field, **kw)
            self.row['reconstruction'] = text(result.materialize()[0])
            return result

        def resolved(understanding, question, **kw):
            fields = understanding.sentence_states or ()
            self.row['state'] = ['none' if entry is None else
                                 'no meaning' if entry.meaning is None else 'meaning' for entry in fields]
            result = resolve(understanding, question, **kw)
            derivation = result[0] if isinstance(result, tuple) else result
            meanings = getattr(derivation, 'answer_meanings', None)
            self.row['answer meanings'] = None if meanings is None else [len(m) for m in meanings]
            self.row['answer source'] = getattr(derivation, 'row_sources', None)
            return result

        def emitted(*args, **kw):
            result = reverse(*args, **kw)
            self.row['emitted'] = result.texts
            return result

        def finished(*args, **kw):
            path = finish(*args, **kw)
            # The path's two primary costs (`SentenceCredit.components`):
            # R, the expectation, A. The first path is the exploit.
            self.row.setdefault('R, A', tuple(round(float(path.parts[0, i]), 4) for i in (0, 2)))
            return path
        monkeypatch.setattr(SentenceField, 'reconstruction', reconstructed)
        monkeypatch.setattr(model, '_resolve_answer', resolved)
        monkeypatch.setattr(model, 'reverseOutput', emitted)
        monkeypatch.setattr(SentencePath, 'finish', finished)
        from SentenceAttends import Attends
        run = Attends.run

        def looked(path, *args, **kw):
            result = run(path, *args, **kw)
            # The first path's looks: the input's word each look took
            # (its index, -1 for none) and the extents of the last look's slots.
            if path._painted is not None:
                self.row['canvas slots'] = path._painted[0].shape[1]
                self.row['strokes'] = path._painted[3].tolist()
            if 'looks' not in self.row:
                self.row['looks'] = [int(d['index'].reshape(-1)[0]) for d in path.decisions]
                where = getattr(path.fields[-1]['field'], 'where', None) if path.fields else None
                self.row['extents'] = None if where is None else [
                    tuple(int(v) for v in pair) for pair in where[0].reshape(-1, 2).tolist() if pair[1] > pair[0]]
            return result
        monkeypatch.setattr(Attends, 'run', looked)


def echo(model, index, word, *, train, optimizer):
    from What import What
    question = What.supervised(index, split='train')
    with torch.set_grad_enabled(train):
        batch, _ = model.runBatch(train=train, optimizer=optimizer, batchSize=1, split='train',
                                  questions=(question,),
                                  batch_override=(model.inputSpace.prepInput([word]), torch.empty(1, 0)))
    return batch


def read_once(model, index, word, *, answered, train, optimizer):
    """One reading; what the model returns: the answer where the model
    answers, else ``None`` (its reconstruction is read). A measure takes no
    step and teaches nothing online: counted as evidence, the evaluated words
    made the mark a delimiter in the middle of the lesson."""
    from contextlib import nullcontext
    from eval_nanochat_grammar import frozen_online_learning
    with nullcontext() if train else frozen_online_learning(model):
        return _read_once(model, index, word, answered=answered, train=train, optimizer=optimizer)


def _read_once(model, index, word, *, answered, train, optimizer):
    from test_item18_expect import read
    try:
        if answered:
            batch = echo(model, index, word, train=train, optimizer=optimizer)
            return answer_text(None if batch is None else batch.outputPred)
        with torch.set_grad_enabled(train):
            read(model, word, training=train, optimizer=optimizer)
        return None
    finally:
        # Each item is a new document, as in Teacher.teach_stage. Keep
        # the learned vocabulary but end the previous observation's delay.
        model.End()
        model.dispatch_per_row_reset([True])
        model.dispatch_soft_reset()


def cell(tmp_path, monkeypatch, *, mark, grammar, rules=None):
    from reading_fixtures import use_eager_reading
    from test_item17_one_reconstruction import _grammar_free_text_model
    texts = tuple(w + mark for w in WORDS)
    print('cell: the word', 'with its mark' if mark else 'with no mark',
          '| grammar' if grammar else '| no grammar (read by the reconstruction)')
    model = (echo_model(tmp_path, monkeypatch, rules=rules) if grammar else
             _grammar_free_text_model(tmp_path, monkeypatch))
    use_eager_reading(monkeypatch)
    try:
        # The same words in every cell: each nominated alone and with its mark.
        nominate(model, WORDS + tuple(w + '.' for w in WORDS))
        if grammar:
            begin_echo_lesson(model)
            data = model.inputSpace.data
            monkeypatch.setattr(data, 'has_supervised_outputs', True)
            monkeypatch.setattr(data, 'text_answers', {'train': list(texts), 'validation': []})
        observed = Observed(model, monkeypatch)
        optimizer = model.getOptimizer(lr=ECHO_LEARNING_RATE)
        rounds = int(os.environ.get('ROUNDS', '3'))
        running, curve, echoed = 0, [], 0
        for r in range(rounds + 1):
            if r:
                for index, word in enumerate(texts):
                    read_once(model, index, word, answered=grammar, train=True, optimizer=optimizer)
            echoed, R, A = 0, [], []
            misses = []
            for index, word in enumerate(texts):
                observed.row.clear()
                with torch.no_grad():
                    answer = read_once(model, index, word, answered=grammar, train=False, optimizer=optimizer)
                if grammar:
                    assert observed.row['emitted'] == (answer,)
                said = answer if grammar else observed.row.get('reconstruction')
                echoed += said == word
                if said != word:
                    misses.append((word, None if said is None else said[:32],
                                   observed.row.get('strokes')))
                if 'R, A' in observed.row:
                    R.append(observed.row['R, A'][0]); A.append(observed.row['R, A'][1])
                print(f'   {word!r}: returned {said!r} | answer {answer!r} | '
                      + ' | '.join(f'{k} {v}' for k, v in observed.row.items()))
            mean = (round(sum(R) / len(R), 4) if R else None, round(sum(A) / len(A), 4) if A else None)
            curve.append((r, echoed, *mean))
            print(f' round {r}: echoed {echoed} of {len(texts)} | mean R, A {mean} | misses {misses}', flush=True)
            running = running + 1 if echoed == len(texts) else 0
            if running == 2:
                break
        print('curve (round, echoed, mean R, mean A):', curve)
        assert echoed == len(texts), f'{echoed} of {len(texts)} echoed; curve {curve}'
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('serial_loop')
def test_one_look_says_only_the_word_it_read(tmp_path, monkeypatch, eager_reading):
    from Attention import ComposeRounds
    from reading_fixtures import push_action
    model = echo_model(tmp_path, monkeypatch)
    # The units the taught cut makes: a delimiter between each two words,
    # and the closing mark, learned as the space is, a delimiter of its own.
    words = ('This', ' ', 'is', ' ', 'Felix', '.')
    sentence = 'This is Felix.'
    try:
        nominate(model, ('This', 'is', 'Felix', 'Felix.', sentence))
        begin_echo_lesson(model)
        data = model.inputSpace.data
        monkeypatch.setattr(data, 'has_supervised_outputs', True)
        monkeypatch.setattr(data, 'text_answers', {'train': [sentence], 'validation': []})
        # The sentence gets one look. Enqueue interprets its unit and act
        # speaks it in subsequent operator rounds. The look network chooses
        # the unit. This checks what a single look can say and interpret.
        choose = ComposeRounds.choose

        def one_look(rounds, chooser, key, left, **options):
            push = push_action(chooser, options)
            act = push + 1 + model.languageSpace.TREE_OPERATORS.index('act')
            sequence = left.new_tensor([0, push, act, 1], dtype=torch.long)
            options['replay_action'] = sequence.index_select(
                0, rounds.turn.clamp_max(len(sequence) - 1).reshape(1)).expand_as(left)
            return choose(rounds, chooser, key, left, **options)

        monkeypatch.setattr(ComposeRounds, 'choose', one_look)
        observed = Observed(model, monkeypatch)
        answer = read_once(model, 0, sentence, answered=True, train=False, optimizer=model.getOptimizer())
        (look,) = [index for index in observed.row['looks'] if index >= 0]
        assert observed.row['strokes'] == [1]
        assert 0 <= look < len(words)
        assert answer == words[look]
        # A delimiter is said again but is not interpreted: a look that read
        # only one leaves no meaning (plan §9.17.5.13, 2).
        delimiter = model.wholeSpace.delimiter_values('cpu')
        assert observed.row['answer meanings'] == [0 if all(delimiter[c] for c in words[look].encode()) else 1]
    finally:
        model.End()


def test_echo_a_word_with_its_own_look(tmp_path, monkeypatch):
    cell(tmp_path, monkeypatch, mark='', grammar=True)


@pytest.mark.usefixtures('serial_loop')
def test_echo_a_word_and_its_mark_with_its_own_looks(tmp_path, monkeypatch):
    from test_item18_expect import CANONICAL_READING
    # The untaught echo model repeated ask, lift and bind.
    cell(tmp_path, monkeypatch, mark='.', grammar=True, rules=CANONICAL_READING)


@pytest.mark.usefixtures('serial_loop')
def test_echo_a_word_read_whole_by_a_model_that_reads(tmp_path, monkeypatch):
    cell(tmp_path, monkeypatch, mark='', grammar=False)


def test_echo_a_word_and_its_mark_read_whole_by_a_model_that_reads(tmp_path, monkeypatch):
    cell(tmp_path, monkeypatch, mark='.', grammar=False)


def test_echo_a_sentence_of_two_words(tmp_path, monkeypatch):
    """Item 11: each of the lesson's two-word sentences as the input and as
    the supplied answer; the answer returned is read against the input."""
    from reading_fixtures import use_eager_reading
    from test_item17_places import minimal
    one, two, lesson = minimal()
    print('two-word sentences', two)
    model = echo_model(tmp_path, monkeypatch)
    use_eager_reading(monkeypatch)
    try:
        nominate(model, one + two + lesson)
        begin_echo_lesson(model)
        data = model.inputSpace.data
        monkeypatch.setattr(data, 'has_supervised_outputs', True)
        monkeypatch.setattr(data, 'text_answers', {'train': list(two), 'validation': []})
        observed = Observed(model, monkeypatch)
        optimizer = model.getOptimizer(lr=ECHO_LEARNING_RATE)
        rounds = int(os.environ.get('ROUNDS', '3'))
        running, curve, echoed = 0, [], 0
        for r in range(rounds + 1):
            if r:
                for index, sentence in enumerate(two):
                    read_once(model, index, sentence, answered=True, train=True, optimizer=optimizer)
            echoed = 0
            for index, sentence in enumerate(two):
                observed.row.clear()
                with torch.no_grad():
                    answer = read_once(model, index, sentence, answered=True, train=False, optimizer=optimizer)
                echoed += answer == sentence
                print(f'   {sentence!r}: answer {answer!r} | '
                      + ' | '.join(f'{k} {v}' for k, v in observed.row.items()))
            curve.append((r, echoed))
            print(f' round {r}: echoed {echoed} of {len(two)}', flush=True)
            running = running + 1 if echoed == len(two) else 0
            if running == 2:
                break
        assert echoed == len(two), f'{echoed} of {len(two)} echoed; curve {curve}'
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('serial_loop')
def test_the_state_is_enough_for_two_words(tmp_path, monkeypatch):
    """Item 11: the state a two-word sentence leaves, counted on the model
    as it runs, against what two words need: the looks taken, the open
    field's slots, the rows held in STM at a compose round (against `stmCapacity`), the leaves
    under the idea, the answer's meanings and their roles, the output
    canvas slots and operator budget, and the output buffer's places. Read only;
    asserts that none is short of two words (two words and the mark: the
    buffer, the bytes of the sentence), and says which is."""
    import SentenceField
    from util import TheXMLConfig
    from reading_fixtures import use_eager_reading
    from test_item17_places import minimal
    from test_item17_undo_measure import forest_of
    one, two, lesson = minimal()
    # The same echo fixture repeated bind and lift over its first word.
    from test_item18_expect import CANONICAL_READING
    model = echo_model(tmp_path, monkeypatch, rules=CANONICAL_READING)
    use_eager_reading(monkeypatch)
    # The reading and its rounds are supplied, since the model is untaught:
    # the words in the text's order, each pushed, and a rule where offered.
    from reading_fixtures import SourceOrder, take_offered_rules
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_offered_rules(model, monkeypatch)
    try:
        nominate(model, one + two + lesson)
        data = model.inputSpace.data
        monkeypatch.setattr(data, 'has_supervised_outputs', True)
        monkeypatch.setattr(data, 'text_answers', {'train': list(two), 'validation': []})
        observed = Observed(model, monkeypatch)
        held = {}
        observe, one_reconstruction, resolve = (model._sentence_observation, SentenceField.reconstruction,
                                                model._resolve_answer)

        def observation(*args, **kw):
            result = observe(*args, **kw)
            program = result['entries'][0]
            if program is not None and 'leaves' not in held:
                leaves, stack = 0, list(forest_of(model.languageSpace, program))
                while stack:
                    node = stack.pop()
                    if node[0] == 0:
                        leaves += 1
                    else:
                        stack.extend(child for child in node[3:] if isinstance(child, tuple))
                held['leaves'] = leaves
            return result

        def reconstruction(model_, field, **kw):
            where = field.where[0].reshape(-1, 2)
            held.setdefault('slots', int((where[:, 1] > where[:, 0]).sum()))
            return one_reconstruction(model_, field, **kw)

        def resolved(understanding, question, **kw):
            result = resolve(understanding, question, **kw)
            derivation = result[0] if isinstance(result, tuple) else result
            meanings = derivation.answer_meanings[0] if derivation.answer_meanings else ()
            held['meanings'] = len(meanings)
            held['roles'] = sum(int(m.role_mask.sum()) for m in meanings)
            return result
        choose = model.languageSpace.choose_operation

        def chosen(state, row_gate, **kw):
            # The STM's depth at each compose round of the reading.
            held['stm'] = max(held.get('stm', 0), int(state[1].max()))
            return choose(state, row_gate, **kw)
        monkeypatch.setattr(model.languageSpace, 'choose_operation', chosen)
        monkeypatch.setattr(model, '_sentence_observation', observation)
        monkeypatch.setattr(SentenceField, 'reconstruction', reconstruction)
        monkeypatch.setattr(model, '_resolve_answer', resolved)
        sentence = two[0]
        observed.row.clear()
        with torch.no_grad():
            batch = echo(model, 0, sentence, train=False, optimizer=model.getOptimizer())
        text_start, text_end = model.where_registry._ranges['text']
        # The words the cut makes; the delimiters (the space, the closing
        # mark) are no words.
        raw = sentence.encode()
        delimiter = model.wholeSpace.delimiter_values('cpu')
        need = sum(1 for a, z in model.wholeSpace.unit_spans_of_bytes(raw)
                   if not all(bool(delimiter[c]) for c in raw[a:z]))
        counts = {
            'looks taken': sum(1 for index in observed.row.get('looks', ()) if index >= 0),
            "open field's slots": held.get('slots', 0),
            'rows held in STM': held.get('stm', 0),
            'stmCapacity': int(TheXMLConfig.space('ConceptualSpace', 'stmCapacity')),
            'leaves under the idea': held.get('leaves', 0),
            "answer's meanings": held.get('meanings', 0),
            "answer's roles": held.get('roles', 0),
            "motor canvas slots": observed.row['canvas slots'],
            "operator budget": int(model.attention_budget),
            "output buffer's places": text_end - text_start,
        }
        model.End()
        # One meaning may hold every role, and a rule may have put two STM
        # rows into one before the last word is read (the leaves under the
        # idea still count every word); each other count needs one place for
        # each word and the mark, the buffer one for each byte.
        wanted = {name: (len(sentence.encode()) if name == "output buffer's places" else
                         1 if name in ("answer's meanings", 'rows held in STM') else need) for name in counts}
        short = {name: (value, wanted[name]) for name, value in counts.items() if value < wanted[name]}
        print(f'{sentence!r}: needs {need} (words and the mark) | counts {counts} | short {short}')
        assert not short, f'short of two words (value, needed): {short}; counts {counts}'
    finally:
        model.End()

