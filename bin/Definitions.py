"""The words and their objects, read from the concept store's graph.

A word's object is a concept that the word reads and that reads the word,
each through its column (:meth:`Layers.ConceptStore.mutual`). A word's
forms, parts and identity are its description
(``ConceptAllocator.word_descriptions``). Nothing is stored here: the index
is rebuilt from the store when its entries or rows change, or when a
description changes (:meth:`touch`).
"""
import weakref

import torch


def form_key(value):
    return value.decode('utf-8', errors='surrogateescape') if isinstance(value, bytes) else value


class DefinitionIndex:
    def __init__(self, allocator):
        self._allocator = weakref.ref(allocator)
        self._stamp = None
        self.rebuild()

    def __deepcopy__(self, memo):
        import copy
        result = object.__new__(type(self))
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            if name != '_allocator':
                setattr(result, name, copy.deepcopy(value, memo))
        result._allocator = weakref.ref(copy.deepcopy(self._allocator(), memo))
        result._stamp = None
        return result

    def _store(self):
        store = self._allocator()._layers.get(0)
        return store if getattr(store, '_thing_columns', False) else None

    def _current(self):
        allocator, store = self._allocator(), self._store()
        graph = None if store is None else (
            id(store), tuple((id(sigma), sigma._topology) for sigma in store.orders), store._column_key())
        return graph, id(allocator.word_descriptions), len(allocator.word_descriptions), len(allocator.retired)

    def touch(self):
        """A description changed: the next read rebuilds."""
        self._stamp = None

    def _ensure(self):
        if torch.compiler.is_compiling():
            return
        if self._stamp != self._current():
            self.rebuild()

    def rebuild(self):
        self._forms, self._units, self._objects, self._words = {}, {}, {}, {}
        self._object_table = None
        self._word_objects = None
        self._descriptions = {}
        self._identities = {}
        self._stamp = self._current()
        allocator, store = self._allocator(), self._store()
        if store is None:
            return
        words = {word for word in allocator.word_descriptions
                 if word > 0 and word in allocator.concepts and word not in allocator.retired}
        for word in sorted(words):
            row = store.row_of(('concept', word))
            if row is None:
                continue
            objects = []
            for other in store.mutual(row):
                obj = store.concept_of_row(other)
                if obj is not None and obj not in words and obj in allocator.concepts and obj not in allocator.retired:
                    objects.append(int(obj))
            if objects:
                self._index_word(word, sorted(set(objects)))

    def _index_word(self, word, objects):
        value = self._allocator().word_descriptions[word]
        self._descriptions[word] = value
        if value.get('identity_key') is not None:
            self._identities[value['identity_key']] = word
        for form in value['forms']:
            self._forms[form_key(form)] = word
        for parts in value['parts']:
            self._units[tuple(parts)] = word
        self._objects[word] = tuple(objects)
        for obj in objects:
            self._words[obj] = tuple(sorted(set(self._words.get(obj, ())) | {word}))

    @property
    def word_ids(self):
        self._ensure()
        return self._descriptions.keys()

    @property
    def object_ids(self):
        self._ensure()
        return self._words.keys()

    def object_table(self, device):
        """Sorted words and their first object."""
        self._ensure()
        if getattr(self, '_object_table', None) is None or self._object_table[0].device != device:
            words = sorted(self._objects)
            alternatives = [(i, self._objects[w]) for i, w in enumerate(words) if len(self._objects[w]) > 1]
            columns = torch.tensor((words, [self._objects[w][0] for w in words]),
                                   dtype=torch.long, device=device)
            seats = columns.new_tensor([i for i, _ in alternatives])
            self._object_table = (*columns.unbind(), seats, tuple(group for _, group in alternatives))
        return self._object_table

    def word_objects(self, device):
        """Every word's objects, padded once for a batched word read. A
        missing word reads the sentinel row."""
        self._ensure()
        cached = getattr(self, '_word_objects', None)
        if cached is None or cached[0].device != device:
            words = sorted(self._objects)
            width = max(1, max(map(len, self._objects.values()), default=0))
            names = torch.tensor(words, device=device, dtype=torch.long)
            rows = [list(self._objects[word]) + [-1] * (width - len(self._objects[word]))
                    for word in words]
            values = names.new_tensor(rows + [[-1] * width])
            self._word_objects = names, values
        return self._word_objects

    def bound_words(self):
        self._ensure()
        return tuple(self._objects)

    def bound_objects(self):
        self._ensure()
        return tuple(self._words)

    def word(self, *, form=None, unit=None, identity=None):
        self._ensure()
        if identity is not None:
            return self._identities.get(identity)
        if unit is not None:
            key = (int(unit),) if isinstance(unit, int) else tuple(unit)
            got = self._units.get(key)
            if got is not None:
                return got
        return self._forms.get(form_key(form)) if form is not None else None

    def objects(self, word):
        self._ensure()
        return self._objects.get(int(word), ())

    def words(self, obj):
        self._ensure()
        return self._words.get(int(obj), ())

    def description(self, word):
        self._ensure()
        return self._descriptions.get(int(word))

    def deref(self, word, *, selected=None):
        choices = self.objects(word)
        if selected is not None:
            if int(selected) not in choices:
                raise ValueError('selection is not a defined object')
            return int(selected)
        if len(choices) > 1:
            raise ValueError('ambiguous definition requires a selection')
        return choices[0] if choices else None
