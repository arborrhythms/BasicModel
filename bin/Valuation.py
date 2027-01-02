"""Detached, lane-local witnesses. No access to actions from future observations."""
import json
import math
from statistics import pstdev
import torch


def standardize(history, x, floor):
    mean = sum(history)/max(len(history), 1)
    scale = pstdev(history) if history else 0.
    if x is None or len(history) < 32 or scale < floor:
        return 0., mean, scale, 0.
    raw = (x-mean)/scale
    factor = min(1., 2/max(abs(raw), 2.))
    return raw*factor, mean, scale, factor


def value(u, i):
    u, i = u or 0., i or 0.
    return (max(-u, 0)+max(-i, 0))/2, (max(u, 0)+max(i, 0))/2, (u+i)/2


def bits(probabilities):
    return [math.log2(a/b) for a, b in zip(probabilities, probabilities[1:])]


def forecast(table, path, outcome):
    # Joint categorical code for the complete terminated response. One
    # escape symbol. Cold, unseen responses have no within-escape code.
    counts = table.get(None, {})
    if outcome not in counts or sum(counts.values()) < 32:
        return []
    total = sum(counts.values())+len(counts)+1
    base = (counts[outcome]+1)/total
    result = [base]
    for key in path:
        local = table.get(key, {})
        # Bound the likelihood ratio before normalization. Each forecast
        # is within a factor two of the common opening distribution.
        n = sum(local.values())+16
        extra = 0.
        for y, count in local.items():
            marginal = (counts[y]+1)/total
            extra += marginal * count/(count+n*marginal)
        count = local.get(outcome, 0)
        result.append(base*(1+count/(count+n*base))/(1+extra))
    return result


class Ledger:
    def __init__(self, mode='baseline', storage='assisted', trace=None):
        if mode not in ('baseline', 'shadow', 'ucs', 'it', 'blend'):
            raise ValueError(mode)
        if storage not in ('explicit', 'assisted', 'automatic'):
            raise ValueError(storage)
        self.mode, self.storage, self.trace = mode, storage, trace
        self.active = mode in ('ucs', 'it', 'blend')
        self.enabled = mode != 'baseline' or storage == 'automatic' or bool(trace)
        self.history = dict(U=[], I=[])
        self.tables = dict(answer={}, next={})
        self.lanes = {}
        self.sequence = 0
        self.targets = []
        self.inputs = []
        self.forest = None
        self.bank = None
        self.replaying = False

    def save(self):
        return dict(history=self.history, tables=self.tables, lanes=self.lanes,
                    sequence=self.sequence, bank=self.bank,
                    compact=None if self.forest is None else (1, tuple(self.forest)))

    def load(self, saved, resume):
        self.history, self.tables = saved['history'], saved['tables']
        self.sequence = saved['sequence']
        self.lanes = saved['lanes'] if resume else {}
        self.bank = saved['bank'] if resume else None
        self.forest = None
        if resume and saved.get('compact') is not None:
            from CompactSTM import Forest, VERSION
            version, fields = saved['compact']
            if version != VERSION:
                raise ValueError('Incompatible compact STM snapshot')
            self.forest = Forest(*fields)
        self.targets.clear()

    def reset(self, ended):
        for b, end in enumerate(ended):
            if end:
                self.lanes.pop(b, None)
        if self.forest is not None:
            if all(ended):
                self.forest = None
            else:
                mask = torch.zeros_like(self.forest.address, dtype=torch.bool)
                mask[:len(ended)] = torch.as_tensor(ended, device=mask.device)[:len(mask)]
                self.forest = self.forest.reset(mask)
        if all(ended):
            self.bank = None
        elif self.bank is not None:
            for field in self.bank:
                field[[b for b, end in enumerate(ended) if end and b < len(field)]] = 0

    def emit(self, record):
        if self.trace:
            self.file.write(json.dumps(record)+'\n')

    def tick(self, rows, train):
        # A round is a barrier. All lanes see one pre-update snapshot.
        samples = dict(U=[], I=[])
        updates = []
        snapshots = {}
        def score(source, x, frame, witnesses, changes):
            if x is None:
                return
            floor = .05 if source == 'I' else .01
            if source not in snapshots:
                snapshots[source] = standardize(self.history[source], 0., floor)
            _, mean, scale, _ = snapshots[source]
            ready = scale >= floor and len(self.history[source]) >= 32
            factor = min(1., 2*scale/max(abs(x-mean), 2*scale)) if ready else 0.
            rate = factor/(2*scale) if ready else 0.
            z = (x-mean)*rate*2
            benefit, cost, net = value(z, 0)
            assigned = 0.
            # Decision.target is additive. Back up the remaining realized
            # differences to each predecessor within this world step.
            suffix = 0.
            for witness, change in reversed(list(zip(witnesses, changes))):
                suffix += change * rate
                if witness is None or witness[0] < 0 or not ready:
                    continue
                amount = change*rate
                assigned += amount
                if train and self.active and self.mode in ('blend', 'ucs' if source=='U' else 'it'):
                    self.targets.append((*witness, suffix))
            self.emit(dict(frame, event=source, raw=x, mean=mean, scale=scale, factor=factor,
                           z=z, For=benefit, Against=cost, net=net, assigned=assigned,
                           unassigned=net-assigned, shares=[v*rate for v in changes]))
            samples[source].append(x)
            return z

        def resolve(record, outcome):
            kind, table, path, witnesses, frame = record
            p = forecast(table, path, outcome)
            changes = bits(p)
            self.emit(dict(frame, event='forecast', kind=kind, target=outcome,
                           probabilities=p, bits=changes, missing=not p))
            i = score('I', math.fsum(changes) if p else None, frame, witnesses, changes)
            benefit, cost, net = value(frame['external'], i)
            self.emit(dict(frame, event='encounter', internal=i, For=benefit, Against=cost, net=net))
            updates.append((kind, outcome, set(path)))

        for b, observation, u, target, key, action, features, finish, extra in rows:
            if b not in self.lanes:
                self.sequence += 1
                self.lanes[b] = dict(episode=self.sequence, w=0, current=None)
            lane = self.lanes[b]
            if 'path' not in lane:
                lane.update(w=lane['w']+1, k=0, previous=lane['current'], current=observation,
                            path=[], witnesses=[], kind='answer' if target is not None else 'next')
                lane['table'] = self.tables[lane['kind']]
                frame = dict(lane=b, episode=lane['episode'], w=lane['w'], k=0,
                             previous=lane['previous'], training=train)
                lane['frame'] = frame
                self.emit(dict(frame, event='intake', observation=observation, u=u,
                               destination=lane.get('last_id')))
                if 'pending' in lane:
                    resolve(lane.pop('pending'), observation)
                frame['external'] = score('U', u, frame, [lane.pop('last', None)], [u] if u is not None else [])
                lane.pop('last_id', None)
            lane['k'] += 1
            witness = (action, features) if features is not None and action >= 0 else None
            lane['path'].append(key)
            lane['witnesses'].append(witness)
            if witness is not None:
                lane.update(last=witness, last_id=(lane['w'], lane['k']))
            frame = dict(lane['frame'], k=lane['k'])
            self.emit(dict(frame, event='action', action=action, key=key, **extra))
            if finish:
                record = (lane['kind'], lane.pop('table'), lane.pop('path'), lane.pop('witnesses'), frame)
                if target is None:
                    lane['pending'] = record
                elif isinstance(target, str):
                    resolve(record, json.dumps([getattr(target, 'place', 0), str(target)]))
        if train:
            for source, values in samples.items():
                self.history[source] = (self.history[source]+values)[-1024:]
            # Immutable table snapshots survive packing and delayed settlement.
            for kind, outcome, keys in updates:
                table = self.tables[kind].copy()
                for key in [None, *keys]:
                    counts = table.get(key, {}).copy()
                    counts[outcome] = counts.get(outcome, 0)+1
                    table[key] = counts
                self.tables[kind] = table

    def teach(self, session, critic):
        """Fit signed returns with one fixed linear unit conversion.

        Frozen probabilities imply |suffix| <= 2 bits. With a 0.05 bit
        minimum scale this gives 20 internal units and one external.
        """
        from IdentityCredit import teach
        groups = {}
        for index, features, target in self.targets:
            if abs(target) > 21 or not math.isfinite(target):
                raise ValueError('unrepresentable valuation target')
            groups.setdefault(index, []).append((features, target/21))
        for index, rows in groups.items():
            features, values = zip(*rows)
            x = torch.stack(features).to(critic.cost_pi.device)
            y = x.new_tensor(values)
            teach(session, critic, index, x, y, torch.ones_like(y, dtype=torch.bool))
        self.targets.clear()

    def prepare(self, data, split, sources):
        texts = getattr(data, split+'_input')
        def row(i):
            if i < 0:
                return None
            x = json.dumps([texts[i], data.xml_scenes[split][i]])
            u = -data.xml_valence[split][i] if data.xml_observed[split][i] else None
            return x, u, data.text_answers[split][i], data.source_addresses[split][i]['document']
        self.inputs = [[row(i) for i in lane] for lane in sources]

    def consume(self, receipt, train, names, actions_menu=()):
        from contextlib import nullcontext
        actions, features = receipt
        features = features.detach().cpu() if features is not None else None
        if self.replaying:
            return
        with open(self.trace, 'a') if self.trace else nullcontext() as self.file:
            for t, batch in enumerate(actions.detach().cpu().tolist()):
                rows = []
                for b, data in enumerate(batch):
                    live, segment, key, action, finish, tree, pushes = map(int, data[:7])
                    if not live:
                        continue
                    x, u, target, doc = self.inputs[b][segment]
                    if self.lanes.get(b, {}).get('doc', doc) != doc:
                        self.lanes.pop(b)
                    extra = dict(tree=names[tree] if 0 <= tree < len(names) else None,
                                 operator=actions_menu[action] if 0 <= action < len(actions_menu) else None,
                                 push=pushes, legacy=data[7:14], memory=data[14:16],
                                 evicted=int(data[16]), timeout=bool(data[17]), strokes=int(data[18]),
                                 depth=int(data[19]), recorded_cost=data[20], remembered=data[21])
                    f = features[t, b].clone() if features is not None else None
                    rows.append((b, x, u, target, key, action, f, finish, extra))
                if rows:
                    self.tick(rows, train)
                    for b, *_ in rows:
                        self.lanes[b]['doc'] = self.inputs[b][int(batch[b][1])][3]


def open_bank(bank, point, capacity, field=None):
    """Bounded episodic working set. A zero stamp denotes a free cell."""
    b, d = point.shape
    if bank is None:
        bank = (point.new_zeros(b, capacity, d), point.new_zeros(b, capacity, dtype=torch.float32),
                point.new_zeros(b, capacity, dtype=torch.long), point.new_zeros(b, capacity, dtype=torch.bool),
                point.new_zeros(b, dtype=torch.long))
    def resize(t):
        t = t.to(point.device)
        return t[:b] if b <= len(t) else torch.cat((t, t.new_zeros(b-len(t), *t.shape[1:])))
    cells = tuple(map(resize, bank[:5]))
    if field is None:
        return cells
    # Only durable symbol rows survive rollover. The vocabulary can grow
    # between calls. Newly admitted rows carry no evidence of the past.
    previous = torch.zeros_like(field)
    if len(bank) > 5:
        prior = resize(bank[5])
        width = min(prior.size(1), field.size(1))
        previous[:, :width] = prior[:, :width]
    return (*cells, previous)


def exchange(bank, point, bodily, requested, surprise, storable, closed, resident_limit):
    points, affect, stamps, resident, completed = bank[:5]
    available = (stamps > 0) & (stamps <= completed[:, None]) & ~resident
    distance = (points.float()-point[:, None].float()).square().sum(-1)
    rows = torch.arange(len(point), device=point.device)
    index = torch.where(available, distance, float('inf')).argmin(1)
    hit = requested & available.any(1)
    source = torch.where(hit, stamps[rows, index], -requested.long())
    slots = torch.arange(stamps.size(1), device=point.device)
    # Equal initial weights. Evict the first resident on a capacity tie,
    # matching memory_candidates. Eviction only vacates a working seat.
    full = resident.long().sum(1) >= resident_limit
    victim = resident.long().argmax(1)
    drop = hit & full
    evicted = torch.where(drop, stamps[rows, victim], 0)
    resident = resident & ~(drop[:, None] & (victim[:, None] == slots))
    resident = resident | (hit[:, None] & (index[:, None] == slots))
    count = (stamps > 0).long().sum(1)
    already = (stamps > completed[:, None]).any(1)
    full = count >= stamps.size(1)
    reason = torch.where(already, 0, torch.where(~surprise, -1, torch.where(~storable, -2,
                         torch.where(~closed, -3, torch.where(full, -4, 1)))))
    write = (reason[:, None] == 1) & (count[:, None] == slots)
    updated = (torch.where(write[:, :, None], point.detach()[:, None], points),
               torch.where(write, bodily[:, None], affect),
               torch.where(write, completed[:, None]+1, stamps), resident, completed)
    return (*updated, *bank[5:]), points[rows, index], hit, torch.where(hit, affect[rows, index], 0.), reason, source, evicted


def advance_bank(bank, finish, hard, closing=None, *, active):
    # In a serial exam "closed" remains true during every padding tick.
    # Only its rising edge on a live lane ends an observation.
    finish = finish & active
    if closing is not None:
        # Attach the final symbolic field to its existing event identity.
        # No additional memory row, chooser action, pole or charge.
        previous = torch.where(finish[:, None, None], closing.detach().to(bank[5]), bank[5])
        bank = (*bank[:5], previous)
    bank = (*bank[:4], bank[4]+finish.long(), *bank[5:])
    if hard is None:
        return bank
    return tuple(torch.where(hard.view(-1, *([1]*(t.ndim-1))), torch.zeros_like(t), t) for t in bank)
