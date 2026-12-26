"""Fixed-shape grammatical clause scope carried beside the numerical STM."""
import torch
from torch import nn
from ClauseRow import predicate_identity


_RELATIVE_PREDICATES = tuple(predicate_identity(name) for name in ('part', 'implies'))


class ClauseScope(nn.Module):
    """Each occupied slot carries its kind and a native or trial-local reference.

    Durable references may use either int64 sign. LOCAL marks a temporary
    relative clause in this derivation's journal; the winning closing resolves
    it to a shared row. Absolute clauses retain their numerical point.
    """
    RELATIVE, GENERIC, SENTENCE, PREDICATE, LOCAL, DETERMINED = 1, 2, 4, 8, 16, 32
    INTERPRETED_LEAF = 64
    UNINTERPRETED_LEAF = 128
    SYMBOLIZED_LEAF = 256
    # RELATIVE denotes a journal reference. A grammatical REL can also
    # be an evaluated field (e.g. a comparison) with no journal address.
    JUDGMENT = 512

    def __init__(self, binary, unary):
        super().__init__()

        def table(rules):
            rows = []
            for rule in rules:
                form = getattr(rule, 'clause_form', None)
                relative = bool(getattr(rule, 'relation_kind', None))
                sentence = relative or form == 'S'
                predicate = form == 'VP'
                head = getattr(rule, 'head_role', 0)
                from ReferenceContext import operation_modes
                modes = operation_modes(rule)
                generic = any(mode in ('generic', 'kind') for mode in modes.values())
                particular = any(mode in ('particular', 'name', 'pronoun')
                                 for mode in modes.values())
                signature = getattr(rule, 'sentence', None)
                inputs = signature[:-1] if signature else ()
                result = signature[-1] if signature else 'S'
                codes = {'S': 0, 'NODE': 0, 'IDEA': 1, 'REL': 2, 'I1': 3, 'I2': 4}
                first, second = (inputs + ('S', 'S'))[:2]
                rows.append((relative, sentence, predicate, head, generic, particular,
                             codes[first], codes[second], codes[result]))
            return torch.tensor(rows or [(0,) * 9], dtype=torch.long)
        self.register_buffer('binary', table(binary), persistent=False)
        self.register_buffer('unary', table(unary), persistent=False)
        self.register_buffer('binary_same_reference', torch.tensor(
            [getattr(rule, 'same_reference_idempotent', False) for rule in binary]
            or [False]), persistent=False)
        self.register_buffer('binary_determined', torch.tensor(
            [getattr(rule, 'determiner_mode', None) in ('mint', 'bind') for rule in binary]
            or [False]), persistent=False)
        self.register_buffer('unary_determined', torch.tensor(
            [getattr(rule, 'determiner_mode', None) in ('mint', 'bind') for rule in unary]
            or [False]), persistent=False)
        self.sign_index = next((i for i, rule in enumerate(unary)
                                if getattr(rule, 'method_name', None) == 'sign'), -1)
        # 0 none, 1 ``interpret``, 2 ``symbolize``: what the rule leaves on
        # the leaf it is above.
        self.register_buffer('unary_interpret', torch.tensor(
            [('interpret', 'symbolize').index(name) + 1 if (name := getattr(rule, 'method_name', None))
             in ('interpret', 'symbolize') else 0 for rule in unary] or [0]), persistent=False)

    @staticmethod
    def empty(buffer):
        result = torch.zeros((*buffer.shape[:2], 2), dtype=torch.long, device=buffer.device)
        result[..., 1] = -1
        return result

    @staticmethod
    def push(state, active, references):
        value = torch.stack((torch.zeros_like(references), references), -1)
        if state.shape[-1] > 2:
            value = torch.cat((value,state.new_zeros(value.shape[0],state.shape[-1]-2)),-1)
        shifted = torch.cat((value[:, None], state[:, :-1]), 1)
        return torch.where(active[:, None, None], shifted, state)

    @classmethod
    def slots(cls, state, depth):
        occupied = torch.arange(state.shape[1], device=state.device)[None] < depth[:, None]
        relative = ((state[..., 0].bitwise_and(cls.RELATIVE) != 0) & occupied).any(-1)
        # A nested relative operand does not give its siblings a predicate.
        # A three-root close needs the selected middle predicate that the
        # journal will read; other forests must continue composing to one.
        middle = state[:, min(1, state.shape[1]-1), 1]
        predicate = torch.zeros_like(depth, dtype=torch.bool)
        for identity in _RELATIVE_PREDICATES:
            predicate |= middle == identity
        complete = ((depth == 1) & relative) | ((depth >= 3) & predicate)
        return torch.where(complete, 3, 1)

    @staticmethod
    def reset(state, active):
        blank = torch.zeros_like(state)
        blank[..., 1] = -1
        return torch.where(active[:, None, None], blank, state)

    @classmethod
    def resolve(cls, state, choice, references, relative):
        B, K, _ = state.shape
        positions = torch.arange(K, device=state.device)[None]
        updated = state
        field_bind = torch.zeros_like(choice.applied) if choice.stack_arity is None else (choice.kind == 1) & (choice.stack_arity == 1)
        for role in range(2):
            position = torch.where(choice.kind == 1, torch.full_like(
                choice.position, 1-role), choice.position)
            used = choice.applied & (choice.kind != 3) & ((choice.kind == 1) | (role == 0))
            position = torch.where(field_bind,0,position)
            used &= ~field_bind | (role == 0)
            selected = used[:, None] & (positions == position[:, None])
            flags = updated[..., 0] | torch.where(
                relative[:, role, None], cls.RELATIVE | cls.SENTENCE | cls.JUDGMENT, 0)
            ids = references[:, role, None].expand(B, K)
            # A selected durable operand replaces any old journal-local tag.
            flags = torch.where(ids == updated[..., 1], flags,
                                flags.bitwise_and(~cls.LOCAL))
            replacement = torch.cat((torch.stack((flags,ids),-1),updated[:,:,2:]),-1)
            updated = torch.where(selected[:, :, None], replacement, updated)
        return updated

    @staticmethod
    def _table(buf, device):
        return buf if buf.device == device else buf.to(device)

    @classmethod
    def _apply_core(cls, state, binary_tbl, unary_tbl, binary_det, unary_det,
                    unary_interp, binary_same_ref, applied, kind, local_op,
                    position, stack_arity, slot):
        B, K, _ = state.shape
        binary = kind == 1
        unary = kind == 2
        field_bind = (binary & (stack_arity == 1)) if stack_arity is not None else torch.zeros_like(binary)
        pair = binary & ~field_bind
        table_b = binary_tbl[local_op.clamp(0, binary_tbl.shape[0] - 1)]
        table_u = unary_tbl[local_op.clamp(0, unary_tbl.shape[0] - 1)]
        rule = torch.where(binary[:, None], table_b, table_u)
        selected = state.gather(1, position.clamp(
            0, K - 1)[:, None, None].expand(B, 1, state.shape[-1]))[:, 0]
        left = torch.where(pair[:, None], state[:, min(1, K - 1)], selected)
        right = torch.where(pair[:, None], state[:, 0], selected)
        headed = rule[:, 3] > 0
        head = torch.where((rule[:, 3] == 1)[:, None], left, right)
        inherited = torch.where(headed, head[:, 0], left[:, 0].bitwise_or(right[:, 0]))
        # A headed predicate retains the object's scoped clause even though
        # its numerical value and generic/name status come from the head.
        relative = (left[:, 0].bitwise_or(right[:, 0]).bitwise_and(cls.RELATIVE) != 0) | rule[:, 0].bool()
        relative |= rule[:, 1].bool() & (left[:, 0].bitwise_and(cls.GENERIC) != 0)
        predicate = rule[:, 2].bool()
        sentence = rule[:, 1].bool() | (binary & relative & ~predicate & ~headed)
        generic = (headed & (head[:, 0].bitwise_and(cls.GENERIC) != 0)) | rule[:, 4].bool()
        generic &= ~rule[:, 5].bool()
        flags = relative.long() + cls.GENERIC * generic.long()
        result = rule[:, 8]
        source = torch.where(result == 4, right[:, 0], left[:, 0])
        judgment = (result == 2) | ((result >= 3) & ((source & cls.JUDGMENT) != 0))
        flags |= judgment.long() * cls.JUDGMENT
        flags += cls.SENTENCE * sentence.long() + cls.PREDICATE * predicate.long()
        preserved = headed | unary
        flags = torch.where(preserved & ~sentence & ~predicate,
                            flags | inherited.bitwise_and(cls.SENTENCE), flags)
        previous_ref = torch.where(headed, head[:, 1], selected[:, 1])
        already_ended = unary & (selected[:, 0].bitwise_and(cls.SENTENCE) != 0)
        closing = sentence & ~already_ended & applied
        local_ref = -2 - slot.expand(B)
        reference = torch.where(sentence & relative, local_ref, -1)
        retained = preserved & ~closing
        reference = torch.where(retained, previous_ref, reference)
        previous_flags = torch.where(headed, head[:, 0], selected[:, 0])
        local = torch.where(retained, previous_flags.bitwise_and(cls.LOCAL) != 0,
                            sentence & relative)
        flags = flags | torch.where(local, cls.LOCAL, 0)
        determined = torch.where(binary,
            binary_det[local_op.clamp(0, binary_det.numel()-1)],
            unary_det[local_op.clamp(0, unary_det.numel()-1)])
        determined |= retained & (previous_flags.bitwise_and(cls.DETERMINED) != 0)
        flags |= torch.where(determined, cls.DETERMINED, 0)
        reading = torch.where(unary, unary_interp[local_op.clamp(0, unary_interp.numel()-1)], 0)
        flags |= torch.where(reading == 1, cls.INTERPRETED_LEAF, 0)
        flags |= torch.where(reading == 2, cls.SYMBOLIZED_LEAF, 0)
        parent = torch.stack((flags, reference), -1)
        if state.shape[-1] > 2:
            parent = torch.cat((parent,torch.where(preserved[:,None],head[:,2:],0)), -1)
        same_reference = (binary & binary_same_ref[local_op.clamp(0, binary_same_ref.shape[0]-1)]
            & (left[:, 1] == right[:, 1]) & (left[:, 1] != -1) & (left[:, 1] != 0))
        parent = torch.where(same_reference[:, None], left, parent)
        closing = closing & ~same_reference
        rewritten = torch.where(((unary | field_bind) & applied)[:, None, None]
                                & (torch.arange(K, device=state.device)[None, :, None] == position[:, None, None]),
                                parent[:, None], state)
        blank = torch.zeros_like(state[:, :1])
        blank[..., 1] = -1
        folded = torch.cat((parent[:, None], state[:, 2:], blank), 1) if K > 1 else state
        result = torch.where((pair & applied)[:, None, None], folded, rewritten)
        transpose = applied & (kind == 3)
        if K > 1:
            swapped = torch.cat((state[:,1:2],state[:,:1],state[:,2:]),1)
            result = torch.where(transpose[:,None,None], swapped, result)
        closing &= ~transpose
        return result, torch.where(closing, torch.where(relative, 3, 1), 0)

    def check_sentence(self, state, choice):
        """Check the selected reduction, without masking the chooser."""
        binary = choice.kind == 1
        b = self._table(self.binary, state.device)
        u = self._table(self.unary, state.device)
        signature = torch.where(binary[:, None],
            b[choice.local_op.clamp(0, len(b)-1)], u[choice.local_op.clamp(0, len(u)-1)])
        category = 1 + ((state[..., 0] & self.JUDGMENT) != 0).long()
        at = choice.position.clamp(0, state.shape[1]-1)
        first = torch.where(binary, category[:, min(1, state.shape[1]-1)],
                            category.gather(1, at[:, None])[:, 0])
        ok = ((signature[:, 6] == 0) | (signature[:, 6] == first))
        ok &= (signature[:, 7] == 0) | (signature[:, 7] == category[:, 0])
        return choice._replace(applied=choice.applied & (ok | (~binary & (choice.kind != 2))))

    def apply(self, state, choice, slot):
        device = state.device
        slot_t = slot if torch.is_tensor(slot) and slot.device == device else torch.as_tensor(slot, device=device)
        return self._apply_core(
            state,
            self._table(self.binary, device),
            self._table(self.unary, device),
            self._table(self.binary_determined, device),
            self._table(self.unary_determined, device),
            self._table(self.unary_interpret, device),
            self._table(self.binary_same_reference, device),
            choice.applied, choice.kind, choice.local_op, choice.position,
            choice.stack_arity, slot_t)
