"""Sigma4 on paper: a Sigma whose every place holds two numbers at or above
zero, p (same lane) and q (cross lane), factored as L D U.

Things have two lanes (for, against); a concept has two piles (F, A):
    F = P s+ + Q s-        A = P s- + Q s+
which is two ordinary factored matrices over one pattern:
    difference  D_ = F - A = (L D U)[p - q] (s+ - s-)
    sum         S_ = F + A = (L D U)[p + q] (s+ + s-)
Run: python doc/plans/2026-12-02-item1-3-sigma4-toy.py   (prints each check; exits nonzero on a failure)
"""
import torch

torch.manual_seed(4)
torch.set_default_dtype(torch.float64)
n = 6


def factors(p_l, q_l, d, p_u, q_u, sign):
    """L, D, U of one channel: sign -1 the difference, +1 the sum."""
    L = torch.eye(n) + torch.tril(p_l + sign * q_l, -1)
    U = torch.eye(n) + torch.triu(p_u + sign * q_u, 1)
    return L, torch.diag(d), U


def draw(sparsity=.5):
    mask = lambda: (torch.rand(n, n) < sparsity).double()
    p_l, q_l, p_u, q_u = (torch.rand(n, n) * .5 * mask() for _ in range(4))
    return p_l, q_l, 1 + torch.rand(n) * .25, p_u, q_u


def up(parts, lanes):
    Ld, Dd, Ud = factors(*parts, -1)
    Ls, Ds, Us = factors(*parts, +1)
    diff, total = lanes[:, 0] - lanes[:, 1], lanes[:, 0] + lanes[:, 1]
    D_, S_ = Ld @ Dd @ Ud @ diff, Ls @ Ds @ Us @ total
    return torch.stack(((S_ + D_) / 2, (S_ - D_) / 2), -1)


def back(parts, piles):
    Ld, Dd, Ud = factors(*parts, -1)
    Ls, Ds, Us = factors(*parts, +1)
    diff = torch.linalg.solve(Ld @ Dd @ Ud, piles[:, 0] - piles[:, 1])
    total = torch.linalg.solve(Ls @ Ds @ Us, piles[:, 0] + piles[:, 1])
    return torch.stack(((total + diff) / 2, (total - diff) / 2), -1)


def check(name, ok):
    print(('ok   ' if ok else 'FAIL ') + name)
    assert ok, name


parts = draw()
lanes = torch.rand(n, 2)

# 1. The two channels are the lane form, with the products of L and U in both.
Ld, Dd, Ud = factors(*parts, -1)
Ls, Ds, Us = factors(*parts, +1)
Wd, Ws = Ld @ Dd @ Ud, Ls @ Ds @ Us
P, Q = (Ws + Wd) / 2, (Ws - Wd) / 2
piles = up(parts, lanes)
check('F = P s+ + Q s-, A = P s- + Q s+', torch.allclose(piles, torch.stack(
    (P @ lanes[:, 0] + Q @ lanes[:, 1], P @ lanes[:, 1] + Q @ lanes[:, 0]), -1)))
check('P and Q are at or above zero, products included', bool((P >= -1e-12).all() and (Q >= -1e-12).all()))
check('both piles are at or above zero', bool((piles >= -1e-12).all()))

# 2. The Not (the exchange of lanes) commutes with the Sigma.
check('Sigma(Not s) = Not Sigma(s)', torch.allclose(up(parts, lanes.flip(-1)), piles.flip(-1)))

# 3. The way back gives both lanes back, a thing that is both among them.
both = lanes.clone()
both[0] = torch.tensor([.2, .2])
check('way back exact', torch.allclose(back(parts, up(parts, lanes)), lanes))
check('a thing held equally for and against comes back', torch.allclose(back(parts, up(parts, both)), both))
signed_only = torch.linalg.solve(Wd, up(parts, both)[:, 0] - up(parts, both)[:, 1])
check('the difference alone gives that thing back as nothing', abs(float(signed_only[0])) < 1e-12)

# 4. With the Not as a reduction only the difference is read: it is the
#    signed Sigma, value for value, where each place holds one of p and q.
one_side = [x.clone() for x in parts]
for p, q in ((one_side[0], one_side[1]), (one_side[3], one_side[4])):
    keep_p = torch.rand(n, n) < .5
    p.mul_(keep_p)
    q.mul_(~keep_p)
signed = factors(one_side[0] - one_side[1], torch.zeros(n, n), one_side[2], one_side[3] - one_side[4],
                 torch.zeros(n, n), +1)
value = lanes[:, 0] - lanes[:, 1]
reduced = up(one_side, lanes)
check('difference channel equals the signed L D U', torch.allclose(
    reduced[:, 0] - reduced[:, 1], signed[0] @ signed[1] @ signed[2] @ value))

# 5. An entry that is both (p = q) is nothing to the difference and is kept by the sum.
p_l, q_l, d, p_u, q_u = (torch.zeros(n, n), torch.zeros(n, n), torch.ones(n), torch.zeros(n, n), torch.zeros(n, n))
p_u[0, 1] = q_u[0, 1] = .5                         # concept 0 reads thing 1, both ways
thing = torch.zeros(n, 2)
thing[1, 0] = 1.                                   # thing 1 is present, for
out = up((p_l, q_l, d, p_u, q_u), thing)
check('a both entry: the concept reads .5 for and .5 against', torch.allclose(out[0], torch.tensor([.5, .5])))
signed_w = factors(p_l, q_l, d, p_u, q_u, -1)
check('the same entry is nothing in the signed matrix', float((signed_w[0] @ signed_w[1] @ signed_w[2])[0, 1]) == 0.)

# 6. Two concepts that deny each other's members: the product falls on the
#    second one's own pair in the difference AND in the sum; written through
#    the product, the exact contrary needs a diagonal at nothing in both.
p_l, q_l, d, p_u, q_u = (torch.zeros(2, 2) for _ in range(5))
n_saved, n = n, 2
q_l[1, 0], q_u[0, 1] = 1., 1.
Ld, Dd, Ud = factors(p_l, q_l, torch.ones(2), p_u, q_u, -1)
Ls, Ds, Us = factors(p_l, q_l, torch.ones(2), p_u, q_u, +1)
check('own weight reads 2 in both channels', float((Ld @ Dd @ Ud)[1, 1]) == 2. and float((Ls @ Ds @ Us)[1, 1]) == 2.)
target_d, target_s = torch.tensor([[1., -1.], [-1., 1.]]), torch.tensor([[1., 1.], [1., 1.]])
check('the exact contrary is singular in both channels',
      abs(float(torch.linalg.det(target_d))) < 1e-12 and abs(float(torch.linalg.det(target_s))) < 1e-12)
n = n_saved
# 7. Belnap. A thing's value is a pair (told true, told false), each 0 or 1.
#    With weights 0 or 1 and a sum kept to one, the tied Sigma of two things,
#    the second read negated, is Belnap's join in the order of information
#    ("accept everything told") of A and not-D, for all sixteen inputs.
import itertools
four = [(0., 0.), (1., 0.), (0., 1.), (1., 1.)]           # neither, true, false, both
agree = True
for A, D in itertools.product(four, four):
    for_pile = min(1., 1. * A[0] + 1. * D[1])             # p on A, q on D
    against_pile = min(1., 1. * A[1] + 1. * D[0])
    not_D = (D[1], D[0])                                  # Belnap's negation
    belnap = (max(A[0], not_D[0]), max(A[1], not_D[1]))   # join in the information order
    agree &= (for_pile, against_pile) == belnap
check('binary tied Sigma = Belnap information join of A and not-D (16 cases)', agree)
# Belnap's "and" is told true when all are (a product: the Pi) and told false
# when any is (a sum of the against lanes: the Sigma's same-lane number).
agree = True
for A, D in itertools.product(four, four):
    told_true = A[0] * D[0]                               # Pi over the for lanes
    told_false = min(1., A[1] + D[1])                     # Sigma, same lane, onto against
    agree &= (told_true, told_false) == (min(A[0], D[0]), max(A[1], D[1]))
check('Pi for the for lane + Sigma for the against lane = Belnap "and" (16 cases)', agree)
# The chart: tanh of a sum of atanh's is the Einstein sum (a + b) / (1 + a b).
a_, b_ = torch.rand(8) * .9, torch.rand(8) * .9
check('graded: tanh(atanh a + atanh b) = (a + b) / (1 + a b)',
      torch.allclose(torch.tanh(torch.atanh(a_) + torch.atanh(b_)), (a_ + b_) / (1 + a_ * b_)))
print('all checks passed')
