import operator as op
import sys
from functools import partial

import numpy as np

from .. import units as pq
from ..quantity import Quantity
from .common import TestCase

if sys.version.startswith('3'):
    long = int


def rand(dtype, *args):
    if np.dtype(dtype).kind == 'c':
        return dtype(
            10*np.random.rand(*args)+10j*np.random.rand(*args),
        )
    else:
        return dtype(10*np.random.rand(*args))

def check(f, *args, **kwargs):
    new = partial(f, *args)
    new.__name__ = f.__name__
    new.__module__ = f.__module__

    try:
        new = kwargs['fails_if'](new)
    except KeyError:
        pass
    desc = [f.__name__]
    for arg in args:
        try:
            desc.append(arg[0].dtype.name)
        except AttributeError:
            desc.append(arg[0].__class__.__name__)
        except (IndexError, TypeError):
            try:
                desc.append(arg.dtype.name)
            except AttributeError:
                pass
        c = arg.__class__.__name__
        if c != desc[-1]:
            desc.append(c)

    new.description = '_'.join(desc)
    return (new, )


def get_dtypes():
    numeric_dtypes = 'iufc'  # https://numpy.org/doc/stable/reference/generated/numpy.dtype.kind.html
    return [v for v in np.sctypeDict.values() if np.dtype(v).kind in numeric_dtypes] + [int, long, float, complex]


class iter_types:

    def __init__(self, dtype):
        self._index = -1
        self._dtype = dtype

    def __iter__(self):
        return self

    def __next__(self):
        self._index += 1
        if self._index > 2:
            raise StopIteration
        if self._index > 0 and self._dtype in (int, long, float, complex):
            raise StopIteration
        if self._index == 0:
            return rand(self._dtype)
        if self._index == 1:
            return rand(self._dtype, 5).tolist()
        if self._index == 2:
            return rand(self._dtype, 5)

    def next(self):
        return self.__next__()


class TestDTypes(TestCase):

    def check_mul(self, m1, m2):
        self.assertQuantityEqual(pq.m*m2, Quantity(m2, 'm'))

        q1 = Quantity(m1, 'm')
        q2 = Quantity(m2, 's')
        a1 = np.asarray(m1)
        a2 = np.asarray(m2)
        self.assertQuantityEqual(q1*m2, Quantity(a1*a2, 'm'))
        self.assertQuantityEqual(q1*q2, Quantity(a1*a2, 'm*s'))

    def check_rmul(self, m1, m2):
        self.assertQuantityEqual(m1*pq.m, Quantity(m1, 'm'))

        q2 = Quantity(m2, 's')
        a1 = np.asarray(m1)
        a2 = np.asarray(m2)
        self.assertQuantityEqual(m1*q2, Quantity(a1*a2, 's'))

    def test_mul(self):
        dtypes = get_dtypes()
        for i in get_dtypes()[::3]:
            for j in get_dtypes()[::3]:
                for x in iter_types(i):
                    for y in iter_types(j):
                        self.check_mul(x, y)
                        self.check_rmul(x, y)
            dtypes.pop(0)

    def test_truediv(self):
        q = Quantity([44, 40, 36, 32], units=pq.ms)
        self.assertQuantityEqual(
            q/(4 * pq.ms),
            Quantity([11, 10, 9, 8], units=pq.dimensionless)
        )

        q = Quantity([46, 42, 38, 34], units=pq.ms)
        self.assertQuantityEqual(
            q/(4 * pq.ms),
            Quantity([11.5, 10.5, 9.5, 8.5], units=pq.dimensionless)
        )

    def test_floordiv(self):
        q = Quantity([45, 43, 39, 32], units=pq.ms)
        self.assertQuantityEqual(
            q//(4 * pq.ms),
            Quantity([11, 10, 9, 8], units=pq.dimensionless)
        )

        q = Quantity([46, 42, 38, 34], units=pq.ms)
        self.assertQuantityEqual(
            q//(4 * pq.ms),
            Quantity([11, 10, 9, 8], units=pq.dimensionless)
        )

    def test_mixed_addition(self):
        self.assertQuantityEqual(1*pq.ft + 1*pq.m, 4.280839895 * pq.ft)
        self.assertQuantityEqual(1*pq.ft + pq.m, 4.280839895 * pq.ft)
        self.assertQuantityEqual(pq.ft + 1*pq.m, 4.280839895 * pq.ft)
        self.assertQuantityEqual(pq.ft + pq.m, 4.280839895 * pq.ft)
        self.assertQuantityEqual(op.iadd(1*pq.ft, 1*pq.m), 4.280839895 * pq.ft)
        self.assertRaises(ValueError, lambda: 10*pq.J + 3*pq.m)
        self.assertRaises(ValueError, lambda: op.iadd(10*pq.J, 3*pq.m))

    def test_mod(self):
        self.assertQuantityEqual(10*pq.m % (3*pq.m), 1*pq.m)
        self.assertQuantityEqual(
            10*pq.m % (3*pq.m).rescale('ft'),
            10*pq.m % (3*pq.m)
        )
        self.assertRaises(ValueError, lambda: 10*pq.J % (3*pq.m))

    def test_imod(self):
        x = 10*pq.m
        x %= 3*pq.m
        self.assertQuantityEqual(x, 1*pq.m)

        x = 10*pq.m
        x %= (3*pq.m).rescale('ft')
        self.assertQuantityEqual(x, 10*pq.m % (3*pq.m))

        self.assertRaises(ValueError, lambda: op.imod(10*pq.J, 3*pq.m))

    def test_fmod(self):
        self.assertQuantityEqual(np.fmod(10*pq.m, (3*pq.m)), 1*pq.m)
        self.assertRaises(ValueError, np.fmod, 10*pq.J, 3*pq.m)

    def test_remainder(self):
        self.assertQuantityEqual(np.remainder(10*pq.m, (3*pq.m)), 1*pq.m)
        self.assertRaises(ValueError, np.remainder, 10*pq.J, 3*pq.m)

    def test_negative(self):
        self.assertQuantityEqual(
            -pq.m,
            Quantity(-1, 'm')
        )
        self.assertQuantityEqual(
            -Quantity(5, 'm'),
            Quantity(-5, 'm')
        )
        self.assertQuantityEqual(
            -Quantity(-5.0, 'm'),
            Quantity(5.0, 'm')
        )

    def test_positive(self):
        self.assertQuantityEqual(
            +pq.m,
            Quantity(1, 'm')
        )
        self.assertQuantityEqual(
            +Quantity(5, 'm'),
            Quantity(5, 'm')
        )
        self.assertQuantityEqual(
            +Quantity(-5.0, 'm'),
            Quantity(-5.0, 'm')
        )

    def test_addition(self):
        self.assertQuantityEqual(
            pq.eV + pq.eV,
            2*pq.eV
        )
        self.assertQuantityEqual(
            pq.eV + -pq.eV,
            0*pq.eV
        )
        self.assertQuantityEqual(
            pq.eV + 5*pq.eV,
            6*pq.eV
        )
        self.assertQuantityEqual(
            5*pq.eV + pq.eV,
            6*pq.eV
        )
        self.assertQuantityEqual(
            5*pq.eV + 6*pq.eV,
            11*pq.eV
        )
        self.assertQuantityEqual(
            pq.rem + [1, 2, 3]*pq.rem,
            [2, 3, 4]*pq.rem
        )
        self.assertQuantityEqual(
            [1, 2, 3]*pq.rem + pq.rem,
            [2, 3, 4]*pq.rem
        )
        self.assertQuantityEqual(
            5*pq.rem + [1, 2, 3]*pq.rem,
            [6, 7, 8]*pq.rem
        )
        self.assertQuantityEqual(
            [1, 2, 3]*pq.rem + 5*pq.rem,
            [6, 7, 8]*pq.rem
        )
        self.assertQuantityEqual(
            [1, 2, 3]*pq.hp + [1, 2, 3]*pq.hp,
            [2, 4, 6]*pq.hp
        )
        # add in test with 'min' since this caused issues
        # see https://github.com/python-quantities/python-quantities/issues/243
        self.assertQuantityEqual(
            Quantity(1, 'min') + Quantity(1, 'min'),
            2*pq.min
        )

        self.assertRaises(ValueError, op.add, pq.kPa, pq.lb)
        self.assertRaises(ValueError, op.add, pq.kPa, 10)
        self.assertRaises(ValueError, op.add, 1*pq.kPa, 5*pq.lb)
        self.assertRaises(ValueError, op.add, 1*pq.kPa, pq.lb)
        self.assertRaises(ValueError, op.add, 1*pq.kPa, 5)
        self.assertRaises(ValueError, op.add, [1, 2, 3]*pq.kPa, [1, 2, 3]*pq.lb)
        self.assertRaises(ValueError, op.add, [1, 2, 3]*pq.kPa, 5*pq.lb)
        self.assertRaises(ValueError, op.add, [1, 2, 3]*pq.kPa, pq.lb)
        self.assertRaises(ValueError, op.add, [1, 2, 3]*pq.kPa, 5)

    def test_in_place_addition(self):
        x = 1*pq.m
        x += pq.m
        self.assertQuantityEqual(x, pq.m+pq.m)

        x = 1*pq.m
        x += -pq.m
        self.assertQuantityEqual(x, 0*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x += pq.m
        self.assertQuantityEqual(x, [2, 3, 4, 5]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x += x
        self.assertQuantityEqual(x, [2, 4, 6, 8]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[:2] += pq.m
        self.assertQuantityEqual(x, [2, 3, 3, 4]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[:2] += -pq.m
        self.assertQuantityEqual(x, [0, 1, 3, 4]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[:2] += [1, 2]*pq.m
        self.assertQuantityEqual(x, [2, 4, 3, 4]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[::2] += [1, 2]*pq.m
        self.assertQuantityEqual(x, [2, 2, 5, 4]*pq.m)

        self.assertRaises(ValueError, op.iadd, 1*pq.m, 1)
        self.assertRaises(ValueError, op.iadd, 1*pq.m, pq.J)
        self.assertRaises(ValueError, op.iadd, 1*pq.m, 5*pq.J)
        self.assertRaises(ValueError, op.iadd, [1, 2, 3]*pq.m, 1)
        self.assertRaises(ValueError, op.iadd, [1, 2, 3]*pq.m, pq.J)
        self.assertRaises(ValueError, op.iadd, [1, 2, 3]*pq.m, 5*pq.J)

    def test_subtraction(self):
        self.assertQuantityEqual(
            pq.eV - pq.eV,
            0*pq.eV
        )
        self.assertQuantityEqual(
            5*pq.eV - pq.eV,
            4*pq.eV
        )
        self.assertQuantityEqual(
            pq.eV - 4*pq.eV,
            -3*pq.eV
        )
        self.assertQuantityEqual(
            pq.rem - [1, 2, 3]*pq.rem,
            [0, -1, -2]*pq.rem
        )
        self.assertQuantityEqual(
            [1, 2, 3]*pq.rem - pq.rem,
            [0, 1, 2]*pq.rem
        )
        self.assertQuantityEqual(
            5*pq.rem - [1, 2, 3]*pq.rem,
            [4, 3, 2]*pq.rem
        )
        self.assertQuantityEqual(
            [1, 2, 3]*pq.rem - 5*pq.rem,
            [-4, -3, -2]*pq.rem
        )
        self.assertQuantityEqual(
            [3, 3, 3]*pq.hp - [1, 2, 3]*pq.hp,
            [2, 1, 0]*pq.hp
        )

        self.assertRaises(ValueError, op.sub, pq.kPa, pq.lb)
        self.assertRaises(ValueError, op.sub, pq.kPa, 10)
        self.assertRaises(ValueError, op.sub, 1*pq.kPa, 5*pq.lb)
        self.assertRaises(ValueError, op.sub, 1*pq.kPa, pq.lb)
        self.assertRaises(ValueError, op.sub, 1*pq.kPa, 5)
        self.assertRaises(ValueError, op.sub, [1, 2, 3]*pq.kPa, [1, 2, 3]*pq.lb)
        self.assertRaises(ValueError, op.sub, [1, 2, 3]*pq.kPa, 5*pq.lb)
        self.assertRaises(ValueError, op.sub, [1, 2, 3]*pq.kPa, pq.lb)
        self.assertRaises(ValueError, op.sub, [1, 2, 3]*pq.kPa, 5)

    def test_in_place_subtraction(self):
        x = 1*pq.m
        x -= pq.m
        self.assertQuantityEqual(x, 0*pq.m)

        x = 1*pq.m
        x -= -pq.m
        self.assertQuantityEqual(x, 2*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x -= pq.m
        self.assertQuantityEqual(x, [0, 1, 2, 3]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x -= [1, 1, 1, 1]*pq.m
        self.assertQuantityEqual(x, [0, 1, 2, 3]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[:2] -= pq.m
        self.assertQuantityEqual(x, [0, 1, 3, 4]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[:2] -= -pq.m
        self.assertQuantityEqual(x, [2, 3, 3, 4]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[:2] -= [1, 2]*pq.m
        self.assertQuantityEqual(x, [0, 0, 3, 4]*pq.m)

        x = [1, 2, 3, 4]*pq.m
        x[::2] -= [1, 2]*pq.m
        self.assertQuantityEqual(x, [0, 2, 1, 4]*pq.m)

        self.assertRaises(ValueError, op.isub, 1*pq.m, 1)
        self.assertRaises(ValueError, op.isub, 1*pq.m, pq.J)
        self.assertRaises(ValueError, op.isub, 1*pq.m, 5*pq.J)
        self.assertRaises(ValueError, op.isub, [1, 2, 3]*pq.m, 1)
        self.assertRaises(ValueError, op.isub, [1, 2, 3]*pq.m, pq.J)
        self.assertRaises(ValueError, op.isub, [1, 2, 3]*pq.m, 5*pq.J)

    def test_in_place_multiplication(self):
        velocity = 3 * pq.m/pq.s
        time = 2 * pq.s

        self.assertQuantityEqual(velocity * time, 6 * pq.m)

        distance = velocity.copy()
        distance *= time
        self.assertQuantityEqual(distance, 6 * pq.m)

        velocity *= 2
        self.assertQuantityEqual(velocity, 6 * pq.m/pq.s)

    def test_matmul(self):
        a = np.array([[1., 2., 3.], [4., 5., 6.]]) * pq.m
        b = np.array([[2., 0.], [1., 3.], [-1., 2.]]) * pq.s
        self.assertQuantityEqual(a @ a.T, (a.magnitude @ a.magnitude.T) * pq.m**2)
        self.assertQuantityEqual(a @ b, (a.magnitude @ b.magnitude) * pq.m * pq.s)

        # 1D @ 1D returns a 0-d scalar Quantity
        v1 = np.array([1., 2., 3.]) * pq.m
        v2 = np.array([4., 5., 6.]) * pq.s
        dot = v1 @ v2
        self.assertIsInstance(dot, Quantity)
        self.assertEqual(dot.shape, ())
        self.assertQuantityEqual(dot, 32. * pq.m * pq.s)

        # Matrix-vector and vector-matrix
        self.assertQuantityEqual(a @ v2, (a.magnitude @ v2.magnitude) * pq.m * pq.s)
        self.assertQuantityEqual(
            np.array([2., -1.]) * pq.s @ a,
            (np.array([2., -1.]) @ a.magnitude) * pq.s * pq.m,
        )

        # Plain ndarray and Python list operands on either side
        plain = np.array([[2., 0.], [1., 3.], [-1., 2.]])
        self.assertQuantityEqual(a @ plain, (a.magnitude @ plain) * pq.m)
        self.assertQuantityEqual(plain @ a, (plain @ a.magnitude) * pq.m)
        self.assertQuantityEqual(a @ plain.tolist(), (a.magnitude @ plain) * pq.m)
        self.assertQuantityEqual(plain.tolist() @ a, (plain @ a.magnitude) * pq.m)

        # Cancelling and distinct compatible units
        inv_m = plain / pq.m
        cancelling = a @ inv_m
        self.assertEqual(cancelling.dimensionality, pq.dimensionless.dimensionality)
        self.assertQuantityEqual(cancelling, (a.magnitude @ plain) * pq.dimensionless)
        self.assertQuantityEqual(a @ (plain * pq.cm), (a.magnitude @ plain) * pq.m * pq.cm)

        # Batched ND broadcasting and empty contraction
        batch_a = np.arange(24., dtype=float).reshape(2, 3, 4) * pq.m
        batch_b = np.arange(40., dtype=float).reshape(2, 4, 5) * pq.s
        self.assertQuantityEqual(batch_a @ batch_b, (batch_a.magnitude @ batch_b.magnitude) * pq.m * pq.s)
        self.assertQuantityEqual(
            batch_a @ batch_b[0],
            (batch_a.magnitude @ batch_b[0].magnitude) * pq.m * pq.s,
        )
        empty = (np.ones((2, 0)) * pq.m) @ (np.ones((0, 3)) * pq.s)
        self.assertQuantityEqual(empty, np.zeros((2, 3)) * pq.m * pq.s)

        # Complex and integer dtypes
        ca = np.array([[1 + 1j, 2], [3, 4 - 1j]]) * pq.m
        cb = np.array([[2, 1j], [1, 3]]) * pq.s
        self.assertQuantityEqual(ca @ cb, (ca.magnitude @ cb.magnitude) * pq.m * pq.s)
        ia = Quantity([[1, 2], [3, 4]], pq.m, dtype=int)
        ib = Quantity([[2, 0], [1, 3]], pq.s, dtype=int)
        self.assertQuantityEqual(ia @ ib, Quantity([[4, 6], [10, 12]], pq.m * pq.s, dtype=int))

        # Invalid shapes / 0-d UnitQuantity raise ValueError
        self.assertRaises(ValueError, op.matmul, pq.m, v1)
        self.assertRaises(ValueError, op.matmul, a, a)

    def test_in_place_matmul(self):
        a = np.array([[1., 2.], [3., 4.]]) * pq.m
        b = np.array([[2., 0.], [1., 3.]]) * pq.s
        orig_a = a
        a @= b
        self.assertIs(a, orig_a)
        self.assertQuantityEqual(a, np.array([[4., 6.], [10., 12.]]) * pq.m * pq.s)

        # Self-aliasing @=
        q = np.array([[1., 2.], [3., 4.]]) * pq.m
        q @= q
        self.assertQuantityEqual(q, np.array([[7., 10.], [15., 22.]]) * pq.m**2)

        # View @= with dimensionless RHS updates parent in place
        parent = np.ones((2, 2, 2)) * pq.m
        view = parent[0]
        view @= np.array([[2., 0.], [1., 3.]])
        self.assertQuantityEqual(parent[0], np.array([[3., 3.], [3., 3.]]) * pq.m)
        self.assertQuantityEqual(parent[1], np.ones((2, 2)) * pq.m)

        # View @= with unit-bearing RHS fails before mutating parent values
        parent2 = np.ones((2, 2, 2)) * pq.m
        view2 = parent2[0]
        with self.assertRaisesRegex(ValueError, 'modify units of a view'):
            view2 @= b
        self.assertQuantityEqual(parent2, np.ones((2, 2, 2)) * pq.m)

        # Protected UnitQuantity cannot be modified in place
        with self.assertRaisesRegex(TypeError, 'protected units'):
            op.imatmul(pq.m, np.eye(2))

        # Shape mismatch on owning Quantity leaves magnitude and units unchanged
        rect = np.array([[1., 2., 3.], [4., 5., 6.]]) * pq.m
        with self.assertRaises(ValueError):
            rect @= np.ones((3, 2)) * pq.s
        self.assertQuantityEqual(rect, np.array([[1., 2., 3.], [4., 5., 6.]]) * pq.m)
        with self.assertRaises(ValueError):
            rect @= np.ones((4, 4)) * pq.s
        self.assertQuantityEqual(rect, np.array([[1., 2., 3.], [4., 5., 6.]]) * pq.m)

    def test_division(self):
        molar = pq.UnitQuantity('M',  1000 * pq.mole/pq.m**3, u_symbol='M')
        for subtr in [1, 1.0]:
            q = 1*molar/(1000*pq.mole/pq.m**3)
            self.assertQuantityEqual((q - subtr).simplified, 0)

        a = np.array([5, 10, 15]) * pq.s
        b = np.array([2, 4, 6]) * pq.kg

        c = a / b
        self.assertQuantityEqual(c, np.array([2.5, 2.5, 2.5]) * pq.s / pq.kg)

    def test_in_place_division(self):
        a = np.array([5, 10, 15]) * pq.s
        b = np.array([2, 4, 6]) * pq.kg

        a /= b
        self.assertQuantityEqual(a, np.array([2.5, 2.5, 2.5]) * pq.s / pq.kg)

        b /= 2
        self.assertQuantityEqual(b, np.array([1, 2, 3]) * pq.kg)

        c = np.array([5, 10, 15]) * pq.s
        d = np.array([2, 4, 6])
        c /= d
        self.assertQuantityEqual(c, np.array([2.5, 2.5, 2.5]) * pq.s)

    def test_powering(self):
        # test raising a quantity to a power
        self.assertQuantityEqual((5.5 * pq.cm)**5, (5.5**5) * (pq.cm**5))
        self.assertQuantityEqual((5.5 * pq.cm)**0, (5.5**0) * pq.dimensionless)

        # must also work with compound units
        self.assertQuantityEqual((5.5 * pq.J)**5, (5.5**5) * (pq.J**5))

        # does powering work with arrays?
        self.assertQuantityEqual(
            (np.array([1, 2, 3, 4, 5]) * pq.kg)**3,
            np.array([1, 8, 27, 64, 125]) * pq.kg**3
        )

        def q_pow_r(q1, q2):
            return q1 ** q2

        self.assertRaises(ValueError, q_pow_r, 10.0 * pq.m, 10 * pq.J)
        self.assertRaises(ValueError, q_pow_r, 10.0 * pq.m, np.array([1, 2, 3]))

        self.assertQuantityEqual( (10 * pq.J) ** (2 * pq.J/pq.J) , 100 * pq.J**2 )

        # test rpow here
        self.assertRaises(ValueError, q_pow_r, 10.0, 10 * pq.J)

        self.assertQuantityEqual(10**(2*pq.J/pq.J), 100)

        def ipow(q1, q2):
            q1 -= q2
        self.assertRaises(ValueError, ipow, 1*pq.m, [1, 2])

    def test_inplace_powering(self):
        a = 5.5 * pq.cm
        a **= 5
        self.assertQuantityEqual(a, (5.5**5) * (pq.cm**5))

        b = np.array([1, 2, 3, 4, 5]) * pq.kg
        b **= 3
        self.assertQuantityEqual(b, np.array([1, 8, 27, 64, 125]) * pq.kg**3)
