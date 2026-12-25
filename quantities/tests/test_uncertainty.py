import numpy as np

from .. import units as pq
from ..quantity import Quantity
from ..uncertainquantity import UncertainQuantity
from .common import TestCase


class TestUncertainty(TestCase):

    def test_creation(self):
        a = UncertainQuantity(1, pq.m)
        self.assertQuantityEqual(a, 1*pq.m)
        self.assertQuantityEqual(a.uncertainty, 0*pq.m)
        a = UncertainQuantity([1, 1, 1], pq.m)
        self.assertQuantityEqual(a, [1,1,1]*pq.m)
        self.assertQuantityEqual(a.uncertainty, [0,0,0]*pq.m)
        a = UncertainQuantity([1, 1, 1], pq.m, [.1, .1, .1])
        self.assertQuantityEqual(a, [1, 1, 1] *pq.m)
        self.assertQuantityEqual(a.uncertainty, [0.1, 0.1, 0.1] *pq.m)
        self.assertRaises(ValueError, UncertainQuantity, [1,1,1], pq.m, 1)
        self.assertRaises(ValueError, UncertainQuantity, [1,1,1], pq.m, [1,1])

    def test_rescale(self):
        a = UncertainQuantity([1, 1, 1], pq.m, [.1, .1, .1])
        expected = [3.2808399, 3.2808399, 3.2808399]*pq.ft
        self.assertQuantityEqual(a.rescale(pq.ft), expected)
        self.assertQuantityEqual(a.rescale('ft'), expected)
        self.assertQuantityEqual(
            a.rescale('ft').uncertainty,
            [0.32808399, 0.32808399, 0.32808399]*pq.ft
            )

        seventy_km = Quantity(70, pq.km, dtype=np.float32)
        seven_km = Quantity(7, pq.km, dtype=np.float32)
        seventyish_km = UncertainQuantity(seventy_km, pq.km, seven_km, dtype=np.float32)
        self.assertTrue(seventyish_km.dtype == np.float32)
        in_meters = seventyish_km.rescale(pq.m)
        self.assertTrue(in_meters.dtype == seventyish_km.dtype)
        seventyish_km_rescaled_idempotent = seventyish_km.rescale(pq.km)
        self.assertTrue(seventyish_km_rescaled_idempotent.dtype == np.float32)
        self.assertQuantityEqual(seventyish_km + in_meters, 2*seventy_km)

    def test_creation_from_uncertain_quantity(self):
        for magnitude, uncertainty in [(1, 0.1), ([1, 2], [0.1, 0.2])]:
            source = UncertainQuantity(magnitude, pq.m, uncertainty)
            for units in ['', pq.m, pq.cm]:
                with self.subTest(magnitude=magnitude, units=str(units)):
                    result = UncertainQuantity(source, units)
                    expected_units = units or pq.m
                    self.assertQuantityEqual(result, Quantity(magnitude, pq.m).rescale(expected_units))
                    self.assertQuantityEqual(
                        result.uncertainty, Quantity(uncertainty, pq.m).rescale(expected_units)
                    )
                    self.assertEqual(result.dimensionality, Quantity(1, expected_units).dimensionality)
                    self.assertEqual(result.uncertainty.dimensionality, result.dimensionality)
                    self.assertQuantityEqual(source, Quantity(magnitude, pq.m))
                    self.assertQuantityEqual(source.uncertainty, Quantity(uncertainty, pq.m))

    def test_creation_from_uncertain_quantity_with_explicit_uncertainty(self):
        source = UncertainQuantity([1, 2], pq.m, [0.1, 0.2])
        result = UncertainQuantity(source, pq.cm, uncertainty=[3, 4])
        self.assertQuantityEqual(result, [100, 200] * pq.cm)
        self.assertQuantityEqual(result.uncertainty, [3, 4] * pq.cm)
        self.assertQuantityEqual(source.uncertainty, [0.1, 0.2] * pq.m)


    def test_set_uncertainty(self):
        a = UncertainQuantity([1, 2], 'm', [.1, .2])
        a.uncertainty = [1., 2.]*pq.m
        self.assertQuantityEqual(a.uncertainty, [1, 2]*pq.m)

        def set_u(q, u):
            q.uncertainty = u

        self.assertRaises(ValueError, set_u, a, 1)
        self.assertRaises(ValueError, set_u, a, [1,2])

    def test_uncertainquantity_add_subtract_exact(self):
        # an operand without an uncertainty is treated as exact (#45)
        a = UncertainQuantity([1., 2.], pq.m, [.1, .2])
        cases = [
            (lambda: a + 1*pq.m, [2., 3.]),
            (lambda: 1*pq.m + a, [2., 3.]),
            (lambda: a - 1*pq.cm, [.99, 1.99]),
            (lambda: 1*pq.cm - a, [-.99, -1.99]),
            (lambda: a - [1., 1.]*pq.m, [0., 1.]),
        ]
        for i, (f, expected) in enumerate(cases):
            with self.subTest(case=i):
                res = f()
                self.assertIsInstance(res, UncertainQuantity)
                self.assertQuantityEqual(res, expected*pq.m)
                self.assertQuantityEqual(res.uncertainty, [.1, .2]*pq.m)

    def test_uncertainquantity_add_subtract_dimensionless(self):
        u = UncertainQuantity(1, pq.percent, .1)
        cases = [(lambda: u + 1, 101), (lambda: 1 + u, 101), (lambda: u - 1, -99), (lambda: 1 - u, 99)]
        for i, (f, expected) in enumerate(cases):
            with self.subTest(case=i):
                res = f()
                self.assertIsInstance(res, UncertainQuantity)
                self.assertQuantityEqual(res, expected*pq.percent)
                self.assertQuantityEqual(res.uncertainty, .1*pq.percent)

    def test_uncertainquantity_add_broadcast_exact(self):
        d = UncertainQuantity(2., pq.dimensionless, .1)
        res = d + np.array([1., 2.])
        self.assertQuantityEqual(res, [3., 4.]*pq.dimensionless)
        self.assertQuantityEqual(res.uncertainty, [.1, .1]*pq.dimensionless)

    def test_uncertainquantity_multiply(self):
        a = UncertainQuantity([1, 2], 'm', [.1, .2])
        self.assertQuantityEqual(a*a, [1., 4.]*pq.m**2)
        self.assertQuantityEqual((a*a).uncertainty, [0.14142,0.56568]*pq.m**2)
        self.assertQuantityEqual(a*2, [2, 4]*pq.m)
        self.assertQuantityEqual((a*2).uncertainty, [0.2,0.4]*pq.m)

    def test_uncertainquantity_matmul(self):
        # Include zero entries in both operands so 0/0 never produces NaN
        a = UncertainQuantity(
            [[1., 2., 0.], [3., -4., 5.]],
            pq.m,
            [[0.1, 0.2, 0.3], [0.05, 0.15, 0.25]],
        )
        b = UncertainQuantity(
            [[2., 0.], [-1., 3.], [4., 1.]],
            pq.s,
            [[0.2, 0.1], [0.1, 0.2], [0.3, 0.05]],
        )
        res = a @ b
        self.assertIsInstance(res, UncertainQuantity)
        expected_val = a.magnitude @ b.magnitude
        expected_unc = np.sqrt(
            (a.uncertainty.magnitude**2) @ (b.magnitude**2)
            + (a.magnitude**2) @ (b.uncertainty.magnitude**2)
        )
        self.assertQuantityEqual(res, expected_val * pq.m * pq.s)
        self.assertQuantityEqual(res.uncertainty, expected_unc * pq.m * pq.s)
        self.assertEqual(res.uncertainty.dimensionality, res.dimensionality)

        # Exact operands (Quantity, ndarray, list) on either side
        q_b = Quantity(b.magnitude, pq.s)
        q_a = Quantity(a.magnitude, pq.m)
        expected_a_only = np.sqrt((a.uncertainty.magnitude**2) @ (b.magnitude**2))
        expected_b_only = np.sqrt((a.magnitude**2) @ (b.uncertainty.magnitude**2))

        for rhs, expected_units in (
            (q_b, pq.m * pq.s),
            (b.magnitude, pq.m),
            (b.magnitude.tolist(), pq.m),
        ):
            r = a @ rhs
            self.assertIsInstance(r, UncertainQuantity)
            self.assertQuantityEqual(r, expected_val * expected_units)
            self.assertQuantityEqual(r.uncertainty, expected_a_only * expected_units)

        for lhs, expected_units in (
            (q_a, pq.m * pq.s),
            (a.magnitude, pq.s),
            (a.magnitude.tolist(), pq.s),
        ):
            r = lhs @ b
            self.assertIsInstance(r, UncertainQuantity)
            self.assertQuantityEqual(r, expected_val * expected_units)
            self.assertQuantityEqual(r.uncertainty, expected_b_only * expected_units)

        # 1D @ 1D matches elementwise sum of products
        v1 = UncertainQuantity([1., 2.], pq.m, [0.1, 0.2])
        v2 = UncertainQuantity([3., 4.], pq.s, [0.3, 0.4])
        dot = v1 @ v2
        ref = v1[0] * v2[0] + v1[1] * v2[1]
        self.assertIsInstance(dot, UncertainQuantity)
        self.assertEqual(dot.shape, ())
        self.assertQuantityEqual(dot, ref)
        self.assertQuantityEqual(dot.uncertainty, ref.uncertainty)

        # float32 dtype preservation and uint8 exact RHS (no integer overflow)
        f32_u = Quantity([[0.1, 0.2], [0.1, 0.1]], pq.m, dtype=np.float32)
        f32_a = UncertainQuantity([[1., 2.], [3., 4.]], pq.m, f32_u, dtype=np.float32)
        f32_b = Quantity([[2., 0.], [1., 3.]], pq.s, dtype=np.float32)
        f32_r = f32_a @ f32_b
        self.assertEqual(f32_r.dtype, np.float32)
        self.assertEqual(f32_r.uncertainty.dtype, np.float32)

        u8 = np.array([[200, 0], [0, 200]], dtype=np.uint8)
        u8_r = UncertainQuantity([[1., 2.], [3., 4.]], pq.m, [[0.1, 0.2], [0.1, 0.1]]) @ u8
        self.assertQuantityEqual(u8_r.uncertainty, [[20., 40.], [20., 20.]] * pq.m)

        # Complex operands keep real non-negative uncertainty
        ca = UncertainQuantity([[1 + 1j, 2]], pq.m, [[0.1, 0.2]], dtype=np.complex128)
        cb = np.array([[1 - 1j], [3j]]) * pq.s
        cr = ca @ cb
        self.assertQuantityEqual(cr, [[2 + 6j]] * pq.m * pq.s)
        self.assertQuantityEqual(
            cr.uncertainty,
            [[np.sqrt(0.1**2 * 2 + 0.2**2 * 9)]] * pq.m * pq.s,
        )

        # Delegates to right operand's __rmatmul__ when ndarray returns NotImplemented
        class CustomRHS:
            __array_ufunc__ = None

            def __rmatmul__(self, other):
                return ("delegated", other)

        tag, lhs_seen = v1 @ CustomRHS()
        self.assertEqual(tag, "delegated")
        self.assertIs(lhs_seen, v1)

    def test_uncertainquantity_in_place_matmul(self):
        sq_a = UncertainQuantity([[1., 2.], [3., 4.]], pq.m, [[0.1, 0.2], [0.1, 0.1]])
        sq_b = UncertainQuantity([[2., 0.], [1., 3.]], pq.s, [[0.2, 0.1], [0.1, 0.2]])
        expected = sq_a @ sq_b
        orig = sq_a
        sq_a @= sq_b
        self.assertIs(sq_a, orig)
        self.assertQuantityEqual(sq_a, expected)
        self.assertQuantityEqual(sq_a.uncertainty, expected.uncertainty)

        # Self-aliasing @= snapshots before mutating
        sq_self = UncertainQuantity([[1., 2.], [3., 4.]], pq.m, [[0.1, 0.2], [0.1, 0.1]])
        expected_self = sq_self @ sq_self
        sq_self @= sq_self
        self.assertQuantityEqual(sq_self, expected_self)
        self.assertQuantityEqual(sq_self.uncertainty, expected_self.uncertainty)

        # View of an UncertainQuantity rejects unit-changing @= before mutating
        base_uq = UncertainQuantity([[1., 2.], [3., 4.]], pq.m, [[0.1, 0.2], [0.1, 0.1]])
        view_uq = base_uq.T
        with self.assertRaisesRegex(ValueError, 'modify units of a view'):
            view_uq @= Quantity([[2., 0.], [1., 3.]], pq.s)
        self.assertQuantityEqual(base_uq, [[1., 2.], [3., 4.]] * pq.m)
        self.assertQuantityEqual(base_uq.uncertainty, [[0.1, 0.2], [0.1, 0.1]] * pq.m)

    def test_uncertainquantity_negative(self):
        a = UncertainQuantity([1, 2], 'm', [.1, .2])
        self.assertQuantityEqual(-a, [-1., -2.]*pq.m)
        self.assertQuantityEqual((-a).uncertainty, [0.1, 0.2]*pq.m)
        self.assertQuantityEqual(-a, a*-1)
        self.assertQuantityEqual((-a).uncertainty, (a*-1).uncertainty)

    def test_uncertainquantity_divide(self):
        a = UncertainQuantity([1, 2], 'm', [.1, .2])
        self.assertQuantityEqual(a/a, [1., 1.])
        self.assertQuantityEqual((a/a).uncertainty, [0.14142, 0.14142])
        self.assertQuantityEqual(a/pq.m, [1., 2.])
        self.assertQuantityEqual((a/pq.m).uncertainty, [0.1, 0.2])
        self.assertQuantityEqual(a/2, [0.5, 1.]*pq.m)
        self.assertQuantityEqual((a/2).uncertainty, [0.05, 0.1 ]*pq.m)
        self.assertQuantityEqual(1/a, [1., 0.5]/pq.m)
        self.assertQuantityEqual((1/a).uncertainty, [0.1, 0.05]/pq.m)

    def test_uncertaintity_mean(self):
        a = UncertainQuantity([1,2], 'm', [.1,.2])
        mean0 = np.sum(a)/np.size(a) # calculated traditionally
        mean1 = a.mean()        # calculated using this code
        self.assertQuantityEqual(mean0, mean1)

    def test_uncertaintity_nanmean(self):
        a = UncertainQuantity([1,2], 'm', [.1,.2])
        b = UncertainQuantity([1,2,np.nan], 'm', [.1,.2,np.nan])
        self.assertQuantityEqual(a.mean(),b.nanmean())

    def test_uncertainty_sqrt(self):
        a = UncertainQuantity([1,2], 'm', [.1,.2])
        self.assertQuantityEqual(a**0.5, a.sqrt())

    def test_uncertainty_nansum(self):
        uq = UncertainQuantity([1,2], 'm', [1,1])
        uq_nan = UncertainQuantity([1,2,np.nan], 'm', [1,1,np.nan])
        self.assertQuantityEqual(np.sum(uq), np.nansum(uq))
        self.assertQuantityEqual(np.sum(uq), uq_nan.nansum())

    def test_uncertainty_minmax_nan_arg(self):
        q = [[1, 2], [3, 4]] * pq.m        # quantity
        self.assertQuantityEqual(q.min(), 1*pq.m) # min
        self.assertQuantityEqual(q.max(), 4*pq.m) # max
        self.assertQuantityEqual(q.argmin(), 0) # argmin
        self.assertQuantityEqual(q.argmax(), 3) # argmax
        # uncertain quantity
        uq = UncertainQuantity([[1,2],[3,4]], pq.m, [[1,1],[1,1]])
        self.assertQuantityEqual(uq.min(), 1*pq.m) # min
        self.assertQuantityEqual(uq.max(), 4*pq.m) # max
        self.assertQuantityEqual(uq.argmin(), 0) # argmin
        self.assertQuantityEqual(uq.argmax(), 3) # argmax
        # now repeat the above with NaNs
        nanq = [[1, 2], [3, 4], [np.nan,np.nan]] * pq.m        # quantity
        nanuq = UncertainQuantity([[1,2],[3,4],[np.nan,np.nan]],
                               pq.m,
                               [[1,1],[1,1],[np.nan,np.nan]])
        self.assertQuantityEqual(nanq.nanmin(), 1*pq.m) # min
        self.assertQuantityEqual(nanq.nanmax(), 4*pq.m) # max
        self.assertQuantityEqual(nanq.nanargmin(), 0) # argmin
        self.assertQuantityEqual(nanq.nanargmax(), 3) # argmax
        self.assertQuantityEqual(nanuq.nanmin(), 1*pq.m) # min
        self.assertQuantityEqual(nanuq.nanmax(), 4*pq.m) # max
        self.assertQuantityEqual(nanuq.nanargmin(), 0) # argmin
        self.assertQuantityEqual(nanuq.nanargmax(), 3) # argmax
