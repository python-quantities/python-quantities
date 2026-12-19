import numpy as np

from .. import Quantity, inch, ms, parse_quantity, percent, s
from .common import TestCase


class TestParsing(TestCase):

    def test_round_trip(self):
        for data in (3.0, [3, 4, 5], [1.25], [-1e-8, 2e9]):
            original = Quantity(data, ms)
            parsed = parse_quantity(str(original))
            np.testing.assert_array_equal(parsed.magnitude, original.magnitude)
            self.assertQuantityEqual(parsed, original)

    def test_integer_limits(self):
        for values, dtype in (([-2**63, 0, 2**63 - 1], np.int64),
                              ([1, 2**63 + 1, 2**64 - 1], np.uint64)):
            original = Quantity(values, ms, dtype=dtype)
            parsed = parse_quantity(str(original))
            self.assertEqual(parsed.dtype, dtype)
            self.assertEqual(parsed.magnitude.tolist(), values)
        self.assertEqual(int(parse_quantity(f'{2**64 - 1} ms').magnitude), 2**64 - 1)

    def test_inexact_or_out_of_range(self):
        for magnitude in (str(2**64), str(-2**63 - 1), f'[-1 {2**63}]',
                          f'[{2**53 + 1} 1.5]', '1e999', '9' * 5000):
            with self.subTest(magnitude=magnitude[:32]), self.assertRaises(ValueError):
                parse_quantity(magnitude + ' ms')

    def test_whitespace_and_units(self):
        q = parse_quantity('  [ -1.5e3\n  +2000 ]\tmilliseconds  ')
        np.testing.assert_allclose(q.rescale(s).magnitude, [-1.5, 2])

    def test_non_identifier_symbols(self):
        self.assertQuantityEqual(parse_quantity('3 in'), 3 * inch)
        self.assertQuantityEqual(parse_quantity('20 %'), 20 * percent)

    def test_bad_inputs(self):
        for text in ('3', '3ms', '3 4 ms', '[] ms', '[1 ... 3] ms',
                     '[3, 4] ms', '[[1 2]] ms', '[3 4 ms'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_quantity(text)
        for symbol in ('no_such_unit', 'UnitQuantity', '2*ms', 'm/s'):
            with self.subTest(symbol=symbol), self.assertRaises(LookupError):
                parse_quantity('3 ' + symbol)
