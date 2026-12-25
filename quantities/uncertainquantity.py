"""
"""

import warnings

import numpy as np

from . import QuantitiesDeprecationWarning, markup
from .decorators import with_doc
from .quantity import Quantity, protected_multiplication, scale_other_units


def _uncertainty_of(q):
    """Return the uncertainty of a Quantity, which is zero if it has none."""
    try:
        return q.uncertainty
    except AttributeError:
        return Quantity(np.zeros(q.shape), q._dimensionality)


def _squared_abs(arr):
    """Return |arr|**2 in floating-point to avoid integer overflow and complex variance."""
    mag = np.abs(arr)
    if mag.dtype.kind != 'f':
        mag = mag.astype(float)
    return mag ** 2


def _matmul_uncertainty(a_mag, a_unc, b_mag, b_unc, dimensionality):
    """Propagate uncorrelated first-order uncertainty through matrix multiplication."""
    var = None
    if a_unc is not None:
        var = np.matmul(_squared_abs(a_unc), _squared_abs(b_mag))
    if b_unc is not None:
        b_var = np.matmul(_squared_abs(a_mag), _squared_abs(b_unc))
        var = b_var if var is None else var + b_var
    return Quantity(np.sqrt(var), dimensionality)


class UncertainQuantity(Quantity):

    # TODO: what is an appropriate value?
    __array_priority__ = 22

    def __new__(cls, data, units='', uncertainty=None, dtype='d', copy=None):
        if copy is not None:
            warnings.warn(("The 'copy' argument in UncertainQuantity is deprecated and will be removed in the future. "
                           "The argument has no effect since quantities-0.16.0 (to aid numpy-2.0 support)."),
                           QuantitiesDeprecationWarning, stacklevel=2)
        ret = Quantity.__new__(cls, data, units, dtype)
        # _uncertainty initialized to be dimensionless by __array_finalize__:
        ret._uncertainty._dimensionality = ret._dimensionality

        if uncertainty is not None:
            ret.uncertainty = Quantity(uncertainty, ret._dimensionality)
        elif isinstance(data, UncertainQuantity):
            ret.uncertainty = data.uncertainty.rescale(ret.units)

        return ret

    @Quantity.units.setter  # type: ignore[attr-defined]
    def units(self, units):
        super()._set_units(units)
        self.uncertainty.units = self._dimensionality

    @property
    def _reference(self):
        ret = super()._reference.view(UncertainQuantity)
        ret.uncertainty = self.uncertainty._reference
        return ret

    @property
    def simplified(self):
        ret = super().simplified.view(UncertainQuantity)
        ret.uncertainty = self.uncertainty.simplified
        return ret

    @property
    def uncertainty(self):
        return self._uncertainty
    @uncertainty.setter
    def uncertainty(self, uncertainty):
        if not isinstance(uncertainty, Quantity):
            uncertainty = Quantity(uncertainty)
        try:
            assert self.shape == uncertainty.shape
        except AssertionError:
            raise ValueError('data and uncertainty must have identical shape')
        if uncertainty._dimensionality != self._dimensionality:
            uncertainty = uncertainty.rescale(self._dimensionality)
        self._uncertainty = uncertainty

    @property
    def relative_uncertainty(self):
        return self.uncertainty.magnitude/self.magnitude

    @with_doc(Quantity.rescale, use_header=False)
    def rescale(self, units, dtype=None):
        cls = UncertainQuantity
        ret = super(cls, self).rescale(units, dtype=dtype).view(cls)
        ret.uncertainty = self.uncertainty.rescale(units, dtype=dtype)
        return ret

    def __array_finalize__(self, obj):
        Quantity.__array_finalize__(self, obj)
        self._uncertainty = getattr(
            obj,
            'uncertainty',
            Quantity(
                np.zeros(self.shape, self.dtype),
                self._dimensionality,
            )
        )

    @with_doc(Quantity.__add__, use_header=False)
    @scale_other_units
    def __add__(self, other):
        res = super().__add__(other)
        u = (self.uncertainty**2+_uncertainty_of(other)**2)**0.5
        return UncertainQuantity(res, uncertainty=u)

    @with_doc(Quantity.__radd__, use_header=False)
    @scale_other_units
    def __radd__(self, other):
        return self.__add__(other)

    @with_doc(Quantity.__sub__, use_header=False)
    @scale_other_units
    def __sub__(self, other):
        res = super().__sub__(other)
        u = (self.uncertainty**2+_uncertainty_of(other)**2)**0.5
        return UncertainQuantity(res, uncertainty=u)

    @with_doc(Quantity.__rsub__, use_header=False)
    @scale_other_units
    def __rsub__(self, other):
        if not isinstance(other, UncertainQuantity):
            other = UncertainQuantity(other)

        return UncertainQuantity.__sub__(other, self)

    @with_doc(Quantity.__mul__, use_header=False)
    def __mul__(self, other):
        res = super().__mul__(other)
        try:
            sru = self.relative_uncertainty
            oru = other.relative_uncertainty
            ru = (sru**2+oru**2)**0.5
            u = res.view(Quantity) * ru
        except AttributeError:
            other = np.asanyarray(other)
            u = (self.uncertainty**2*other**2)**0.5

        res._uncertainty = u
        return res

    @with_doc(Quantity.__rmul__, use_header=False)
    def __rmul__(self, other):
        return self.__mul__(other)

    @with_doc(Quantity.__matmul__, use_header=False)
    def __matmul__(self, other):
        res = super().__matmul__(other)
        if res is NotImplemented or not isinstance(res, UncertainQuantity):
            return res
        b_arr = np.asanyarray(other)
        b_mag = b_arr.magnitude if isinstance(b_arr, Quantity) else b_arr
        b_unc = other.uncertainty.magnitude if isinstance(other, UncertainQuantity) else None
        res._uncertainty = _matmul_uncertainty(
            self.magnitude, self.uncertainty.magnitude, b_mag, b_unc, res.dimensionality
        )
        return res

    @with_doc(Quantity.__rmatmul__, use_header=False)
    def __rmatmul__(self, other):
        res = super().__rmatmul__(other)
        if res is NotImplemented or not isinstance(res, UncertainQuantity):
            return res
        a_arr = np.asanyarray(other)
        a_mag = a_arr.magnitude if isinstance(a_arr, Quantity) else a_arr
        a_unc = other.uncertainty.magnitude if isinstance(other, UncertainQuantity) else None
        res._uncertainty = _matmul_uncertainty(
            a_mag, a_unc, self.magnitude, self.uncertainty.magnitude, res.dimensionality
        )
        return res

    @with_doc(Quantity.__imatmul__, use_header=False)
    @protected_multiplication
    def __imatmul__(self, other):
        a_mag = self.magnitude.copy()
        a_unc = self.uncertainty.magnitude.copy()
        other_is_uq = isinstance(other, UncertainQuantity)
        if isinstance(other, np.ndarray) and np.may_share_memory(self, other):
            b_mag = (other.magnitude if isinstance(other, Quantity) else other).copy()
            b_unc = other.uncertainty.magnitude.copy() if other_is_uq else None
        else:
            b_mag = None
            b_unc = None
        res = super().__imatmul__(other)
        if res is NotImplemented or not isinstance(res, UncertainQuantity):
            return res
        if b_mag is None:
            b_arr = np.asanyarray(other)
            b_mag = b_arr.magnitude if isinstance(b_arr, Quantity) else b_arr
            b_unc = other.uncertainty.magnitude if other_is_uq else None
        res._uncertainty = _matmul_uncertainty(
            a_mag, a_unc, b_mag, b_unc, res.dimensionality
        )
        return res

    def __neg__(self):
        return self*-1

    @with_doc(Quantity.__truediv__, use_header=False)
    def __truediv__(self, other):
        res = super().__truediv__(other)
        try:
            sru = self.relative_uncertainty
            oru = other.relative_uncertainty
            ru = (sru**2+oru**2)**0.5
            u = res.view(Quantity) * ru
        except AttributeError:
            other = np.asanyarray(other)
            u = (self.uncertainty**2/other**2)**0.5

        res._uncertainty = u
        return res

    @with_doc(Quantity.__rtruediv__, use_header=False)
    def __rtruediv__(self, other):
        temp = UncertainQuantity(
            1/self.magnitude, self.dimensionality**-1,
            self.relative_uncertainty/self.magnitude
        )
        return other * temp

    @with_doc(Quantity.__pow__, use_header=False)
    def __pow__(self, other):
        res = super().__pow__(other)
        res.uncertainty = res.view(Quantity) * other * self.relative_uncertainty
        return res

    @with_doc(Quantity.__getitem__, use_header=False)
    def __getitem__(self, key):
        return UncertainQuantity(
            self.magnitude[key],
            self._dimensionality,
            self.uncertainty[key]
        )

    @with_doc(Quantity.__repr__, use_header=False)
    def __repr__(self):
        return '%s(%s, %s, %s)'%(
            self.__class__.__name__,
            repr(self.magnitude),
            self.dimensionality.string,
            repr(self.uncertainty.magnitude)
        )

    @with_doc(Quantity.__str__, use_header=False)
    def __str__(self):
        if markup.config.use_unicode:
            dims = self.dimensionality.unicode
        else:
            dims = self.dimensionality.string
        s = f'{str(self.magnitude)} {dims}\n+/-{str(self.uncertainty)} (1 sigma)'
        if markup.config.use_unicode:
            return s.replace('+/-', '±').replace(' sigma', 'σ')
        return s

    @with_doc(np.ndarray.sum)
    def sum(self, axis=None, dtype=None, out=None):
        return UncertainQuantity(
            self.magnitude.sum(axis, dtype, out),
            self.dimensionality,
            (np.sum(self.uncertainty.magnitude**2, axis))**0.5
        )

    @with_doc(np.nansum)
    def nansum(self, axis=None, dtype=None, out=None):
        return UncertainQuantity(
            np.nansum(self.magnitude, axis, dtype, out),
            self.dimensionality,
            (np.nansum(self.uncertainty.magnitude**2, axis))**0.5
        )

    @with_doc(np.ndarray.mean)
    def mean(self, axis=None, dtype=None, out=None):
        return UncertainQuantity(
            self.magnitude.mean(axis, dtype, out),
            self.dimensionality,
            ((1.0/np.size(self,axis))**2 * np.sum(self.uncertainty.magnitude**2, axis))**0.5
        )

    @with_doc(np.nanmean)
    def nanmean(self, axis=None, dtype=None, out=None):
        size = np.sum(~np.isnan(self),axis)
        return UncertainQuantity(
            np.nanmean(self.magnitude, axis, dtype, out),
            self.dimensionality,
            ((1.0/size)**2 * np.nansum(np.nan_to_num(self.uncertainty.magnitude)**2, axis))**0.5
        )

    @with_doc(np.sqrt)
    def sqrt(self, out=None):
        return self**0.5

    @with_doc(np.ndarray.max)
    def max(self, axis=None, out=None):
        idx = np.unravel_index(np.argmax(self.magnitude), self.shape)
        return self[idx]

    @with_doc(np.nanmax)
    def nanmax(self, axis=None, out=None):
        idx = np.unravel_index(np.nanargmax(self.magnitude), self.shape)
        return self[idx]

    @with_doc(np.ndarray.min)
    def min(self, axis=None, out=None):
        idx = np.unravel_index(np.argmin(self.magnitude), self.shape)
        return self[idx]

    @with_doc(np.nanmin)
    def nanmin(self, axis=None, out=None):
        idx = np.unravel_index(np.nanargmin(self.magnitude), self.shape)
        return self[idx]

    @with_doc(np.ndarray.argmin)
    def argmin(self,axis=None, out=None):
        return self.magnitude.argmin()

    @with_doc(np.ndarray.argmax)
    def argmax(self,axis=None, out=None):
        return self.magnitude.argmax()

    @with_doc(np.nanargmin)
    def nanargmin(self,axis=None, out=None):
        return np.nanargmin(self.magnitude)

    @with_doc(np.nanargmax)
    def nanargmax(self,axis=None, out=None):
        return np.nanargmax(self.magnitude)

    def __setstate__(self, state):
        ndarray_state = state[:-2]
        units, sigma = state[-2:]
        np.ndarray.__setstate__(self, ndarray_state)
        self._dimensionality = units
        self._uncertainty = sigma

    def __reduce__(self):
        """
        Return a tuple for pickling a Quantity.
        """
        reconstruct, reconstruct_args, state = super().__reduce__()
        state = state + (self._uncertainty,)
        return reconstruct, reconstruct_args, state
