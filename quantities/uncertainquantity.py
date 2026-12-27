"""
"""

import warnings

import numpy as np

from . import QuantitiesDeprecationWarning, markup
from .decorators import with_doc
from .quantity import Quantity, scale_other_units


def _uncertainty_of(q):
    """Return the uncertainty of a Quantity, which is zero if it has none."""
    try:
        return q.uncertainty
    except AttributeError:
        return Quantity(np.zeros(q.shape), q._dimensionality)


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

    def __neg__(self):
        return self*-1

    @with_doc(Quantity.__truediv__, use_header=False)
    def __truediv__(self, other):
        res = super().__truediv__(other)
        try:
            other_uncertainty = other.uncertainty
        except AttributeError:
            other = np.asanyarray(other)
            u = (self.uncertainty**2/other**2)**0.5
        else:
            operands = (self, other, self.uncertainty, other_uncertainty)
            is_complex = any(np.iscomplexobj(q) for q in operands) or any(
                np.iscomplexobj(value)
                for q in operands if q.dtype.kind == 'O'
                for value in q.flat
            )
            if is_complex:
                # Preserve the established complex square-root branch convention.
                sru = self.relative_uncertainty
                oru = other.relative_uncertainty
                u = res.view(Quantity) * (sru**2 + oru**2)**0.5
            else:
                # written in terms of the absolute uncertainties, so that the
                # result is not negative and a zero numerator is allowed
                su = self.uncertainty.magnitude
                ou = res.magnitude * other_uncertainty.magnitude
                if su.dtype.kind == 'O' or ou.dtype.kind == 'O':
                    # np.hypot does not accept object arrays
                    total = (su**2 + ou**2)**0.5
                else:
                    total = np.hypot(su, ou)
                u = Quantity(
                    total / np.abs(other.magnitude), res.dimensionality
                )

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
        exponent = np.asarray(other, dtype=float)
        magnitude = np.asarray(self.magnitude)
        magnitude = magnitude.astype(np.result_type(magnitude, exponent))
        sigma = self.uncertainty.magnitude
        with np.errstate(divide='ignore', invalid='ignore'):
            derivative = np.abs(exponent * magnitude**(exponent - 1))
            u = np.where((sigma == 0) | (exponent == 0), 0, derivative * sigma)
        res.uncertainty = Quantity(u, res.dimensionality)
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

    def _select(self, argfunc, axis):
        """
        Return the elements picked by argfunc, with their uncertainties.
        """
        if axis is None:
            return self[np.unravel_index(argfunc(self.magnitude), self.shape)]
        index = np.expand_dims(argfunc(self.magnitude, axis=axis), axis)
        value, uncertainty = (
            np.take_along_axis(a, index, axis).squeeze(axis)
            for a in (self.magnitude, self.uncertainty.magnitude)
        )
        return UncertainQuantity(value, self.dimensionality, uncertainty, dtype=self.dtype)

    @with_doc(np.ndarray.max)
    def max(self, axis=None, out=None):
        return self._select(np.argmax, axis)

    @with_doc(np.nanmax)
    def nanmax(self, axis=None, out=None):
        return self._select(np.nanargmax, axis)

    @with_doc(np.ndarray.min)
    def min(self, axis=None, out=None):
        return self._select(np.argmin, axis)

    @with_doc(np.nanmin)
    def nanmin(self, axis=None, out=None):
        return self._select(np.nanargmin, axis)

    @with_doc(np.ndarray.argmin)
    def argmin(self,axis=None, out=None):
        return self.magnitude.argmin(axis)

    @with_doc(np.ndarray.argmax)
    def argmax(self,axis=None, out=None):
        return self.magnitude.argmax(axis)

    @with_doc(np.nanargmin)
    def nanargmin(self,axis=None, out=None):
        return np.nanargmin(self.magnitude, axis)

    @with_doc(np.nanargmax)
    def nanargmax(self,axis=None, out=None):
        return np.nanargmax(self.magnitude, axis)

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
