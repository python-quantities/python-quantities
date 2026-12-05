from fractions import Fraction

import numpy as np

from .decorators import with_doc
from .quantity import Quantity
from .units import dimensionless, radian, turn  # type: ignore[no-redef]

__all__ = [
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "cos",
    "cosh",
    "cross",
    "cumprod",
    "cumsum",
    "diff",
    "ediff1d",
    "gradient",
    "hypot",
    "nansum",
    "np",
    "prod",
    "sin",
    "sinh",
    "sum",
    "tan",
    "tanh",
    "trapz",
    "unwrap",
]


@with_doc(np.prod)
def prod(a, axis=None, dtype=None, out=None):
    return a.prod(axis, dtype, out)

@with_doc(np.sum)
def sum(a, axis=None, dtype=None, out=None):
    return a.sum(axis, dtype, out)

@with_doc(np.nansum)
def nansum(a, axis=None):
    if not isinstance(a, Quantity):
        return np.nansum(a, axis)

    return Quantity(
        np.nansum(a.magnitude, axis),
        a.dimensionality
    )

@with_doc(np.cumprod)
def cumprod(a, axis=None, dtype=None, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.
    """
    return a.cumprod(axis, dtype, out)

@with_doc(np.cumsum)
def cumsum(a,axis=None, dtype=None, out=None):
    return a.cumsum(axis, dtype, out)

diff = np.diff

@with_doc(np.ediff1d)
def ediff1d(ary, to_end=None, to_begin=None):
    if not isinstance(ary, Quantity):
        return np.ediff1d(ary, to_end, to_begin)

    if isinstance(to_end, Quantity):
        to_end = to_end.rescale(ary.dimensionality).magnitude
    if isinstance(to_begin, Quantity):
        to_begin = to_begin.rescale(ary.dimensionality).magnitude

    return Quantity(
        np.ediff1d(ary.magnitude, to_end, to_begin),
        ary.dimensionality
    )

@with_doc(np.gradient)
def gradient(f, *varargs):
    # if no sample distances are specified, use dimensionless 1
    # this mimics the behavior of np.gradient, but perhaps we should
    # remove this default behavior
    # removed for now::
    #
    #   if len(varargs) == 0:
    #       varargs = (Quantity(1),)

    varargsQuantities = [Quantity(i) for i in varargs]
    varargsMag = tuple(i.magnitude for i in varargsQuantities)
    ret = np.gradient(f.magnitude, *varargsMag)

    if len(varargs) == 1:
        # if there was only one sample distance provided,
        # apply the units in all directions
        return tuple( Quantity(i, f.units/varargs[0].units)  for i  in ret)
    else:
        #give each output array the units of the input array
        #divided by the units of the spacing quantity given
        return tuple( Quantity(i, f.units/j.units)
                      for i,j  in zip( ret, varargsQuantities))

@with_doc(np.cross)
def cross (a, b , axisa=-1, axisb=-1, axisc=-1, axis=None):
    if not (isinstance(a, Quantity) and isinstance(b, Quantity)):
        return np.cross(a, b, axisa, axisb, axisc, axis)

    if not isinstance(a, Quantity):
        a = Quantity(a, dimensionless)
    if not isinstance(b, Quantity):
        b = Quantity(b, dimensionless)

    return Quantity(
        np.cross(a, b, axisa, axisb, axisc, axis),
        a._dimensionality*b._dimensionality
    )


def trapz(y, x=None, dx=1.0, axis=-1):
    r"""
    Integrate along the given axis using the composite trapezoidal rule.

    If `x` is provided, the integration happens in sequence along its
    elements - they are not sorted.

    Integrate `y` (`x`) along each 1d slice on the given axis, compute
    :math:`\int y(x) dx`.
    When `x` is specified, this integrates along the parametric curve,
    computing :math:`\int_t y(t) dt =
    \int_t y(t) \left.\frac{dx}{dt}\right|_{x=x(t)} dt`.

    Parameters
    ----------
    y : array_like
        Input array to integrate.
    x : array_like, optional
        The sample points corresponding to the `y` values. If `x` is None,
        the sample points are assumed to be evenly spaced `dx` apart. The
        default is None.
    dx : scalar, optional
        The spacing between sample points when `x` is None. The default is 1.
    axis : int, optional
        The axis along which to integrate.

    Returns
    -------
    trapz : float or ndarray
        Definite integral of `y` = n-dimensional array as approximated along
        a single axis by the trapezoidal rule. If `y` is a 1-dimensional array,
        then the result is a float. If `n` is greater than 1, then the result
        is an `n`-1 dimensional array.

    See Also
    --------
    sum, cumsum

    Notes
    -----
    Image [2]_ illustrates trapezoidal rule -- y-axis locations of points
    will be taken from `y` array, by default x-axis distances between
    points will be 1.0, alternatively they can be provided with `x` array
    or with `dx` scalar.  Return value will be equal to combined area under
    the red lines.

    Docstring is from the numpy 1.26 code base
    https://github.com/numpy/numpy/blob/v1.26.0/numpy/lib/function_base.py#L4857-L4984


    References
    ----------
    .. [1] Wikipedia page: https://en.wikipedia.org/wiki/Trapezoidal_rule

    .. [2] Illustration image:
           https://en.wikipedia.org/wiki/File:Composite_trapezoidal_rule_illustration.png

    """
    # this function has a weird input structure, so it is tricky to wrap it
    # perhaps there is a simpler way to do this
    if (
        not isinstance(y, Quantity)
        and not isinstance(x, Quantity)
        and not isinstance(dx, Quantity)
    ):
        return np.trapezoid(y, x=x, dx=dx, axis=axis)

    if not isinstance(y, Quantity):
        y = Quantity(y)
    if not isinstance(x, Quantity) and x is not None:
        x = Quantity(x)
    if not isinstance(dx, Quantity):
        dx = Quantity(dx)

    if x is None:
        ret = np.trapezoid(y.magnitude, x=x, dx=dx.magnitude, axis=axis)
        return Quantity ( ret, y.units * dx.units)
    else:
        ret = np.trapezoid(y.magnitude, x=x.magnitude, dx=dx.magnitude, axis=axis)
        return Quantity ( ret, y.units * x.units)

@with_doc(np.sin)
def sin(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to radians.

    Returns a dimensionless quantity.
    """
    if not isinstance(x, Quantity):
        return np.sin(x, out)

    return Quantity(np.sin(x.rescale(radian).magnitude, out))

@with_doc(np.arcsin)
def arcsin(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.

    Returns a quantity in units of radians.
    """
    if not isinstance(x, Quantity):
        return np.arcsin(x, out)

    return Quantity(
        np.arcsin(x.rescale(dimensionless).magnitude, out),
        radian
    )

@with_doc(np.cos)
def cos(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to radians.

    Returns a dimensionless quantity.
    """
    if not isinstance(x, Quantity):
        return np.cos(x, out)

    return Quantity(np.cos(x.rescale(radian).magnitude))

@with_doc(np.arccos)
def arccos(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.

    Returns a quantity in units of radians.
    """
    if not isinstance(x, Quantity):
        return np.arccos(x, out)

    return Quantity(
        np.arccos(x.rescale(dimensionless).magnitude, out),
        radian
    )

@with_doc(np.tan)
def tan(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to radians.

    Returns a dimensionless quantity.
    """
    if not isinstance(x, Quantity):
        return np.tan(x, out)

    return Quantity(np.tan(x.rescale(radian).magnitude))

@with_doc(np.arctan)
def arctan(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.

    Returns a quantity in units of radians.
    """
    if not isinstance(x, Quantity):
        return np.arctan(x, out)

    return Quantity(
        np.arctan(x.rescale(dimensionless).magnitude, out),
        radian
    )

@with_doc(np.arctan2)
def arctan2(x1, x2, out=None):
    """
    Raises a ValueError if inputs do not have identical units.

    Returns a quantity in units of radians.
    """
    if not (isinstance(x1, Quantity) and isinstance(x2, Quantity)):
        return np.arctan2(x1, x2, out)

    if not isinstance(x1, Quantity):
        x1 = Quantity(x1, dimensionless)
    if not isinstance(x2, Quantity):
        x2 = Quantity(x2, dimensionless)

    if x1._dimensionality.simplified != x2._dimensionality.simplified:
        raise ValueError(
            f'x1 and x2 must have identical units, got "{str(x1._dimensionality)}" and "{str(x2._dimensionality)}"'
        )

    return Quantity(
        np.arctan2(x1.magnitude, x2.magnitude, out),
        radian
    )

@with_doc(np.hypot)
def hypot(x1, x2, out = None):
    """
    Raises a ValueError if inputs do not have identical units.
    """
    if not (isinstance(x1, Quantity) and isinstance(x2, Quantity)):
        return np.hypot(x1, x2, out)

    if not isinstance(x1, Quantity):
        x1 = Quantity(x1, dimensionless)
    if not isinstance(x2, Quantity):
        x2 = Quantity(x2, dimensionless)

    if x1._dimensionality != x2._dimensionality:
        raise ValueError(
            f'x1 and x2 must have identical units, got "{str(x1._dimensionality)}" and "{str(x2._dimensionality)}"'
        )

    return Quantity(
        np.hypot(x1.magnitude, x2.magnitude, out),
        x1.dimensionality
    )

def _unwrap_integer_phase(data, discont, axis, period):
    # Widen before differencing: e.g. uint16(5) - uint16(10) wraps.
    if np.isfinite(period) and period % 1 == 0:
        period = int(period)
    bounds = np.iinfo(np.int32)
    if (int(data.min(initial=0)) >= bounds.min and int(data.max(initial=0)) <= bounds.max
            and period <= bounds.max):
        return np.unwrap(data.astype(np.int64, copy=False), discont, axis, period=period)

    # Native integer differences can overflow, and float64 can lose even
    # a one-unit change at a large offset. Let NumPy do the same unwrap
    # with Python integers and an exact half-period.
    if not np.isfinite(period) or period <= 0:
        return np.unwrap(data.astype(float), discont, axis, period=period)
    exact_period = Fraction(*np.asarray(period).item().as_integer_ratio())
    result = np.unwrap(data.astype(object), discont, axis, period=np.array(exact_period))
    if exact_period.denominator != 1:
        floating = result.astype(np.result_type(data.dtype, period))
        if np.array_equal(result, data) and not np.array_equal(result, floating.astype(object)):
            return data.copy()
        return floating
    lo, hi = result.min(initial=0), result.max(initial=0)
    for dtype in (np.int64, np.uint64):
        bounds = np.iinfo(dtype)
        if bounds.min <= lo and hi <= bounds.max:
            return result.astype(dtype)
    return result


def _angle_unit_size(units):
    # Recognise exact subdivisions of a turn (degrees, gradians, arcminutes)
    # or a radian (milliradians). Keep the ratio until the final conversion:
    # rounding an intermediate value can reverse a half-period tie.
    for reference, size in ((turn, Fraction(2*np.pi)), (radian, Fraction(1))):
        scale = units.rescale(reference).item()
        # A subdivision can be exact in only one conversion direction:
        # one turn rescales to 1296000 arcseconds, whereas one arcsecond
        # in turns is rounded in the unit's chain of definitions.
        count = reference.rescale(units).item()
        divisor = round(count)
        if divisor and (count == divisor or scale == 1 / divisor):
            return size / divisor
    return Fraction(scale)


def _unwrap_parameter(value, units):
    if not isinstance(value, Quantity):
        return value
    if value.dimensionality == units.dimensionality or units.dimensionality.simplified:
        scaled = value.rescale(units)
        return scaled.item() if scaled.ndim == 0 else scaled.magnitude
    ratio = _angle_unit_size(value.units) / _angle_unit_size(units)
    if value.ndim == 0 and np.isfinite(value.item()):
        return float(Fraction(*value.item().as_integer_ratio()) * ratio)
    return value.magnitude * float(ratio)


@with_doc(np.unwrap)
def unwrap(p, discont=None, axis=-1, *, period=None):
    """
    The result keeps the input units. Quantities convertible to radians
    (including scaled dimensionless quantities) default to one full turn.
    Other inputs default to 2*pi in their own units. Numeric periods and
    discontinuities use the input units. For plain input, quantity-valued
    periods and discontinuities are converted to radians.
    """
    units = p.units if isinstance(p, Quantity) else radian
    if period is None:
        period = turn if isinstance(p, Quantity) and not p.dimensionality.simplified else 2*np.pi
    period = _unwrap_parameter(period, units)
    discont = _unwrap_parameter(discont, units)

    if not isinstance(p, Quantity):
        return np.unwrap(p, discont, axis, period=period)
    data = p.magnitude
    if data.dtype.kind in 'iu':
        return Quantity(_unwrap_integer_phase(data, discont, axis, period), units)
    return Quantity(np.unwrap(data, discont, axis, period=period), units)

@with_doc(np.sinh)
def sinh(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.
    """
    if not isinstance(x, Quantity):
        return np.sinh(x, out)

    return Quantity(
        np.sinh(x.rescale(dimensionless).magnitude, out),
        dimensionless
    )

@with_doc(np.cosh)
def cosh(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.
    """
    if not isinstance(x, Quantity):
        return np.cosh(x, out)

    return Quantity(
        np.cosh(x.rescale(dimensionless).magnitude, out),
        dimensionless
    )

@with_doc(np.tanh)
def tanh(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.
    """
    if not isinstance(x, Quantity):
        return np.tanh(x, out)

    return Quantity(
        np.tanh(x.rescale(dimensionless).magnitude, out),
        dimensionless
    )

@with_doc(np.arcsinh)
def arcsinh(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.
    """
    if not isinstance(x, Quantity):
        return np.arcsinh(x, out)

    return Quantity(
        np.arcsinh(x.rescale(dimensionless).magnitude, out),
        dimensionless
    )

@with_doc(np.arccosh)
def arccosh(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.
    """
    if not isinstance(x, Quantity):
        return np.arccosh(x, out)

    return Quantity(
        np.arccosh(x.rescale(dimensionless).magnitude, out),
        dimensionless
    )

@with_doc(np.arctanh)
def arctanh(x, out=None):
    """
    Raises a ValueError if input cannot be rescaled to a dimensionless
    quantity.
    """
    if not isinstance(x, Quantity):
        return np.arctanh(x, out)

    return Quantity(
        np.arctanh(x.rescale(dimensionless).magnitude, out),
        dimensionless
    )
