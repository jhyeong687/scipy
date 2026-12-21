import math
import warnings

from numpy.exceptions import RankWarning

from scipy._lib._array_api import (array_namespace, xp_compat_namespace,
                                   xp_swapaxes, xp_device)
import scipy._external.array_api_extra as xpx

from scipy.ndimage import convolve1d
from scipy.signal import _polyutils as _pu


def _legendre_derivatives(x, degree, d, initial):
    """Evaluate the d-th derivatives of P_0, ..., P_degree at x.

    The nonzero terms are proportional to the Gegenbauer polynomials
    with parameter d + 1/2 (DLMF 18.9.19). Start their three-term
    recurrence with the supplied value of the d-th derivative of P_d.
    """
    values = [0.] * (d + 1) + [initial]
    for k in range(d, degree):
        values.append(((2*k + 1)*x*values[-1] - (k + d)*values[-2]) / (k + 1 - d))
    return values[1:]


def _legendre_window(window_length, polyorder, *, xp, device):
    """Return the scaled grid, its scale and the Legendre design matrix."""
    center = (window_length - 1) / 2
    scale = max(center, 1.)
    x = (xp.arange(window_length, dtype=xp.float64, device=device) - center) / scale
    basis = _legendre_derivatives(x, polyorder, 0, xp.ones_like(x))
    return x, scale, xp.stack(basis)


def savgol_coeffs(window_length, polyorder, deriv=0, delta=1.0, pos=None,
                  use="conv", *, xp=None, device=None):
    """Compute the coefficients for a 1-D Savitzky-Golay FIR filter.

    Parameters
    ----------
    window_length : int
        The length of the filter window (i.e., the number of coefficients).
    polyorder : int
        The order of the polynomial used to fit the samples.
        `polyorder` must be less than `window_length`.
    deriv : int, optional
        The order of the derivative to compute. This must be a
        nonnegative integer. The default is 0, which means to filter
        the data without differentiating.
    delta : float, optional
        The spacing of the samples to which the filter will be applied.
        This is only used if deriv > 0.
    pos : int or None, optional
        If pos is not None, it specifies evaluation position within the
        window. The default is the middle of the window.
    use : str, optional
        Either 'conv' or 'dot'. This argument chooses the order of the
        coefficients. The default is 'conv', which means that the
        coefficients are ordered to be used in a convolution. With
        use='dot', the order is reversed, so the filter is applied by
        dotting the coefficients with the data set.
    xp : array_namespace, optional
        Optional array namespace.
        Should be compatible with the array API standard, or supported by
        array-api-compat.
        Default: ``numpy``
    device : any
        optional device specification for output. Should match one of the
        supported device specifications in ``xp``.

    Returns
    -------
    coeffs : 1-D ndarray
        The filter coefficients.

    See Also
    --------
    savgol_filter

    Notes
    -----
    .. versionadded:: 0.14.0

    References
    ----------
    A. Savitzky, M. J. E. Golay, Smoothing and Differentiation of Data by
    Simplified Least Squares Procedures. Analytical Chemistry, 1964, 36 (8),
    pp 1627-1639.
    Jianwen Luo, Kui Ying, and Jing Bai. 2005. Savitzky-Golay smoothing and
    differentiation filter for even number data. Signal Process.
    85, 7 (July 2005), 1429-1434.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.signal import savgol_coeffs
    >>> savgol_coeffs(5, 2)
    array([-0.08571429,  0.34285714,  0.48571429,  0.34285714, -0.08571429])
    >>> savgol_coeffs(5, 2, deriv=1)
    array([ 2.00000000e-01,  1.00000000e-01,  2.07548111e-16, -1.00000000e-01,
           -2.00000000e-01])

    Note that use='dot' simply reverses the coefficients.

    >>> savgol_coeffs(5, 2, pos=3)
    array([ 0.25714286,  0.37142857,  0.34285714,  0.17142857, -0.14285714])
    >>> savgol_coeffs(5, 2, pos=3, use='dot')
    array([-0.14285714,  0.17142857,  0.34285714,  0.37142857,  0.25714286])
    >>> savgol_coeffs(4, 2, pos=3, deriv=1, use='dot')
    array([0.45,  -0.85,  -0.65,  1.05])

    `x` contains data from the parabola x = t**2, sampled at
    t = -1, 0, 1, 2, 3.  `c` holds the coefficients that will compute the
    derivative at the last position.  When dotted with `x` the result should
    be 6.

    >>> x = np.array([1, 0, 1, 4, 9])
    >>> c = savgol_coeffs(5, 2, pos=4, deriv=1, use='dot')
    >>> c.dot(x)
    6.0
    """

    # An alternative method for finding the coefficients when deriv=0 is
    #    t = np.arange(window_length)
    #    unit = (t == pos).astype(int)
    #    coeffs = np.polyval(np.polyfit(t, unit, polyorder), t)
    # The method implemented here is faster.

    # To recreate the table of sample coefficients shown in the chapter on
    # the Savitzy-Golay filter in the Numerical Recipes book, use
    #    window_length = nL + nR + 1
    #    pos = nL + 1
    #    c = savgol_coeffs(window_length, M, pos=pos, use='dot')

    if polyorder >= window_length:
        raise ValueError("polyorder must be less than window_length.")

    if deriv < 0:
        raise ValueError("deriv must be nonnegative.")

    center = (window_length - 1) / 2
    if pos is None:
        pos = center

    if not (0 <= pos < window_length):
        raise ValueError("pos must be nonnegative and less than "
                         "window_length.")

    if use not in ['conv', 'dot']:
        raise ValueError("`use` must be 'conv' or 'dot'")

    xp = xp_compat_namespace(xp)

    if deriv > polyorder:
        coeffs = xp.zeros(window_length, dtype=xp.float64, device=device)
        return coeffs

    # A polynomial interpolating every sample returns that sample exactly
    # at an integer position. Avoid an ill-conditioned square solve.
    if deriv == 0 and polyorder == window_length - 1 and pos == int(pos):
        i = int(pos) if use == "dot" else window_length - 1 - int(pos)
        coeffs = xp.zeros(window_length, dtype=xp.float64, device=device)
        return xpx.at(coeffs, i).set(1.)

    # The same polynomial space can be represented by Legendre polynomials
    # on [-1, 1]. This avoids the ill-conditioned powers of sample offsets.
    _, scale, A = _legendre_window(window_length, polyorder, xp=xp, device=device)
    if use == "conv":
        A = xp.flip(A, axis=1)

    # Reproduce the requested derivative at pos for each row. The d-th
    # derivative of P_d is (2d-1)!!, with a factor 1/scale per derivative
    # to convert back to sample coordinates.
    t = (pos - center) / scale
    initial = math.prod((2*k + 1) / scale for k in range(deriv))
    values = _legendre_derivatives(t, polyorder, deriv, initial)
    y = xp.asarray(values, dtype=xp.float64, device=device)
    if deriv:
        y = y * (1.0 / delta**deriv)

    # Find the least-squares solution of A*c = y
    coeffs, _, _, _ = _pu._lstsq(A, y, xp=xp)

    # Restore the parity of centered filters after roundoff in the solve.
    if pos == center:
        coeffs = (coeffs + (-1)**deriv * xp.flip(coeffs)) / 2
    return coeffs


def _fit_edges_polyfit(x, window_length, polyorder, deriv, delta, axis, y):
    """Fit both edge windows in the same basis as the interior filter."""
    xp = array_namespace(x)
    half = window_length // 2
    if not half or deriv > polyorder:
        return y

    # Put the sample axis first and solve for both windows at once.
    xx = xp_swapaxes(x, axis, 0, xp)
    if deriv == 0 and polyorder == window_length - 1:
        left, right = xx[:half, ...], xx[-half:, ...]
    else:
        first = xp.reshape(xx[:window_length, ...], (window_length, -1))
        last = xp.reshape(xx[-window_length:, ...], (window_length, -1))
        data = xp.concat((first, last), axis=1)

        t, scale, basis = _legendre_window(window_length, polyorder, xp=xp,
                                           device=xp_device(x))
        A = basis.T
        rcond = window_length * xp.finfo(t.dtype).eps
        coeffs, _, rank, _ = _pu._lstsq(A, data, rcond=rcond, xp=xp)
        if rank != polyorder + 1:
            msg = "Polyfit may be poorly conditioned"
            warnings.warn(msg, RankWarning, stacklevel=2)

        if deriv:
            factor = math.prod((2*k + 1) / scale for k in range(deriv))
            initial = xp.ones_like(t) * factor
            basis = _legendre_derivatives(t, polyorder, deriv, initial)
            A = xp.stack(basis[deriv:], axis=1) / delta**deriv
            coeffs = coeffs[deriv:, :]

        # Only evaluate each fit at the corresponding end of the window.
        m = first.shape[1]
        shape = (half, *xx.shape[1:])
        left = xp.reshape(A[:half, :] @ coeffs[:, :m], shape)
        right = xp.reshape(A[-half:, :] @ coeffs[:, m:], shape)

    yy = xp_swapaxes(y, axis, 0, xp)
    left = xp.astype(left, y.dtype, copy=False)
    right = xp.astype(right, y.dtype, copy=False)
    yy = xpx.at(yy, (slice(half), ...)).set(left)
    yy = xpx.at(yy, (slice(-half, None), ...)).set(right)
    return xp_swapaxes(yy, axis, 0, xp)


def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0,
                  axis=-1, mode='interp', cval=0.0):
    """ Apply a Savitzky-Golay filter to an array.

    This is a 1-D filter. If `x`  has dimension greater than 1, `axis`
    determines the axis along which the filter is applied.

    Parameters
    ----------
    x : array_like
        The data to be filtered. If `x` is not a single or double precision
        floating point array, it will be converted to type ``numpy.float64``
        before filtering.
    window_length : int
        The length of the filter window (i.e., the number of coefficients).
        If `mode` is 'interp', `window_length` must be less than or equal
        to the size of `x`.
    polyorder : int
        The order of the polynomial used to fit the samples.
        `polyorder` must be less than `window_length`.
    deriv : int, optional
        The order of the derivative to compute. This must be a
        nonnegative integer. The default is 0, which means to filter
        the data without differentiating.
    delta : float, optional
        The spacing of the samples to which the filter will be applied.
        This is only used if deriv > 0. Default is 1.0.
    axis : int, optional
        The axis of the array `x` along which the filter is to be applied.
        Default is -1.
    mode : str, optional
        Must be 'mirror', 'constant', 'nearest', 'wrap' or 'interp'. This
        determines the type of extension to use for the padded signal to
        which the filter is applied.  When `mode` is 'constant', the padding
        value is given by `cval`.  See the Notes for more details on 'mirror',
        'constant', 'wrap', and 'nearest'.
        When the 'interp' mode is selected (the default), no extension
        is used.  Instead, a degree `polyorder` polynomial is fit to the
        last `window_length` values of the edges, and this polynomial is
        used to evaluate the last `window_length // 2` output values.
    cval : scalar, optional
        Value to fill past the edges of the input if `mode` is 'constant'.
        Default is 0.0.

    Returns
    -------
    y : ndarray, same shape as `x`
        The filtered data.

    See Also
    --------
    savgol_coeffs

    Notes
    -----
    When `deriv` is greater than 0, `window_length` controls the tradeoff
    between noise amplification and bias. A short window can amplify noise
    in `x`, while a long window can smooth out features of the signal and
    bias the derivative estimate. Increasing `window_length` can reduce noise,
    but it does not necessarily improve the derivative estimate.
    A suitable window length depends on the input signal-to-noise ratio,
    `polyorder`, and the number of samples across the features of interest.

    Details on the `mode` options:

    - 'mirror':
      Repeats the values at the edges in reverse order. The value
      closest to the edge is not included.
    - 'nearest':
      The extension contains the nearest input value.
    - 'constant':
      The extension contains the value given by the `cval` argument.
    - 'wrap':
      The extension contains the values from the other end of the array.

    For example, if the input is [1, 2, 3, 4, 5, 6, 7, 8], and
    `window_length` is 7, the following shows the extended data for
    the various `mode` options (assuming `cval` is 0)::

        mode       |   Ext   |         Input          |   Ext
        -----------+---------+------------------------+---------
        'mirror'   | 4  3  2 | 1  2  3  4  5  6  7  8 | 7  6  5
        'nearest'  | 1  1  1 | 1  2  3  4  5  6  7  8 | 8  8  8
        'constant' | 0  0  0 | 1  2  3  4  5  6  7  8 | 0  0  0
        'wrap'     | 6  7  8 | 1  2  3  4  5  6  7  8 | 1  2  3

    .. versionadded:: 0.14.0

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.signal import savgol_filter
    >>> np.set_printoptions(precision=2)  # For compact display.
    >>> x = np.array([2, 2, 5, 2, 1, 0, 1, 4, 9])

    Filter with a window length of 5 and a degree 2 polynomial.  Use
    the defaults for all other parameters.

    >>> savgol_filter(x, 5, 2)
    array([1.66, 3.17, 3.54, 2.86, 0.66, 0.17, 1.  , 4.  , 9.  ])

    Note that the last five values in x are samples of a parabola, so
    when mode='interp' (the default) is used with polyorder=2, the last
    three values are unchanged. Compare that to, for example,
    `mode='nearest'`:

    >>> savgol_filter(x, 5, 2, mode='nearest')
    array([1.74, 3.03, 3.54, 2.86, 0.66, 0.17, 1.  , 4.6 , 7.97])

    """
    if mode not in ["mirror", "constant", "nearest", "interp", "wrap"]:
        raise ValueError("mode must be 'mirror', 'constant', 'nearest' "
                         "'wrap' or 'interp'.")

    xp = array_namespace(x)
    x = xp.asarray(x)
    # Ensure that x is either single or double precision floating point.
    if x.dtype != xp.float64 and x.dtype != xp.float32:
        x = xp.astype(x, xp.float64)

    coeffs = savgol_coeffs(
        window_length, polyorder, deriv=deriv, delta=delta, xp=xp, device=xp_device(x)
    )

    if mode == "interp":
        if window_length > x.shape[axis]:
            raise ValueError("If mode is 'interp', window_length must be less "
                             "than or equal to the size of x.")

        # Do not pad. Instead, for the elements within `window_length // 2`
        # of the ends of the sequence, use the polynomial that is fitted to
        # the last `window_length` elements.
        y = convolve1d(x, coeffs, axis=axis, mode="constant")
        y = _fit_edges_polyfit(x, window_length, polyorder, deriv, delta, axis, y)
    else:
        # Any mode other than 'interp' is passed on to ndimage.convolve1d.
        y = convolve1d(x, coeffs, axis=axis, mode=mode, cval=cval)

    return y
