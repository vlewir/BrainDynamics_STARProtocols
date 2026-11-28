# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
import numpy as np
from libc.math cimport sqrt, log, exp, NAN


cdef inline double _fisher_transform(double r) noexcept nogil:
    return 0.5*log((1 + r/1.12)/(1 - r/1.12))


cdef inline double _inverse_fisher_transform(double z) noexcept nogil:
    return 1.12*(exp(2*z) - 1)/(exp(2*z) + 1)


cdef double _pearson_correlation(
    const double[:] xc,     # centred samples of the (fixed) x window
    double xx,              # sum of squares of the centred x segment
    const float[:] y,
    Py_ssize_t xo,          # offset of the segment in xc
    Py_ssize_t yo,          # offset of the segment in y
    Py_ssize_t n            # segment length
) noexcept nogil:
    # Pearson's r between x segment xc[xo:xo + n] (already centred) and y[yo:yo + n].
    # Returns NaN if the y segment is constant (constant x segments are handled by the caller).
    # Accumulating float32 samples in double makes the mean of a constant segment exact,
    # so its sum of squares is exactly 0.0.
    cdef Py_ssize_t i
    cdef double y_mean = 0.0, dy, xy_sum = 0.0, yy_sum = 0.0

    for i in range(n):
        y_mean += y[yo + i]
    y_mean /= n

    for i in range(n):
        dy = y[yo + i] - y_mean
        xy_sum += xc[xo + i]*dy
        yy_sum += dy*dy

    if yy_sum == 0.0: # constant y segment
        return NAN

    return xy_sum/sqrt(xx*yy_sum) # the (n - 1) normalisations cancel out


cdef double _scaled_correlation(
    const double[:] xc,
    const double[:] xx,
    const float[:] y,
    Py_ssize_t yo,          # offset of the y window
    Py_ssize_t s,           # scale/segment size
    Py_ssize_t K,           # number of segments
    bint fisher_transform
) noexcept nogil:
    # Scaled correlation: average of Pearson's r over the K segments of size s.
    cdef Py_ssize_t k
    cdef double r, acc = 0.0

    for k in range(K):
        r = _pearson_correlation(xc, xx[k], y, k*s, yo + k*s, s)
        if r != r: # NaN (constant segment or NaN in input): the average is NaN too
            return NAN
        if fisher_transform:
            acc += _fisher_transform(r)
        else:
            acc += r
    acc /= K

    if fisher_transform:
        return _inverse_fisher_transform(acc)
    return acc


cpdef cross_correlation(
    float[:] corr_coeff_arr,
    float[:] x,
    float[:] y,
    int max_shift_size,
    int scale_size,
    bint fisher_transform
):
    # Classical CC (scale_size <= 0) is computed as SCA with a single segment spanning the whole window (s = T).
    cdef Py_ssize_t n, start, end, T, s, K, k, i, shift
    cdef double mean, d, acc
    cdef bint x_const = False
    cdef double[:] xc
    cdef double[:] xx

    n = min(x.shape[0], y.shape[0])

    # Common interval used for all lags
    ## To have ensure equal correlation window sizes for all shifts
    ## we must take first & last max shift no. of samples as "padding"
    start = max_shift_size
    end = n - max_shift_size
    T = end - start
    s = scale_size if scale_size > 0 else T

    if s < 2 or T < s:
        raise ValueError(f"Invalid window: correlation window size ({T}) must be >= scale/segment size ({s}) >= 2")

    K = T//s

    # x window is the same for every shift: centre its segments & compute their sums of squares only once
    xc = np.empty(K*s, dtype=np.float64)
    xx = np.empty(K, dtype=np.float64)
    with nogil:
        for k in range(K):
            mean = 0.0
            for i in range(s):
                mean += x[start + k*s + i]
            mean /= s
            acc = 0.0
            for i in range(s):
                d = x[start + k*s + i] - mean
                xc[k*s + i] = d
                acc += d*d
            xx[k] = acc
            if acc == 0.0: # constant x segment
                x_const = True
            elif acc != acc: # NaN in input
                x_const = True

    # a constant x segment makes every shift undefined: exit early
    if x_const:
        corr_coeff_arr[:] = NAN
        return

    with nogil:
        for shift in range(-max_shift_size, max_shift_size + 1):
            corr_coeff_arr[shift + max_shift_size] = <float>_scaled_correlation(
                xc, xx, y, start + shift, s, K,
                fisher_transform and K > 1 # a single segment is plain Pearson's r: no need for the Fisher round-trip
            )
