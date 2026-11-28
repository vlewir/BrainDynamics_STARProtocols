import warnings
import numpy as np
from scipy.stats import pearsonr
try:
    from .sca_cy import cross_correlation
except ModuleNotFoundError:
    cross_correlation = None # cython extension not compiled: only the python implementation is available
import matplotlib.pyplot as plt
from scipy.interpolate import Akima1DInterpolator
from scipy.optimize import minimize_scalar

def _fisher_transform(r:float, norm_factor:float=1.12)->float:
    return 0.5*np.log((1 + r/norm_factor)/(1 - r/norm_factor))

def _inverse_fisher_transform(z:float, norm_factor:float=1.12)->float:
    return norm_factor*(np.exp(2*z) - 1)/(np.exp(2*z) + 1)

def _pearson_correlation(x:np.ndarray, y:np.ndarray)->float:
    return pearsonr(x, y)[0]

class CrossCorrelogram():
    """ 
    Cross-correlogram object, can be either classical Pearson, or SCA.

    Attributes: 
        max_shift_size (int):  Maximum shift (time lag) of time series for which correlation will be computed.
        scale_size (int, optional): Scale size parameter of SCA (length of the average short term window of correlation). Defaults to None. 
        corr_coeff_arr (np.ndarray): Array of correlogram values (correlation coefficients) for each shift (time lag).
        _interpolator: Interpolator object used to smoothen correlogram.
        _maxabs_shift (int): Shift (time lag) value of the correlogram's MaxAbs (absolute peak).
        _maxabs_value (float): Correlogram value of MaxAbs (absolute peak).
        _maxabs_is_min (bool): Whether or not MaxAbs (absolute peak) is a minimum or maximum of the correlogram.
    """
    def __init__(self, max_shift_size:int, scale_size:int=None):
        self.max_shift_size = max_shift_size # size of maximal shift of cross-correlation
        self.scale_size = scale_size # scale parameter of SCA (if None, classical CC will be computed)
        self.corr_coeff_arr = np.zeros(2*max_shift_size + 1, dtype=np.float32) # array storing values of the correlogram
        self._interpolator = None # interpolator object
        self._maxabs_shift, self._maxabs_value = -max_shift_size-1, -max_shift_size-1 # maxabs shift & value
        self._maxabs_is_min = None # whether or not maxabs is a minimum or a maximum of the correlogram

    def clear(self)->None:
        """
        Clear the correlogram object.
        """
        self.corr_coeff_arr = np.zeros(2*self.max_shift_size + 1, dtype=np.float32)
        self._interpolator = None
        self._maxabs_shift, self._maxabs_value = -self.max_shift_size-1, -self.max_shift_size-1
        self._maxabs_is_min = None

    def _scaled_correlation(self, x:np.ndarray, y:np.ndarray, use_fisher:bool=False)->float:
        """
        Python implementation of scaled correlation analysis (SCA) between two array of samples. For reference, see Nikolic et al. "Scaled correlation analysis: a better way to compute a cross-correlogram" (2012).
        The scale/segment size is `self.scale_size`; if it is None, classical Pearson correlation is computed (SCA with a single segment spanning the window, K = 1).

        Args:
            x (np.ndarray): First array of samples
            y (np.ndarray): Second array
            use_fisher (bool, optional): Whether or not use Fisher transformation during SCA. Defaults to False.

        Returns:
            float: scaled correlation value
        """

        T = len(x) # window size
        s = self.scale_size if self.scale_size is not None else T # classical CC = single segment
        K = T//s # number of scale segments that fit into window

        # segments as rows of a (K, s) matrix (samples beyond K*s are not used), in double precision
        X = x[:K*s].reshape(K, s).astype(np.float64)
        Y = y[:K*s].reshape(K, s).astype(np.float64)
        # Pearson's r of every segment at once
        Xc = X - X.mean(axis=1, keepdims=True)
        Yc = Y - Y.mean(axis=1, keepdims=True)
        xx = np.einsum('ks,ks->k', Xc, Xc)
        yy = np.einsum('ks,ks->k', Yc, Yc)
        if (xx == 0).any() or (yy == 0).any(): # constant segment: Pearson's r is undefined
            return np.nan
        r = np.einsum('ks,ks->k', Xc, Yc)/np.sqrt(xx*yy)

        if K == 1: # single segment: plain Pearson's r (no need for the Fisher round-trip)
            return r[0]
        if not use_fisher:
            return r.mean() # scaled correlation
        return _inverse_fisher_transform(_fisher_transform(r).mean()) # average in Fisher z space
    
    def _compute_py(self, x:np.ndarray, y:np.ndarray, use_fisher:bool=True)->None:
        """
        Compute CC using pure python implementation (slow).

        Args:
            x (np.ndarray): first array of data points
            y (np.ndarray): second array of data points
            use_fisher (bool, optional): Whether or not use Fisher transformation during SCA. Defaults to True.
        """
        self.corr_coeff_arr = np.zeros(2*self.max_shift_size + 1, dtype=float)

        n_x = len(x)
        n_y = len(y)

        # Common interval
        ## To have ensure equal correlation window sizes for all shifts
        ## we must take first & last max shift no. of samples as "padding"
        start = self.max_shift_size
        end = min(n_x, n_y) - self.max_shift_size

        # shifting y relative to x (classical CC is SCA with a single segment, handled in _scaled_correlation)
        for shift in range(-self.max_shift_size, self.max_shift_size + 1):
            self.corr_coeff_arr[shift + self.max_shift_size] = self._scaled_correlation(
                x[start:end],
                y[start + shift:end + shift],
                use_fisher=use_fisher
            )
    
    def _compute_cy(self, x:np.ndarray, y:np.ndarray, use_fisher:bool=True)->None:
        """
        Compute CC using cython implementation (recommended).

        Args:
            x (np.ndarray): first array of data points
            y (np.ndarray): second array of data points
            use_fisher (bool, optional): Whether or not use Fisher transformation during SCA. Defaults to True.
        """
        self.corr_coeff_arr = np.zeros(2*self.max_shift_size + 1, dtype=np.float32)
        if self.scale_size is not None:
            cross_correlation(self.corr_coeff_arr, x, y, self.max_shift_size, self.scale_size, use_fisher)
        else:
            cross_correlation(self.corr_coeff_arr, x, y, self.max_shift_size, -1, use_fisher)

    def compute(self, x:np.ndarray, y:np.ndarray, use_fisher:bool=True, cc_method:str="C")->None:
        """
        Compute CC using one of the implementations (cython or python).

        Args:
            x (np.ndarray): first array of data points
            y (np.ndarray): second array of data points
            use_fisher (bool, optional): Whether or not use Fisher transformation during SCA. Defaults to True.
            cc_method (str, optional): Which implementation to use for the computation. Defaults to "C".

        If a correlation segment (scale segment for SCA, the whole correlation window for classical CC) is constant,
        Pearson's r is undefined there and the correlogram is NaN at the affected shifts (at all shifts if the segment is in `x`),
        which is reported with a RuntimeWarning.

        Raises:
            ValueError: Input arrays are of uneven length
            ValueError: Correlation window (input length - 2*max_shift_size) is shorter than 2 samples, or than the scale size during SCA
            ValueError: Scale size is less than 2 during SCA
            ValueError: Wrong implementation method is given
        """

        if len(x) != len(y):
            raise ValueError(f"Dimension mismatch between x ({len(x)}) and y ({len(y)})")

        # correlation window: first & last max_shift_size samples are padding, so the window size is the same at every shift
        T = len(x) - 2*self.max_shift_size
        if T < 2:
            raise ValueError(f"Length of correlation window ({len(x)} - 2*{self.max_shift_size} = {T}) must be at least 2 samples")
        if self.scale_size is not None:
            if self.scale_size < 2:
                raise ValueError(f"SCA: Scale/segment size ({self.scale_size}) must be at least 2 samples")
            if T < self.scale_size:
                raise ValueError(f"SCA: Length of correlation window ({len(x)} - 2*{self.max_shift_size} = {T}) must be greater or equal than the scale/segment size ({self.scale_size})")

        self.clear() # drop results (maxabs, interpolator) of any previous computation

        x = x.astype(np.float32) # cython code expects float32
        y = y.astype(np.float32)
        if cc_method == "C" and cross_correlation is None:
            warnings.warn("Cython extension (sca_cy) is not compiled, falling back to the python implementation (cc_method='py'), which is ~3-4x slower. Build it e.g. with `pip install -e .`", RuntimeWarning, stacklevel=2)
            cc_method = "py"
        if cc_method == "C":
            self._compute_cy(x, y, use_fisher=use_fisher)
        elif cc_method == "py":
            self._compute_py(x, y, use_fisher=use_fisher)
        else:
            raise ValueError("Only two options are supported for `cc_method` parameter: 'py' for pure python implementation, 'C' for cython (recommended)")

        nan_count = np.isnan(self.corr_coeff_arr).sum()
        if nan_count > 0:
            warnings.warn(f"Correlogram is NaN at {nan_count} of {len(self.corr_coeff_arr)} shifts: constant correlation segment(s) in x and/or y (Pearson's r is undefined), or NaN in the input.", RuntimeWarning, stacklevel=2)

    def _find_extremas(self)->np.ndarray:
        """
        Find extremas (peaks) of the correlogram. Flat peaks (plateaus of equal values) are marked at their middle point.

        Returns:
            np.ndarray: array of booleans representing whether the given point of the correlogram is an extrema or not
        """
        extremas = np.full(len(self.corr_coeff_arr), False, dtype=bool)
        diffs = np.diff(self.corr_coeff_arr)
        steps = np.flatnonzero(diffs != 0) # non-flat steps (flat steps of plateaus are skipped)
        turns = diffs[steps[:-1]]*diffs[steps[1:]] < 0 # slope changes sign between consecutive non-flat steps
        # points between such steps a & b (a + 1, ..., b) are equal: mark the middle one (a + 1 if there is no plateau)
        a, b = steps[:-1][turns], steps[1:][turns]
        extremas[(a + 1 + b)//2] = True
        return extremas

    def _set_interpolator(self, shifts:np.ndarray, values:np.ndarray):
        """
        Wrapper function for the interpolator object.

        Args:
            shifts (np.ndarray): Time shifts (x axis of the correlogram)
            values (np.ndarray): Correlation values (y axis of the correlogram)
        """
        self._interpolator = Akima1DInterpolator(shifts, values)

    def _interpolate(self, shift:float):
        if self._interpolator is None:
            raise ValueError('Akima interpolator object not set')
        return self._interpolator(shift)

    def get_maxabs(self)->tuple:
        """
        Function that determines & saves MaxAbs (absolute peak) of the interpolated correlogram.

        Raises:
            ValueError: Correlogram is not computed.

        Returns:
            tuple: MaxAbs shift, correlation value
        """
        if (self.corr_coeff_arr == 0.0).all():
            raise ValueError("Correlogram not computed.")

        if np.isnan(self.corr_coeff_arr).any(): # e.g. constant segments during computation
            warnings.warn("Correlogram contains NaN values, MaxAbs is undefined: returning (nan, nan).", RuntimeWarning, stacklevel=2)
            self._maxabs_shift, self._maxabs_value = np.nan, np.nan
            return self._maxabs_shift, self._maxabs_value

        if self.max_shift_size == 0: # if no shift was specified, return the only value as MaxAbs
            self._maxabs_shift = 0
            self._maxabs_value = self.corr_coeff_arr[0]
            return self._maxabs_shift, self._maxabs_value

        # finding maxabs on correlogram
        is_extrema = self._find_extremas()

        # check if no peaks were detected on correlogram
        if (is_extrema == False).all():
            maxabs_idx = np.argmax(np.abs(self.corr_coeff_arr)) # in that case, maxabs will be its maximal absolute value (either first or last point, because it's monotonic)
            self._maxabs_shift = maxabs_idx - self.max_shift_size
            self._maxabs_value = self.corr_coeff_arr[maxabs_idx]
            print(f'\tNOTE: No peaks found on the correlogram (it is monotonic function). Returning the maximal absolute value of the correlogram ({self._maxabs_value}) located at the maximal shift ({self._maxabs_shift}).')
            return self._maxabs_shift, self._maxabs_value

        argmax_idx = np.argmax(np.abs(self.corr_coeff_arr[is_extrema]))
        maxabs_idx = np.where(is_extrema == 1)[0][argmax_idx] # index of extrema with max abs in the correlogram
        # nearest neighbours with a different value (further than +-1 if the peak is a plateau)
        left, right = maxabs_idx - 1, maxabs_idx + 1
        while self.corr_coeff_arr[left] == self.corr_coeff_arr[maxabs_idx]:
            left -= 1
        while self.corr_coeff_arr[right] == self.corr_coeff_arr[maxabs_idx]:
            right += 1
        # preparing data for interpolation
        shifts = np.arange(-self.max_shift_size, self.max_shift_size + 1, 1)
        values = self.corr_coeff_arr
        self._maxabs_is_min = bool(self.corr_coeff_arr[maxabs_idx] < self.corr_coeff_arr[left])
        sign = 1 if self._maxabs_is_min else -1 # if extrema is maxima, flip the function & find the minima
        # interpolate & find minimum near the detected peak (maxabs)
        self._set_interpolator(shifts, sign*values)
        res = minimize_scalar(self._interpolate, bounds=(shifts[left], shifts[right]), method='bounded')

        self._maxabs_shift = res.x
        self._maxabs_value = sign*res.fun # flipping back to get maxima value

        return self._maxabs_shift, self._maxabs_value
   
    def plot(self, show_interp:bool=False, show_maxabs:bool=False, interp_shift_res:float=0.1):
        """
        Plot correlogram.

        Args:
            show_interp (bool, optional): Show interpolated version. Defaults to False.
            show_maxabs (bool, optional): Show maxabs on the plot. Defaults to False.
            interp_shift_res (float, optional): Resolution of the interpolated correlogram. Defaults to 0.1.

        Raises:
            Warning: MaxAbs was not determined.
        """
        shifts = np.arange(-self.max_shift_size, self.max_shift_size + 1, 1)
        plt.scatter(shifts, self.corr_coeff_arr, color="tab:blue", label="CC")
        plt.plot(shifts, np.abs(self.corr_coeff_arr), color="tab:orange", alpha=0.6, label="Abs(CC)")
        if show_interp:
            if self.max_shift_size == 0:
                warnings.warn("Cannot interpolate a correlogram with a single point (max_shift_size = 0); skipping SmoothCC.", RuntimeWarning, stacklevel=2)
            else:
                # own interpolator on the correlogram: independent of get_maxabs() (works for monotonic correlograms too)
                hires_shifts = np.linspace(-self.max_shift_size, self.max_shift_size, int(round(2*self.max_shift_size/interp_shift_res)) + 1)
                plt.plot(hires_shifts, Akima1DInterpolator(shifts, self.corr_coeff_arr)(hires_shifts), color="tab:blue", label="SmoothCC")
        if show_maxabs:
            if self._maxabs_shift == -self.max_shift_size-1 or self._maxabs_value == -self.max_shift_size-1:
                raise Warning("Cannot plot maxabs, as it wasn't computed. Calculate it with CrossCorrelogram.get_maxabs() method")
            plt.scatter([self._maxabs_shift], [self._maxabs_value], color="tab:red", alpha=0.6, s=100, label="MaxAbsVal")
        plt.xlabel("shifts [S.U.]")
        plt.grid()
        plt.legend()
