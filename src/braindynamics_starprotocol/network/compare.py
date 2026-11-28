import numpy as np
from cliffs_delta import cliffs_delta

def _safe_cliffs_delta(a:np.ndarray, b:np.ndarray)->float:
	"""Cliff's delta of two samples, or NaN if either sample is empty."""
	if a.size == 0 or b.size == 0:
		return np.nan
	d, _ = cliffs_delta(a, b)
	return d

def _check_rows(A:np.ndarray, B:np.ndarray)->tuple:
	"""Returns (number of rows, True if either array has no samples).
	An array with no samples (e.g. loaded from an empty filelist, shape (0, 0)) is allowed to have a different number of rows."""
	if A.size == 0 or B.size == 0:
		return max(A.shape[0], B.shape[0]), True
	if A.shape[0] != B.shape[0]:
		raise ValueError(f"Uneven number of rows in the input arrays: {A.shape[0]} != {B.shape[0]}")
	return A.shape[0], False

def compare_ews_Cliffs_delta(A:np.ndarray, B:np.ndarray, split_by:float|None=0)->tuple|np.ndarray:
	"""Function that computes Cliff's delta metric for two sets of edge weights (EWD samples), for each edge.
	Because the EWD is a bimodal distribution, by the samples are split around 0 and the metric is computed separately for the lower (negative) and upper (positive) parts of the distribution.

	Args:
		A (np.ndarray): First array of edge weights with shape: <number of edges>, <number of trials>
		B (np.ndarray): Second array of edge weights with shape: <number of edges>, <number of trials>
		split_by (float|None, optional): value around which the samples are split. None -> no split, a single delta per edge. Defaults to 0.

	Raises:
		ValueError: Length of the first dimension (number of edges) don't match in the two arrays.

	Returns:
		tuple : a tuple (deltas_n, deltas_p) of two arrays holding Cliff's delta of the lower (negative) and upper (positive) parts, for each edge.
			Entries are NaN where a part is empty in either array (all NaN if either array has no trials).
			If split_by is None, a single array of deltas (one per edge) is returned instead.
	"""
	edge_nr, any_empty = _check_rows(A, B)

	if split_by is None:
		return compare_nds_Cliffs_delta(A, B)
	if any_empty:
		return np.full(edge_nr, np.nan), np.full(edge_nr, np.nan)

    # Cliff's delta values for the lower (negative) and upper (positive) parts of the bimodal EWD
	deltas_n = []
	deltas_p = []

	for i in range(edge_nr):
		deltas_n += [_safe_cliffs_delta(A[i][A[i] < split_by], B[i][B[i] < split_by])]
		deltas_p += [_safe_cliffs_delta(A[i][A[i] >= split_by], B[i][B[i] >= split_by])]

	return np.asarray(deltas_n), np.asarray(deltas_p)

def compare_nds_Cliffs_delta(A:np.ndarray, B:np.ndarray)->np.ndarray:
	"""Function that computes Cliff's delta metric for two sets of node distances (NDD values).

	Args:
		A (np.ndarray): First array of node distances with shape: <number of nodes>, (<number of nodes> - 1)*<total number of trials 1>.
		B (np.ndarray): Second array of node distances with shape: <number of nodes>, (<number of nodes> - 1)*<total number of trials 2>.

	Raises:
		ValueError: Length of first dimension (number of nodes) don't match in the two arrays.

	Returns:
		np.ndarray: Array representing Cliff's delta metric for each node (NaN where a node's sample is empty in either array).
	"""
	node_nr, any_empty = _check_rows(A, B)
	if any_empty:
		return np.full(node_nr, np.nan)

	return np.asarray([_safe_cliffs_delta(A[i], B[i]) for i in range(node_nr)])

def compare_news_Cliffs_delta(A:np.ndarray, B:np.ndarray, split_by:float|None=0)->tuple|np.ndarray:
	"""Function that computes Cliff's delta metric for two sets of node edge weights (N-EWD values), for each node.
	Because the N-EWD is a bimodal distribution, by the samples are split around 0 and the metric is computed separately for the lower (negative) and upper (positive) parts of the distribution.
	Same computation as `compare_ews_Cliffs_delta`, applied per node.

	Args:
		A (np.ndarray): First array of node edge weights with shape: <number of nodes>, (<number of nodes> - 1)*<total number of trials 1>.
		B (np.ndarray): Second array of node edge weights with shape: <number of nodes>, (<number of nodes> - 1)*<total number of trials 2>.
		
	Raises:
		ValueError: Length of first dimension (number of nodes) don't match in the two arrays.

	Returns:
		tuple: a tuple (deltas_n, deltas_p) of two arrays holding Cliff's delta of the lower (negative) and upper (positive) parts, for each node.
		Entries are NaN where a part is empty in either array.
	"""
	return compare_ews_Cliffs_delta(A, B, split_by=split_by)
