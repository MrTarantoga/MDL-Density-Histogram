# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: binding=False
# cython: cdivision=True

import numpy as np
cimport cython
cimport numpy as cnp
from libc.math cimport log, INFINITY, exp
import operator

cdef const double PI = 3.1415926535897932384626433832795028841971693993751058209749445923078164062

cdef cnp.ndarray as_float64_vector(object values, str parameter_name):
    """Normalize and validate a one-dimensional numeric input.

    Purpose:
        Convert lists or NumPy arrays into an owned, C-contiguous float64 array,
        while rejecting empty, multidimensional, or non-finite inputs.

    Mathematical function:
        This is not a mathematical function. It is an input-adaptation boundary
        for the numerical implementation.

    Paper/implementation divergence:
        It adds no change to the MDL equations. It is needed because Cython
        memoryviews require a dtype and storage layout compatible with double.

    Example:
        as_float64_vector([0.0, 0.5, 1.0], "data") -> float64 array [0.0, 0.5, 1.0].
        as_float64_vector([0.0, inf], "data") -> ValueError.
    """
    cdef cnp.ndarray result

    try:
        result = np.array(values, dtype=np.float64, copy=True, order="C")
    except (TypeError, ValueError) as error:
        raise TypeError("%s must contain numeric values" % parameter_name) from error

    if result.ndim != 1:
        raise ValueError("%s must be a one-dimensional array" % parameter_name)
    if result.size == 0:
        raise ValueError("%s must not be empty" % parameter_name)
    if not np.all(np.isfinite(result)):
        raise ValueError("%s must contain only finite values" % parameter_name)
    return result

cdef double log_fac_by_Ramanujan(const unsigned long long n):
    """Approximate log(n!) for use in parametric-complexity calculation.

    Purpose:
        Return an efficient approximation of the natural logarithm of n factorial
        for n > 1, and log(1) = 0 for n in {0, 1}.

    Mathematical function:
        The approximation used by this implementation is

            log(n!) ~= n*log(n) - n
                       + log(n*(1 + 4*n*(1 + 2*n))) / 6
                       + log(pi) / 2

        This is Ramanujan's logarithmic factorial approximation.
        As a special case, log_fac_by_Ramanujan(n) = 0 for n <= 1.

    Paper/implementation divergence:
        The paper describes factorial-based stochastic complexity. This
        implementation uses the approximation above to avoid exact large
        factorials. It remains a numerical approximation of the paper's factorial
        terms, not an MDL-algorithm recurrence of a different kind.

    Example:
        n = 10 -> approximately log(10!) = 15.104412573075.
        n = 0 -> 0.0.
    """
    cdef double term_1, term_2, term_3, result

    if n <= 1:
        return log(1.0)
    else:
        term_1 = <double>n * log(n) - <double>n
        term_2 = log(<double>n * <double>(1 + 4 * n * (1 + 2 * n))) / 6.0
        term_3 = log(PI) / 2.0
        result = term_1 + term_2 + term_3
        return result

cdef cnp.ndarray quantize_data(object x, double epsilon):
    """Quantize sorted values onto epsilon-spaced lower-bin boundaries.

    Purpose:
        Convert each normalized sample into the lower boundary of the bin
        containing it. The bin boundaries are epsilon apart.

    Mathematical function:
        For a sample value v, one implementation-side bin index is

            floor((v - min(x)) / epsilon),

        and its lower boundary is min(x) + index*epsilon. The original
        implementation constructs epsilon-spaced bins and assigns samples to
        the interval [lower_boundary, upper_boundary). Here, search boundaries
        select those intervals and np.repeat reproduces the original lower-bound
        array.

    Paper/implementation divergence:
        The paper operates on quantized observations; epsilon controls the
        quantization grid. This function changes no MDL formula. It replaces the
        original repeated Boolean-mask and argwhere counting loop with
        np.searchsorted and np.repeat, reducing Python/NumPy work.

    Example:
        x = [0.1, 0.2, 0.9], epsilon = 0.25
        -> [0.1, 0.85] in the existing lower-bound representation
        for the populated bins in that generated grid.
    """
    cdef cnp.ndarray data
    cdef cnp.ndarray bins
    cdef cnp.ndarray sorted_data
    cdef cnp.ndarray lower_counts
    cdef cnp.ndarray upper_counts

    data = as_float64_vector(x, "x")
    if data.shape[0] <= 2:
        raise ValueError("x must contain more than 2 data points")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")

    data_min = <double>np.min(data)
    data_max = <double>np.max(data)
    n_bins = int(np.ceil((data_max - data_min) / epsilon)) + 1
    bins = np.arange(
        data_min, data_max + n_bins * epsilon + 1e-10, epsilon
    )
    sorted_data = np.sort(data)
    lower_counts = np.searchsorted(sorted_data, bins[:-1], side="left")
    upper_counts = np.searchsorted(sorted_data, bins[1:], side="left")
    return np.repeat(bins[:-1], upper_counts - lower_counts)

cdef cnp.ndarray generate_candidate_cut_points(object x, double epsilon):
    """Generate the midpoint candidate cut points used by the MDL DP.

    Purpose:
        Create all possible data-point midpoint boundaries, remove duplicates,
        discard the implicit lower boundary, and return a sorted array.

    Mathematical function:
        For every sorted sample x_i, Equation 22-style candidates are

            c in {x_i - epsilon/2, x_i + epsilon/2}.

        The implicit lower boundary x_min - epsilon/2 is removed. The remaining
        unique candidate values are sorted.

    Paper/implementation divergence:
        The candidate set follows the paper. NumPy's unique and concatenate
        operations replace Python list-building, set conversion, sorting, and
        argwhere deletion. This does not alter candidate values or the MDL
        recurrence.

    Example:
        x = [0.0, 0.5, 1.0], epsilon = 0.2
        -> [-0.1, 0.1, 0.4, 0.6, 0.9, 1.1]
        -> remove -0.1
        -> [0.1, 0.4, 0.6, 0.9, 1.1].
    """
    cdef cnp.ndarray data
    cdef cnp.ndarray candidates

    data = as_float64_vector(x, "x")
    if data.shape[0] <= 2:
        raise ValueError("x must contain more than 2 data points")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")

    data = np.sort(data)
    candidates = np.unique(
        np.concatenate((data - epsilon / 2.0, data + epsilon / 2.0))
    )
    implicit_lower = data[0] - epsilon / 2.0
    candidates = candidates[candidates != implicit_lower]
    return candidates

cdef unsigned long long[:] precompute_n_e(const double [:] data, const double [:] candidates):
    """Precompute cumulative sample counts at every candidate cut point.

    Purpose:
        Return n_e[e] as the number of sorted observations x for which x < c_e.
        The DP uses these counts to determine bin populations.

    Mathematical function:
        n_e = sum_i 1[x_i < c_e].

        For the paper this is the cumulative count n_e of Section 4.

    Paper/implementation divergence:
        Binary search implements the same strict inequality at each candidate.
        The original direct implementation tests every data value:
        O(E*N). With sorted data, this implementation uses lower_bound binary
        search: O(E*log(N)). This is an implementation optimization and does
        not change n_e or the MDL equations.

    Example:
        data = [0.1, 0.2, 0.8, 1.0]
        candidates = [0.2, 0.8]
        -> [1, 2].
        Only 0.1 is below 0.2; 0.1 and 0.2 are below 0.8.
    """
    n_e = np.zeros(len(candidates), dtype=np.uint64)  # Include E+1
    cdef Py_ssize_t i
    cdef double c
    cdef Py_ssize_t data_size = len(data)
    cdef Py_ssize_t low, high, middle

    for i, c in enumerate(candidates):
        low = 0
        high = data_size
        while low < high:
            middle = low + (high - low) // 2
            if data[middle] < c:
                low = middle + 1
            else:
                high = middle
        n_e[i] = <unsigned long long>low
    return n_e

cdef double compute_parametric_complexity(const unsigned long long n, const unsigned long long K):
    """Compute the parametric complexity R(n, K) for sample count n and bins K.

    Purpose:
        Calculate the parametric complexity used in the MDL scoring recurrence.
        For K == 0 the value is defined as 1.0.

    Mathematical function:
        The implementation uses the R(n, h) split recurrence and logistic
        entropy terms, then combines bins through

            R(n, 1) = sum_h2=0^n exp(A(n,h2)),
            R(n, K) = R(n, K-1)
                      + n/(K-1) * R(n, K-2),  K >= 2,

        where

            A(n,h2) = log(n!) - log(h1!) - log(h2!)
                      + (log(h1)-log(n))*h1
                      + (log(h2)-log(n))*h2,
            h1 = n-h2,

        with zero-count entropy terms set to zero.

    Paper/implementation divergence:
        The recurrence follows the paper's structure. This implementation
        replaces exact factorial evaluation with Ramanujan's logarithmic
        approximation and caches repeated (n, K) calls outside this function.
        This may introduce floating-point approximation differences but does
        not alter the recurrence or dynamic-programming formulation.

    Example:
        n = 3, K = 0 -> 1.0.
        n = 3, K = 1 -> sum over all 4 two-way splits h1+h2=n.
        n = 3, K = 2 -> R(3,1) + 3*R(3,0).
    """
    cdef double complexity_prev_prev = 1.0
    cdef double complexity_current = 0.0
    cdef double complexity_prev = 0.0
    cdef unsigned long long right_split_count, left_split_count, model_bin_count
    cdef double factorial_term, entropy_left_term, entropy_right_term
    cdef double log_n = log(n)
    
    if K == 0:
        return 1.0

    if K >= 1:
        # Precompute log(n) once for all split iterations.
        for right_split_count in range(n + 1):
            left_split_count = n - right_split_count
            factorial_term = log_fac_by_Ramanujan(n) - (
                log_fac_by_Ramanujan(left_split_count)
                + log_fac_by_Ramanujan(right_split_count)
            )
            
            if left_split_count != 0:
                entropy_left_term = (
                    log(<double>left_split_count) - log_n
                ) * <double>left_split_count
            else:
                entropy_left_term = 0.0
                
            if right_split_count != 0:
                entropy_right_term = (
                    log(<double>right_split_count) - log_n
                ) * <double>right_split_count
            else:
                entropy_right_term = 0.0
                
            complexity_current += exp(
                factorial_term + entropy_left_term + entropy_right_term
            )
        
    if K >= 2:
        complexity_prev = complexity_current
        for model_bin_count in range(2, K + 1):
            complexity_current = (
                complexity_prev
                + (<double>n / <double>(model_bin_count - 1))
                * complexity_prev_prev
            )
            complexity_prev_prev = complexity_prev
            complexity_prev = complexity_current

    return complexity_current

cdef double dp_initial_score(const unsigned long long [:] n_e,
                         const unsigned long long n, 
                         const double [:] candidates, 
                         const unsigned long long e, 
                         const double data_min,
                         const double epsilon):
    """Calculate the K=0 initialization score for one candidate position.

    Purpose:
        Return the initial MDL score for a first/zeroth bin ending at candidate e.

    Mathematical function:
        When n_e[e] > 0,

            score = -n_e * (
                        log(epsilon*n_e)
                        - log((c_e-(x_min-epsilon/2))*n)
                    ).

        When n_e[e] == 0, the score is 0.0.

    Paper/implementation divergence:
        This implements the histogram DP initialization used by the package.
        The function reads data_min once per call context from the public routine
        rather than recomputing np.min for every candidate. This is an
        optimization only.

    Example:
        n = 100, n_e[0] = 25, epsilon = 0.1,
        candidate = 1.0, data_min = 0.0
        -> -25*(log(2.5)-log((1.05)*100)).
    """
    cdef double count_term, boundary_term, initial_score, candidate_cut_point
    cdef unsigned long long n_e_val = <unsigned long long>n_e[e]

    if n_e_val != 0:
        candidate_cut_point = <double>candidates[e]
        
        count_term = log(epsilon * <double>n_e_val)
        boundary_term = log(
            (candidate_cut_point - (data_min - epsilon / 2.0))
            * <double>n
        )
        initial_score = -<double>n_e_val * (count_term - boundary_term)
        return initial_score
    else:
        return 0.0

cdef tuple dp_dynamic_step(const unsigned long long [:] n_e,
                   const unsigned long long n, 
                   const double [:] candidates, 
                   const unsigned long long K, 
                   const unsigned long long E, 
                   const unsigned long long e, 
                   const double epsilon, 
                   double[:, :] dp_score_table,
                   dict[tuple[unsigned long long, unsigned long long], double] complexity_cache):
    """Evaluate the best predecessor cut point for one DP table cell.

    Purpose:
        For K bins ending at candidate e, consider every valid predecessor cut
        point e_prime and return (e_prime, minimum_score).

    Mathematical function:
        For n_k = n_e[e] - n_e[e_prime] and bin_width = c_e-c_e_prime,
        the bin term is:

            term1 = n_k*(log(epsilon*n_k)-log(bin_width*n)), n_k > 0,
            term1 = 0,                                    n_k == 0.

        The cell score is:

            score(e_prime) =
                DP[K-1,e_prime]
                - term1
                + log(R(n_e[e],K)/R(n_e[e_prime],K-1))
                + log((E-K+4)/K).

        This function returns argmin_e_prime score(e_prime).

    Paper/implementation divergence:
        The recurrence is from the package's MDL histogram DP. The function
        caches R(n,K) values in complexity_cache. It also replaces an assertion
        with an explicit RuntimeError for unreachable predecessor cells.
        These changes improve performance and validation but do not alter the
        recurrence.

    Example:
        If E = 10 and K = 2, candidate e = 5, valid predecessors range from
        e_prime = 1 through 4. The function computes four scores and returns
        the predecessor and score with the smallest value.
    """
    cdef double e_prime_best_score = INFINITY
    cdef double best_score = INFINITY
    cdef unsigned long long e_prime
    cdef unsigned long long n_k
    cdef double bin_width
    cdef double bin_count_term, complexity_ratio_term, model_count_term, score
    cdef double current_complexity, previous_complexity

    for e_prime in range(K-1, e):
        n_k = n_e[e] - n_e[e_prime]
        bin_width = candidates[e] - candidates[e_prime]

        if n_k != 0:
            bin_count_term = <double>n_k * (
                log(epsilon * <double>n_k)
                - log(bin_width * <double>n)
            )
        else:
            bin_count_term = 0.0

        if (n_e[e], K) in complexity_cache:
            current_complexity = complexity_cache[n_e[e], K]
        else:
            current_complexity = compute_parametric_complexity(n_e[e], K)
            complexity_cache[n_e[e], K] = current_complexity

        if (n_e[e_prime], K-1) in complexity_cache:
            previous_complexity = complexity_cache[n_e[e_prime], K-1]
        else:
            previous_complexity = compute_parametric_complexity(n_e[e_prime], K - 1)
            complexity_cache[n_e[e_prime], K-1] = previous_complexity

        complexity_ratio_term = log(current_complexity / previous_complexity)
        model_count_term = log(<double>(E - K + 4) / <double>K)

        if dp_score_table[K-1, e_prime] == INFINITY:
            raise RuntimeError(
                "dynamic-programming table contains an unreachable previous score"
            )

        score = (
            dp_score_table[K-1, e_prime]
            - bin_count_term
            + complexity_ratio_term
            + model_count_term
        )
        if score < best_score:
            e_prime_best_score = <double>e_prime
            best_score = score

    return (e_prime_best_score, best_score)



def mdl_optimal_histogram(object data,
                          double epsilon=0.1,
                          object K_max=10):
    """Find variable-width MDL-optimal histogram cut points and K scores.

    Purpose:
        Validate and normalize data, quantize it, generate candidate cut points,
        run the dynamic program over bin counts, backtrack the best histogram,
        and return cut points plus the score for every tested bin count.

    Mathematical function:
        The returned cut points solve the MDL histogram model-selection dynamic
        program described by Kontkanen and Myllymaki. For candidate positions
        e and bin count K, the package computes:

            DP[0,e] = initialization score,
            DP[K,e] = min_{e'<e} (
                DP[K-1,e']
                - n_k(log(epsilon*n_k)-log((c_e-c_e')*n))
                + log(R(n_e[e],K)/R(n_e[e'],K-1))
                + log((E-K+4)/K)
            ),

        where n_k is the sample count in the candidate interval. The selected
        bin count minimizes DP[K,E], and backtracking reconstructs cut points.

    Paper/implementation divergence:
        The recurrence follows the paper. The implementation normalizes inputs
        to float64, uses NumPy search/count operations and binary search for
        cumulative counts, caches parametric complexity, and replaces Python
        assertions with explicit public exceptions. None of these changes alter
        the MDL recurrence or candidate set.

    Example:
        import numpy as np
        data = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
        cut_points, k_scores = mdl_optimal_histogram(
            data, epsilon=0.1, K_max=5
        )
        # cut_points is a sorted float64 cut-point array.
        # k_scores[k] is the score of a histogram with K bins.
    """
    cdef cnp.ndarray data_array
    cdef const double[:] data_view
    cdef double[:] k_scores
    cdef unsigned long long n
    cdef unsigned long long bin_count, candidate_index
    cdef unsigned long long best_bin_count, backtrack_index
    cdef double[:] candidates
    cdef unsigned long long[:] n_e
    cdef unsigned long long E
    cdef double[:, :] dp_score_table
    cdef int[:, :] dp_cut_point_table
    cdef double best_score
    cdef double data_min
    cdef unsigned long long k_max_value
    cdef list optimal_cut_points

    data_array = as_float64_vector(data, "data")
    n = <unsigned long long>data_array.shape[0]
    if n <= 2:
        raise ValueError("data must contain more than 2 data points")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if isinstance(K_max, bool):
        raise TypeError("K_max must be an integer")
    try:
        k_max_value = operator.index(K_max)
    except (TypeError, OverflowError) as error:
        raise TypeError("K_max must be an integer") from error
    if k_max_value < 2:
        raise ValueError("K_max must be at least 2")

    # Step 0: Create lookup dictionary for parametric compute_parametric_complexity
    cdef dict[tuple[unsigned long long, unsigned long long], double] cpc_cache = {}

    # Step 1: Quantize data
    data_array = np.ascontiguousarray(quantize_data(data_array, epsilon), dtype=np.float64)
    data_array = np.sort(data_array)
    data_view = data_array
    data_min = <double>np.min(data_view)

    # Step 3: Generate candidate cut points
    candidates = generate_candidate_cut_points(data_array, epsilon)
    E = candidates.shape[0] - 1  # Exclude implicit outer boundary

    # Step 4: Precompute n_e
    n_e = precompute_n_e(data_view, candidates)

    # Step 5: Initialize DP tables
    dp_score_table = np.full((k_max_value + 1, E + 1), INFINITY, dtype=np.float64)
    dp_cut_point_table = np.full((k_max_value + 1, E + 1), -1, dtype=np.int32)

    # Initialize DP table for K=0
    for candidate_index in range(E + 1):
        dp_score_table[0, candidate_index] = dp_initial_score(
            n_e, n, candidates, candidate_index, data_min, epsilon
        )

    # Fill DP table for K >= 1
    for bin_count in range(1, k_max_value + 1):
        for candidate_index in range(bin_count, E + 1):
            dp_cut_point_table[bin_count, candidate_index], dp_score_table[
                bin_count, candidate_index
            ] = dp_dynamic_step(
                n_e,
                n,
                candidates,
                bin_count,
                E,
                candidate_index,
                epsilon,
                dp_score_table,
                cpc_cache,
            )

    # Find best K
    best_bin_count = 0
    k_scores = dp_score_table[:, E]

    best_score = dp_score_table[0, E]
    for bin_count in range(1, k_max_value + 1):
        if dp_score_table[bin_count, E] < best_score:
            best_score = dp_score_table[bin_count, E]
            best_bin_count = bin_count

    # Backtrack to find optimal cut points
    optimal_cut_points = [candidates[E]]
    backtrack_index = E
    for bin_count in range(best_bin_count - 1, 0, -1):
        backtrack_index = dp_cut_point_table[bin_count, backtrack_index]
        optimal_cut_points.append(candidates[backtrack_index])

    # Add min and sort
    optimal_cut_points.append(np.min(data_array))
    optimal_cut_points.sort()

    return (
        np.array(optimal_cut_points, dtype=np.float64),
        np.array(k_scores, dtype=np.float64),
    )
