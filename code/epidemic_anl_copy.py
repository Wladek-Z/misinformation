import numpy as np
import os
import argparse
from contextlib import redirect_stdout
from numba import njit
import pandas as pd

R_cutoff = 12
S3_cutoff = 6
EPIDEMIC_K = 100
EPIDEMICS_DIR = f'epidemics/k{EPIDEMIC_K}'

@njit
def jackknife(R):
    """
    Compute the standard error via the jackknife method.
    
    Parameters
    ----------
    R: ndarray
        array of final fractions of rumour stiflers
    
    Returns
    -------
    float
        jackknife standard error of R
    """
    n = len(R)
    if n < 2:
        return np.nan

    R_jack = np.empty(n - 1)
    R_var_jack = np.empty(n)

    for i in range(n):
        for j in range(n - 1):
            if j < i:
                R_jack[j] = R[j]
            else:
                R_jack[j] = R[j+1]

        R_var_jack[i] = get_R_variability(R_jack)

    mean_R_var_jack = np.mean(R_var_jack)
    return np.sqrt((n - 1) / n * np.sum(
        (R_var_jack - mean_R_var_jack) ** 2
    ))

@njit
def get_R_variability(R):
    """
    Calculate the variability of R (or S3) as the square root of the variance divided by the mean.

    Parameters
    ----------
    R: ndarray
        array of R values
    
    Returns
    -------
    float
        variability of R, or NaN if there are fewer than two samples or if the mean is zero
    """
    if len(R) < 2:
        return np.nan
    mean_R = np.mean(R)
    if mean_R == 0:
        return np.nan
    return np.sqrt(np.mean(R**2) - mean_R**2) / mean_R

def read_data(model, N, stage, nS, nD, p, q=None, K=None, instance=0, jnstance=0, initcon=None):
    """
    Read in the simulation results for a given network and simulation instance.
    
    Parameters
    ----------
    model: str
        network model used in the simulation
    N: int
        network size
    stage: int
        stage of the rumour life-cycle
    nS: int
        number of initial spreaders
    nD: int
        number of initial debunkers
    p: float
        first parameter for the network model
    q: float, optional
        second parameter for the network model
    K: int, optional
        number of groups for the DCSB model
    instance: int, default=0
        instance of the network used in the simulation
    jnstance: int, default=0
        instance of the simulation used in the simulation
    initcon: str, optional
        initial condition for running specific types of simulation
    
    Returns
    -------
    state_data: ndarray
        number of nodes in each state over time
    """
    # resolve filepath to the simulation results
    if model == 'ER' or model == 'BA' or model == 'REG':
        if initcon is not None:
            f = f'{EPIDEMICS_DIR}/data/{model}/{initcon}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
        else:
            f = f'{EPIDEMICS_DIR}/data/{model}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
    elif model == 'SWSF':
        if initcon is not None:
            f = f'{EPIDEMICS_DIR}/data/{model}/{initcon}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
        else:
            f = f'{EPIDEMICS_DIR}/data/{model}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
    elif model == 'DCSB':
        if initcon is not None:
            f = f'{EPIDEMICS_DIR}/data/{model}/{initcon}/{instance}/{jnstance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
        else:
            f = f'{EPIDEMICS_DIR}/data/{model}/{instance}/{jnstance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'

    # load state numbers
    with np.load(f, allow_pickle=False) as data:
        # return nan for simulations that did not run successfully
        state_data = np.asarray(data['state_nums'])
        if state_data.ndim == 0 and np.isnan(state_data.item()):
            return np.nan
        state_nums = np.asarray(state_data, dtype=float).copy()

    return state_nums


def _is_missing_state_data(state_nums):
    return np.isscalar(state_nums) and np.isnan(state_nums)

def inverse_crossover_time_S4(state_nums):
    """
    Return the inverse time at which S4 overtakes S1.

    Parameters
    ----------
    state_nums: ndarray
        number of nodes in each state over time
    
    Returns
    -------
    float
        inverse time at which S_4 overtakes S_1, or 0 if it never does
    """
    crossing_times = np.flatnonzero(state_nums[:, 3] > state_nums[:, 0])
    if crossing_times.size == 0:
        return 0.0

    crossover_time = crossing_times[0]
    return 1.0 / crossover_time if crossover_time != 0 else 0.0

def inverse_crossover_time_S5(state_nums):
    """
    Return the inverse time at which S5 overtakes S4.

    Parameters
    ----------
    state_nums: ndarray
        number of nodes in each state over time

    Returns
    -------
    float
        inverse time at which S_5 overtakes S_4, or 0 if it never does
    """
    crossing_times = np.flatnonzero(state_nums[:, 4] > state_nums[:, 3])
    if crossing_times.size == 0:
        return 0.0

    crossover_time = crossing_times[0]
    return 1.0 / crossover_time if crossover_time != 0 else 0.0

def calculate_all_metrics(state_nums):
    """
    Calculate all metrics of interest from the state numbers.

    Parameters
    ----------
    state_nums: ndarray
        number of nodes in each state over time
    
    Returns
    -------
    dict
        dictionary containing all metrics of interest
    """
    network_size = np.sum(state_nums[0])
    if network_size <= 0:
        raise ValueError("The initial state counts must have a positive sum.")

    metrics = {
        "R": state_nums[-1, 3],
        "max_S2": np.max(state_nums[:, 1]),
        "max_S3": np.max(state_nums[:, 2]),
        "t_ext": len(state_nums),
        "t_peak_S2": np.argmax(state_nums[:, 1]),
        "t_peak_S3": np.argmax(state_nums[:, 2]),
        "inv_tc_S4": inverse_crossover_time_S4(state_nums),
        "inv_tc_S5": inverse_crossover_time_S5(state_nums),
        "max_dS4": np.max(np.abs(np.diff(state_nums[:, 3]))),
        "max_dS1": np.max(np.abs(np.diff(state_nums[:, 0]))),
        "max_dS5": np.max(np.abs(np.diff(state_nums[:, 4])))
    }
    return metrics

def randomspreader_variability(model, N, stage, nS, nD, p, q=None, K=None, instance=0, jnstances=1, i_rs=0, j_rs=1, output_file='randomspreader_variability.txt'):
    """
    Compare the variability in results across instances of the simulation for fixed random spreader in a specific network against results with a true random spreader.
    
    Parameters
    ----------
    model: str
        network model used in the simulation
    N: int
        network size
    stage: int
        stage of the rumour life-cycle
    nS: int
        number of initial spreaders
    nD: int
        number of initial debunkers
    p: str
        first graph input parameter
    q: str, optional
        second graph input parameter
    K: int, optional
        number of groups for DCSBM
    instance: int, default=0
        instance of the network used for the true random spreader results
    jnstances: int, default=1
        number of instances of the simulation used
    i_rs: int, default=0
        instance of the network used in randomspreader
    j_rs: int, default=1
        instances of the simulation used in randomspreader
    """
    # resolve filepath to txt output
    if model == 'ER' or model == 'BA' or model == 'REG':
        f = f'{EPIDEMICS_DIR}/data/{model}/randomspreader/variability/{instance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}.txt'
    elif model == 'SWSF':
        f = f'{EPIDEMICS_DIR}/data/{model}/randomspreader/variability/{instance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.txt'
    elif model == 'DCSB':
        f = f'{EPIDEMICS_DIR}/data/{model}/randomspreader/variability/{instance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.txt'

    # initialise dictionaries to store results for fixed random spreader and true random spreader
    metric_names = ("R", "max_S", "t_ext", "t_peak", "inv_tc", "max_dS4", "max_dS1")
    fixed_results = {name: [[], []] for name in metric_names}
    true_random_results = {name: [[], []] for name in metric_names}

    def store_result(results, state_nums):
        """helper function to store results in the appropriate group based on whether an epidemic occurred"""
        metrics = calculate_all_metrics(state_nums)
        group = 0 if metrics["R"] <= R_cutoff else 1
        for name in metric_names:
            results[name][group].append(metrics[name])

    # iterate over simulation instances for the fixed random spreader and store results
    for j in range(j_rs):
        state_nums = read_data(model, N, stage, nS, nD, p, q, K, i_rs, j, initcon='randomspreader')
        store_result(fixed_results, state_nums)

    # iterate over simulation instances for the true random spreader and store results
    for j in range(jnstances):
        state_nums = read_data(model, N, stage, nS, nD, p, q, K, instance, j)
        store_result(true_random_results, state_nums)

    def format_mean(values):
        """helper function to format the mean of a list of values, returning "n/a" if the list is empty"""
        return str(np.mean(values)) if values else "n/a (no samples)"

    def sample_std(values):
        """helper function to calculate the sample standard deviation of a list of values, returning None if there are fewer than two samples"""
        return np.std(values, ddof=1) if len(values) >= 2 else None

    def format_std_ratio(fixed_values, true_random_values):
        """helper function to calculate the ratio of standard deviations between two lists of values, returning "n/a" if either list has fewer than two samples or if the true-random standard deviation is zero"""
        fixed_std = sample_std(fixed_values)
        true_random_std = sample_std(true_random_values)
        if fixed_std is None or true_random_std is None:
            return "n/a (fewer than two samples in a group)"
        if true_random_std == 0:
            return "n/a (true-random standard deviation is zero)"
        return str(fixed_std / true_random_std)

    # write variability analysis to file
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, 'w') as report, redirect_stdout(report):
        # calculate the total number of epidemics for both fixed and true random spreaders
        n_fixed = sum(len(values) for values in fixed_results["R"])
        n_true_random = sum(len(values) for values in true_random_results["R"])
        # output the fraction of epidemics for both fixed and true random spreaders
        print(f"Fraction of epidemics for fixed random spreader: {len(fixed_results['R'][1]) / n_fixed}")
        print(f"Fraction of epidemics for true random spreader: {len(true_random_results['R'][1]) / n_true_random}")

        # output the mean of each metric for both fixed and true random spreaders, grouped by whether an epidemic occurred
        for group, group_name in ((1, "epidemic"), (0, "outbreak")):
            for name in metric_names:
                fixed_values = fixed_results[name][group]
                true_random_values = true_random_results[name][group]
                print(f"Mean {name} for fixed random spreader ({group_name}): {format_mean(fixed_values)}")
                print(f"Mean {name} for true random spreader ({group_name}): {format_mean(true_random_values)}")

        # output the ratio of standard deviations for each metric between fixed and true random spreaders, grouped by whether an epidemic occurred
        for group, group_name in ((1, "epidemic"), (0, "outbreak")):
            for name in metric_names:
                print(
                    f"Ratio of standard deviations for {name} ({group_name}): "
                    f"{format_std_ratio(fixed_results[name][group], true_random_results[name][group])}"
                )

def read_avg_degree(model, instance, N, p, q=None, K=None):
    """
    Read in the average degree for a given network model and parameter.

    Parameters
    ----------
    model: str
        network model used in the simulation
    instance: int
        instance of the network to use
    N: int
        network size
    p: float
        network parameter
    q: float, optional
        second network parameter
    K: int, optional
        number of groups for DCSB networks

    Returns
    -------
    float
        average degree of the network
    """
    # resolve filepath to network structure data
    if model == 'ER' or model == 'BA' or model == 'REG':
        f = f'graphs/data/{model}/uncombined/{N} {''.join(p.split('.'))}.txt'
    elif model == 'SWSF':
        f = f'graphs/data/{model}/uncombined/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.txt'
    else:
        f = f'graphs/data/{model}/uncombined/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.txt'
    
    # read the row corresponding to the instance of the network
    graph_data = pd.read_csv(f, delimiter=',', usecols=['avg_k'])
    avg_k = graph_data.iloc[instance]['avg_k']

    # return the average degree as a float
    return float(avg_k)

def read_avg_CorQ(model, instance, N, p, q=None, K=None):
    """
    Read in the average clustering coefficient or modularity for a given network model and parameter.

    Parameters
    ----------
    model: str
        network model used in the simulation
    instance: int
        instance of the network to use
    N: int
        network size
    p: float
        network parameter
    q: float, optional
        second network parameter
    K: int, optional
        number of groups for DCSB networks

    Returns
    -------
    float
        average clustering coefficient or modularity of the network
    """
    # resolve filepath to network structure data
    if model == 'SWSF':
        f = f'graphs/data/{model}/uncombined/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.txt'
        metric = 'avg_cc'
    else:
        f = f'graphs/data/{model}/uncombined/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.txt'
        metric = 'modularity'
    
    # read the row corresponding to the instance of the network
    graph_data = pd.read_csv(f, delimiter=',', usecols=[metric])
    CorQ = graph_data.iloc[instance][metric]

    # return the average clustering coefficient or modularity as a float
    return float(CorQ)
    
def statenum_results_1d(model, N, stage, nS, nD, p_file, instance=0, jnstances=1):
    """
    Get epidemic results as a function of average degree, split by outcome.

    Parameters
    ----------
    model: str
        network model used in the simulation
    N: int
        network size
    stage: int
        stage of the rumour life-cycle
    nS: int
        number of initial spreaders
    nD: int
        number of initial debunkers
    p_file: str
        file with list of graph input parameters
    instance: int, default=0
        instance of the network to use
    jnstances: int, default=1
        number of instances of the simulation to use
    """
    # read graph parameters and sort numerically
    p_list = np.loadtxt(p_file, dtype=str)
    p_list = np.atleast_1d(p_list)
    p_list = sorted(p_list, key=float)

    # initialise tuple of metric names
    metric_names = (
        "R", "max_S2", "max_S3", "t_ext", "t_peak_S2", "t_peak_S3",
        "inv_tc_S4", "inv_tc_S5", "max_dS4", "max_dS1", "max_dS5"
    )
    # initialise arrays to store results
    metric_means = {
        name: np.full((2, len(p_list)), np.nan) for name in metric_names
    }
    metric_errs = {
        name: np.full((2, len(p_list)), np.nan) for name in metric_names
    }
    frac_epidemics = np.full(len(p_list), np.nan)
    R_variability = np.full(len(p_list), np.nan)
    R_variability_errs = np.full(len(p_list), np.nan)
    S3_variability = np.full(len(p_list), np.nan)
    S3_variability_errs = np.full(len(p_list), np.nan)
    init_S2 = np.full(len(p_list), np.nan)
    avg_degree = np.empty(len(p_list))

    # iterate over graph parameters
    for i, p in enumerate(p_list):
        # obtain average degree corresponding to this graph parameter
        avg_degree[i] = read_avg_degree(model, instance, N, p)

        # initialise list to store results over simulation instances
        samples = {name: np.empty(jnstances) for name in metric_names}

        # iterate over simulation instances
        for j in range(jnstances):
            # read in state numbers
            state_nums = read_data(model, N, stage, nS, nD, p, instance=instance, jnstance=j)
            # leave blank if the simulation did not run successfully
            if _is_missing_state_data(state_nums):
                break
            # calculate all metrics
            metrics = calculate_all_metrics(state_nums)
            # store metrics in the samples dictionary
            for name in metric_names:
                samples[name][j] = metrics[name]
        
        # leave all metrics as NaN if the simulation did not run successfully
        if _is_missing_state_data(state_nums):
            continue

        R = samples["R"]
        S3 = samples["max_S3"]
        # split results into outbreak vs epidemic outcomes based on R_cutoff
        if stage == 1:
            outbreak_mask = R <= R_cutoff
            epidemic_mask = R > R_cutoff
        elif stage == 2:
            outbreak_mask = S3 <= S3_cutoff
            epidemic_mask = S3 > S3_cutoff
        for group, mask in enumerate((outbreak_mask, epidemic_mask)):
            count = np.sum(mask)
            if count > 1:
                for name in metric_names:
                    values = samples[name][mask]
                    metric_means[name][group, i] = np.mean(values)
                    metric_errs[name][group, i] = (np.std(values, ddof=1) / np.sqrt(count))

        # calculate fraction of epidemics and variability of R, including Jackknife error
        frac_epidemics[i] = np.mean(epidemic_mask)
        R_variability[i] = get_R_variability(R)
        R_variability_errs[i] = jackknife(R)
        if stage == 2:
            S3_variability[i] = get_R_variability(S3)
            S3_variability_errs[i] = jackknife(S3)
            init_S2[i] = state_nums[0, 1]

    # resolve filepath to output results
    output = f'{EPIDEMICS_DIR}/results/{model}/{instance}'
    os.makedirs(output, exist_ok=True)
    output_file = f'{output}/{N} stage{stage} nS{nS} nD{nD}.npz'

    # save results to file
    results = {
        "avg_degree": avg_degree,
        "frac_epidemics": frac_epidemics,
        "R_variability": R_variability,
        "R_variability_errs": R_variability_errs,
        "S3_variability": S3_variability,
        "S3_variability_errs": S3_variability_errs,
        "init_S2": init_S2,
    }
    mean_keys = {
        "R": "R_means",
        "max_S2": "max_S2_means",
        "max_S3": "max_S3_means",
        "t_ext": "t_ext_means",
        "t_peak_S2": "t_peak_S2_means",
        "t_peak_S3": "t_peak_S3_means",
        "inv_tc_S4": "inv_tc_S4_list",
        "inv_tc_S5": "inv_tc_S5_list",
        "max_dS4": "max_dS4_list",
        "max_dS1": "max_dS1_list",
        "max_dS5": "max_dS5_list",
    }
    for name in metric_names:
        results[mean_keys[name]] = metric_means[name]
        results[f"{name}_errs"] = metric_errs[name]

    np.savez_compressed(output_file, **results)

def statenum_results_2d(model, N, stage, nS, nD, p_file, q_file, K=None, instance=0, jnstances=1):
    """
    Get epidemic results on a p-by-q grid, with average degree averaged over q.
    Metric means are split by outbreak vs epidemic outcomes.

    Parameters
    ----------
    model: str
        network model used in the simulation
    N: int
        network size
    stage: int
        stage of the rumour life-cycle
    nS: int
        number of initial spreaders
    nD: int
        number of initial debunkers
    p_file: str
        file with list of first graph input parameters
    q_file: str
        file with list of second graph input parameters
    K: int, optional
        number of groups for DCSBM networks
    instance: int, default=0
        instance of the network to use
    jnstances: int, default=1
        number of instances of the simulation to use
    """
    # read graph parameters and sort them numerically
    p_list = np.unique(np.loadtxt(p_file, dtype=str))
    q_list = np.unique(np.loadtxt(q_file, dtype=str))
    p_list = sorted(p_list, key=float)
    q_list = sorted(q_list, key=float)

    # initialise arrays to store results for each graph parameter and outcome (outbreak vs epidemic)
    grid_shape = (len(p_list), len(q_list))
    metric_names = (
        "R", "max_S2", "max_S3", "t_ext", "t_peak_S2", "t_peak_S3",
        "inv_tc_S4", "inv_tc_S5", "max_dS4", "max_dS1", "max_dS5"
    )
    metric_means = {
        name: np.full((2, *grid_shape), np.nan) for name in metric_names
    }
    frac_epidemics = np.full(grid_shape, np.nan)
    R_variability = np.full(grid_shape, np.nan)
    S3_variability = np.full(grid_shape, np.nan)
    init_S2 = np.full(grid_shape, np.nan)    
    exit_times = np.full((2, *grid_shape), np.nan)
    avg_degree_by_q = np.empty(grid_shape)
    avg_CorQ_by_p = np.empty(grid_shape)

    # iterate over graph parameter p
    for i, p in enumerate(p_list):
        # iterate over graph parameter q
        for j, q in enumerate(q_list):
            # read in average degree 
            avg_degree_by_q[i, j] = read_avg_degree(model, instance, N, p, q, K)
            samples = {name: np.empty(jnstances) for name in metric_names}
            et_samples = np.empty(jnstances)
            # read in average clustering coefficient or modularity 
            avg_CorQ_by_p[i, j] = read_avg_CorQ(model, instance, N, p, q, K)

            # iterate over each instance of the simulation
            for simulation_index in range(jnstances):
                state_nums = read_data(model, N, stage, nS, nD, p, q, K, instance=instance, jnstance=simulation_index)
                # leave blank if the simulation did not run successfully
                if _is_missing_state_data(state_nums):
                    break
                # calculate all metrics
                metrics = calculate_all_metrics(state_nums)
                # store metrics in the samples dictionary
                for name in metric_names:
                    samples[name][simulation_index] = metrics[name]
                # add exit times for DCSB model
                if model == 'DCSB':
                    # read in exit time
                    f = f'{EPIDEMICS_DIR}/data/DCSB/{instance}/{simulation_index}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
                    with np.load(f, allow_pickle=True) as data:
                        t_exit = data['t_exit'].item()
                    # store exit times in samples
                    et_samples[simulation_index] = np.nan if t_exit is None else t_exit

            # leave all metrics as NaN if the simulation did not run successfully
            if _is_missing_state_data(state_nums):
                continue

            R = samples["R"]
            S3 = samples["max_S3"]
            # split results into outbreak vs epidemic outcomes based on R_cutoff (or S3_cutoff for stage 2)
            if stage == 1:
                outbreak_mask = R <= R_cutoff
                epidemic_mask = R > R_cutoff
            elif stage == 2:
                outbreak_mask = S3 <= S3_cutoff
                epidemic_mask = S3 > S3_cutoff
            for group, mask in enumerate((outbreak_mask, epidemic_mask)):
                count = np.sum(mask)
                if count > 0:
                    for name in metric_names:
                        values = samples[name][mask]
                        metric_means[name][group, i, j] = np.mean(values)
                # exit times are only relevant for the DCSB model
                if model == 'DCSB':
                    observed_exit_times = et_samples[mask]
                    observed_exit_times = observed_exit_times[~np.isnan(observed_exit_times)]
                    if observed_exit_times.size > 0:
                        exit_times[group, i, j] = np.mean(observed_exit_times)

            # calculate fraction of epidemics and variability of R (or S3 for stage 2)
            frac_epidemics[i, j] = np.mean(epidemic_mask)
            R_variability[i, j] = get_R_variability(R)
            if stage == 2:
                S3_variability[i, j] = get_R_variability(S3)
                init_S2[i, j] = state_nums[0, 1]

    # average the average degree over q for each p
    avg_degree = np.mean(avg_degree_by_q, axis=1)
    # average the average clustering coefficient or modularity over p for each q
    avg_CorQ = np.mean(avg_CorQ_by_p, axis=0)

    # resolve filepath to output results
    output = f'{EPIDEMICS_DIR}/results/{model}/{instance}'
    os.makedirs(output, exist_ok=True)
    if model == 'DCSB':
        output_file = (f'{output}/{N} {K} stage{stage} nS{nS} nD{nD}.npz')
    else:
        output_file = (f'{output}/{N} stage{stage} nS{nS} nD{nD}.npz')

    # save results to file
    results = {
        "avg_CorQ": avg_CorQ,
        "avg_degree": avg_degree,
        "frac_epidemics": frac_epidemics,
        "R_variability": R_variability,
        "S3_variability": S3_variability,
        "exit_times": exit_times,
        "init_S2": init_S2,
    }
    mean_keys = {
        "R": "R_means",
        "max_S2": "max_S2_means",
        "max_S3": "max_S3_means",
        "t_ext": "t_ext_means",
        "t_peak_S2": "t_peak_S2_means",
        "t_peak_S3": "t_peak_S3_means",
        "inv_tc_S4": "inv_tc_S4_list",
        "inv_tc_S5": "inv_tc_S5_list",
        "max_dS4": "max_dS4_list",
        "max_dS1": "max_dS1_list",
        "max_dS5": "max_dS5_list",
    }
    for name in metric_names:
        results[mean_keys[name]] = metric_means[name]

    np.savez_compressed(output_file, **results)

def count_init_S2(model, N, nS, p_file):
    """
    Print the initial number of S2 nodes for each graph parameter in the saved 100 spreader states.

    Parameters
    ----------
    model: str
        network model used in the simulation
    N: int
        network size
    nS: int
        target number of initial spreaders
    p_file: str
        file with list of graph input parameters
    """
    # read graph parameters and sort numerically
    p_list = np.loadtxt(p_file, dtype=str)
    p_list = np.atleast_1d(p_list)
    p_list = sorted(p_list, key=float)

    # iterate over graph parameters
    for i, p in enumerate(p_list):
        # load in initial state
        f = f'{EPIDEMICS_DIR}/data/{model}/{nS} spreaders/{N} {''.join(p.split('.'))}.npz'
        # check if the file exists
        if not os.path.exists(f):
            continue
        # load initial state from file
        with np.load(f, allow_pickle=True) as data:
            initial_state = data['node_states'].item()
        # check how many spreaders are in the existing data
        existing_S2_count = sum(state == 'S2' for state in initial_state.values())
        print(f"Graph parameter {p}: initial S2 count = {existing_S2_count}")
        


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-N', type=int, default=5000, help='network size')
    parser.add_argument('-p', type=str, help='first graph input parameter')
    parser.add_argument('-q', type=str, help='second graph input parameter')
    parser.add_argument('-K', type=int, default=10, help='number of groups for DCSBM')
    parser.add_argument('-m', type=str, choices=['ER', 'BA', 'DCSB', 'SWSF', 'REG'], help='network model to simulate')
    parser.add_argument('-s', type=int, choices=[1, 2], help='stage of the rumour life-cycle')
    parser.add_argument('-nS', type=int, default=1, help='number of initial spreaders')
    parser.add_argument('-nD', type=int, default=0, help='number of initial debunkers')
    parser.add_argument('-i', type=int, default=0, help='number of network instance/s to use')
    parser.add_argument('-j', type=int, default=100, help='number of simulation instances per network')
    parser.add_argument('-irs', type=int, default=0, help='instance of the network used in randomspreader')
    parser.add_argument('-jrs', type=int, default=1, help='instances of the simulation used in randomspreader')
    parser.add_argument('--randomspreader', action='store_true', help='plot variability of results for fixed random spreader')
    parser.add_argument('--results', action='store_true', help='calculate and save epidemic results')
    parser.add_argument('--initS2', action='store_true', help='count initial S2 nodes for each graph parameter')
    args = parser.parse_args()

    if args.randomspreader:
        randomspreader_variability(args.m, args.N, args.s, args.nS, args.nD, args.p, args.q, args.K, args.i, args.j, args.irs, args.jrs)
    elif args.results:
        if args.m in ['ER', 'BA', 'REG']:
            statenum_results_1d(args.m, args.N, args.s, args.nS, args.nD, args.p, args.i, args.j)
        elif args.m in ['SWSF', 'DCSB']:
            statenum_results_2d(args.m, args.N, args.s, args.nS, args.nD, args.p, args.q, args.K, args.i, args.j)
    elif args.initS2:
        count_init_S2(args.m, args.N, args.nS, args.p)