import numpy as np
import os
import argparse
from contextlib import redirect_stdout

R_epidemic = 12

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
            f = f'epidemics/data/{model}/{initcon}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
        else:
            f = f'epidemics/data/{model}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
    elif model == 'SWSF':
        if initcon is not None:
            f = f'epidemics/data/{model}/{initcon}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
        else:
            f = f'epidemics/data/{model}/{instance}/{jnstance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
    elif model == 'DCSB':
        if initcon is not None:
            f = f'epidemics/data/{model}/{initcon}/{instance}/{jnstance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'
        else:
            f = f'epidemics/data/{model}/{instance}/{jnstance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.npz'

    # Load legacy fractions and newer state counts in a consistent format.
    with np.load(f, allow_pickle=False) as data:
        key = 'state_nums' if 'state_nums' in data.files else 'state_fracs'
        state_data = np.asarray(data[key], dtype=float).copy()

    row_totals = state_data.sum(axis=1)
    median_total = np.median(row_totals)
    if np.isclose(median_total, 1.0, rtol=1e-3, atol=1e-3):
        state_data *= N

    return state_data

def inverse_crossover_time(state_nums):
    """
    Return the inverse time at which S_4 overtakes S_1.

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
        "max_S": np.max(state_nums[:, 1]),
        "t_ext": len(state_nums),
        "t_peak": np.argmax(state_nums[:, 1]),
        "inv_tc": inverse_crossover_time(state_nums),
        "max_dS4": np.max(np.abs(np.diff(state_nums[:, 3]))),
        "max_dS1": np.max(np.abs(np.diff(state_nums[:, 0])))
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
        f = f'epidemics/data/{model}/randomspreader/variability/{instance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}.txt'
    elif model == 'SWSF':
        f = f'epidemics/data/{model}/randomspreader/variability/{instance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.txt'
    elif model == 'DCSB':
        f = f'epidemics/data/{model}/randomspreader/variability/{instance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.txt'

    # initialise dictionaries to store results for fixed random spreader and true random spreader
    metric_names = ("R", "max_S", "t_ext", "t_peak", "inv_tc", "max_dS4", "max_dS1")
    fixed_results = {name: [[], []] for name in metric_names}
    true_random_results = {name: [[], []] for name in metric_names}

    def store_result(results, state_nums):
        """helper function to store results in the appropriate group based on whether an epidemic occurred"""
        metrics = calculate_all_metrics(state_nums)
        group = 0 if metrics["R"] <= R_epidemic else 1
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
    parser.add_argument('-i', type=int, default=1, help='number of network instances to use')
    parser.add_argument('-j', type=int, default=1, help='number of simulation instances per network')
    parser.add_argument('-irs', type=int, default=0, help='instance of the network used in randomspreader')
    parser.add_argument('-jrs', type=int, default=1, help='instances of the simulation used in randomspreader')
    parser.add_argument('--randomspreader', action='store_true', help='plot variability of results for fixed random spreader')
    args = parser.parse_args()

    if args.randomspreader:
        randomspreader_variability(args.m, args.N, args.s, args.nS, args.nD, args.p, args.q, args.K, args.i, args.j, args.irs, args.jrs)