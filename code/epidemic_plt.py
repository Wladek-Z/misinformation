from matplotlib import pyplot as plt
import numpy as np
import argparse
import os
from numba import njit
import pandas as pd
from io import BytesIO
import shendrukGroupFormat as ed
MYLW=1.0 #line width

from pathlib import Path

STYLE_FILE = Path(__file__).with_name("shendrukGroupStyle.mplstyle")
IMAGE_ROOT = Path.home() / "OneDrive - University of Edinburgh" / "MPhys" / "misinformation images" / "epidemic plots"
plt.style.use(str(STYLE_FILE))

# define epidemic cutoff
R_cutoff = 12

@njit
def jackknife(R, R_var, N):
    """
    Compute the standard error via the jackknife method.
    
    Parameters
    ----------
    R: ndarray
        array of final fractions of rumour stiflers
    R_var: float
        variance of R
    N: int
        number of nodes in the network
    
    Returns
    -------
    float
        jackknife standard error of R
    """
    R_jack = np.empty(len(R)-1)
    R_var_jack = np.empty(len(R))


    for i in range(len(R)):  
        for j in range(len(R)-1):                           
            if j < i:
                R_jack[j] = R[j]
            else:
                R_jack[j] = R[j+1]

        R_var_jack[i] = (np.mean(R_jack**2) - np.mean(R_jack)**2) / N
    
    return np.sqrt(np.sum((R_var_jack - R_var)**2))    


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

def save_plot(filename):
    """
    Save a plot below the configured image directory.

    Parameters
    ----------
    filename: str
        the filename to save the plot as, relative to the image root directory
    """
    output_path = IMAGE_ROOT / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format='png')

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

def plot_infection_curves(model, N, stage, nS, nD, p, q=None, K=None, instance=0, jnstance=0):
    """
    Plot the fraction of nodes in each state over time for a given simulation.
    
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
    """
    # resolve filepath to the simulation results
    if model == 'ER' or model == 'BA' or model == 'REG':
        output = f'{model}/fracs/{instance}/{jnstance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}.png'
    elif model == 'SWSF':
        output = f'{model}/fracs/{instance}/{jnstance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.png'
    elif model == 'DCSB':
        output = f'{model}/fracs/{instance}/{jnstance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}.png'

    # load the simulation results
    state_nums = read_data(model, N, stage, nS, nD, p, q, K, instance, jnstance)

    # get time
    t = np.arange(state_nums.shape[0])

    # plot the state numbers over time
    fig = plt.figure(figsize=(8, 6), layout='constrained')
    plt.xlabel('time (sweeps)')
    plt.ylabel('number of nodes')

    # initialise colours
    colours = [ed.saphire, ed.crimson, ed.capri, ed.amber, ed.plum]


    # plot the state numbers over time
    for i, state_num in enumerate(state_nums.T):
        if np.sum(state_num) > 0:
            plt.plot(t, state_num, label=f'$S_{i+1}$', color=colours[i])

    plt.legend()

    # save the plot
    save_plot(output)

    # calculate all metrics
    metrics = calculate_all_metrics(state_nums)

    # final fraction of rumour stiflers
    print(f"Final fraction of rumour stiflers: R = {metrics['R']}")

    # maximal scale of spreaders
    print(f"Maximal scale of spreaders: max(S_2) = {metrics['max_S']}")

    # time to extinction
    print(f"Time to extinction: t_ext = {metrics['t_ext']} sweeps")

    # time to spreader peak
    print(f"Time to Spreader peak: t_peak = {metrics['t_peak']} sweeps")

    # inverse time for S_4 to overtake S_1
    print(f"Inverse crossover time (S_4 > S_1): 1/t_c = {metrics['inv_tc']} sweeps^-1")

    # maximum slope of S_4
    print(f"Maximum slope of S_4: max(|dS_4/dt|) = {metrics['max_dS4']} sweeps^-1")

    # maximum slope of S_2
    print(f"Maximum slope of S_2: max(|dS_2/dt|) = {metrics['max_dS2']} sweeps^-1")

def plot_variability_pdf(model, N, stage, nS, nD, p, q=None, K=None, instances=1, jnstances=1):
    """
    Compare the variability in results across instances of the simulation as probability distributions.
    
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
    instances: int, default=1
        number of instances of the network used
    jnstances: int, default=1
        number of instances of the simulation used
    """
    # initialise arrays to store results
    R_list = np.empty((instances, jnstances))
    max_S2_list = np.empty((instances, jnstances))
    max_S3_list = np.empty((instances, jnstances))
    t_ext_list = np.empty((instances, jnstances))
    t_peak_S2_list = np.empty((instances, jnstances))
    t_peak_S3_list = np.empty((instances, jnstances))
    inv_tc_list = np.empty((instances, jnstances))
    max_dS4_list = np.empty((instances, jnstances))
    max_dS1_list = np.empty((instances, jnstances))
    max_dS5_list = np.empty((instances, jnstances))

    # number of bins for histograms
    NBINS = 20

    # read in results for each instance of the network
    for i in range(instances):
        # read in results for each instance of the simulation
        for j in range(jnstances):
            # load in simulation results
            state_fracs = read_data(model, N, stage, nS, nD, p, q, K, i, j)
            # calculate metrics
            metrics = calculate_all_metrics(state_fracs)
            # store metrics of interest
            R_list[i, j] = metrics["R"]
            max_S2_list[i, j] = metrics["max_S2"]
            max_S3_list[i, j] = metrics["max_S3"]
            t_ext_list[i, j] = metrics["t_ext"]
            t_peak_S2_list[i, j] = metrics["t_peak_S2"]
            t_peak_S3_list[i, j] = metrics["t_peak_S3"]
            inv_tc_list[i, j] = metrics["inv_tc"]
            max_dS4_list[i, j] = metrics["max_dS4"]
            max_dS1_list[i, j] = metrics["max_dS1"]
            max_dS5_list[i, j] = metrics["max_dS5"]

    def plot(Y, ylabel, filename):
        """
        Plot the simulation instance results histogram and the mean histogram for each network instance.
        """
        Y = np.asarray(Y, dtype=float)
        bins = np.histogram_bin_edges(Y, bins=NBINS)

        # initialise the figure
        fig = plt.figure(figsize=(8, 6), layout='constrained')
        plt.xlabel(r'\# occurrences')
        plt.ylabel(ylabel)
        # create list of colours from cmap
        colours = plt.cm.tab10.colors
        histogram_counts = []

        # iterate over each network instance
        for i in range(instances):
            # plot overlapping, horizontally-aligned histograms of results for each network instance
            counts, bin_edges = np.histogram(Y[i, :], bins=bins)
            histogram_counts.append(counts)
            plt.hist(Y[i, :], bins=bin_edges, alpha=0.5, color=colours[i], orientation='horizontal')

        # overlay the mean histogram across network instances
        mean_counts = np.mean(histogram_counts, axis=0)
        plt.stairs(mean_counts, bin_edges, orientation='horizontal', color='red', linestyle='--', linewidth=2)

        # save the plot
        save_plot(filename)

        # print maximum, mean, and standard deviation of R in outbreak group
        if ylabel == 'final scope of rumour, $R$':
            # split results into two groups
            R_out = Y[Y <= R_cutoff]
            print(f"Maximum R in outbreak group: {np.max(R_out)}")
            print(f"Mean R in outbreak group: {np.mean(R_out)}")
            print(f"Standard deviation of R in outbreak group: {np.std(R_out, ddof=1)}")


    # resolve filepath to figure output
    if model == 'ER' or model == 'BA' or model == 'REG':
        f = f'{model}/variability/PDF/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}'
    elif model == 'SWSF':
        f = f'{model}/variability/PDF/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
    elif model == 'DCSB':
        f = f'{model}/variability/PDF/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'

    # plot and save the results
    plot(R_list, 'final scope of rumour, $R$', f'{f}/R.png')
    plot(max_S2_list, r'max$(S_2)$', f'{f}/max_S2.png')
    plot(max_S3_list, r'max$(S_3)$', f'{f}/max_S3.png')
    plot(t_ext_list, r'time to extinction, $t_{\mathrm{ext}}$', f'{f}/t_ext.png')
    plot(t_peak_S2_list, r'time to Spreader peak, $t_{\mathrm{peak}}$', f'{f}/t_peak_S2.png')
    plot(t_peak_S3_list, r'time to Spreader peak, $t_{\mathrm{peak}}$', f'{f}/t_peak_S3.png')
    plot(inv_tc_list, r'inverse crossover time, $1/t_c$', f'{f}/inv_tc.png')
    plot(max_dS4_list, r'max$(|dS_4/dt|)$', f'{f}/max_dS4.png')
    plot(max_dS1_list, r'max$(|dS_1/dt|)$', f'{f}/max_dS1.png')
    plot(max_dS5_list, r'max$(|dS_5/dt|)$', f'{f}/max_dS5.png')

def plot_randomspreader_variability(model, N, stage, nS, nD, p, q=None, K=None, instances=1, jnstances=1, i_rs=0, j_rs=1):
    """
    Compare the variability in results across instances of the simulation for fixed random spreader in a specific network.
    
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
    instances: int, default=1
        number of instances of the network used
    jnstances: int, default=1
        number of instances of the simulation used
    i_rs: int, default=0
        instance of the network used in randomspreader
    j_rs: int, default=1
        instances of the simulation used in randomspreader
    """
    if j_rs < 1:
        raise ValueError("j_rs must be at least 1")
    if not 0 <= i_rs < instances:
        raise ValueError("i_rs must identify one of the network instances")

    # initialise arrays to store results for fixed random spreader simulations
    R_list_rs = np.empty(j_rs)
    max_S_list_rs = np.empty(j_rs)
    t_ext_list_rs = np.empty(j_rs)
    t_peak_list_rs = np.empty(j_rs)
    inv_tc_list_rs = np.empty(j_rs)
    max_dS4_list_rs = np.empty(j_rs)
    max_dS1_list_rs = np.empty(j_rs)

    # initialise arrays to store results for histograms for unfixed random spreader simulations
    R_list = np.empty((instances, jnstances))
    max_S_list = np.empty((instances, jnstances))
    t_ext_list = np.empty((instances, jnstances))
    t_peak_list = np.empty((instances, jnstances))
    inv_tc_list = np.empty((instances, jnstances))
    max_dS4_list = np.empty((instances, jnstances))
    max_dS1_list = np.empty((instances, jnstances))

    # number of bins for histograms
    NBINS = 20

    # read in fixed-random-spreader results
    for j in range(j_rs):
        state_nums = read_data(model, N, stage, nS, nD, p, q, K, i_rs, j, initcon='randomspreader')
        metrics = calculate_all_metrics(state_nums)
        R_list_rs[j] = metrics["R"]
        max_S_list_rs[j] = metrics["max_S"]
        t_ext_list_rs[j] = metrics["t_ext"]
        t_peak_list_rs[j] = metrics["t_peak"]
        inv_tc_list_rs[j] = metrics["inv_tc"]
        max_dS4_list_rs[j] = metrics["max_dS4"]
        max_dS1_list_rs[j] = metrics["max_dS1"]

    # read in results for each instance of the network
    for i in range(instances):
        # read in results for each instance of the simulation
        for j in range(jnstances):
            # load in simulation results
            state_nums = read_data(model, N, stage, nS, nD, p, q, K, i, j)
            # calculate metrics
            metrics = calculate_all_metrics(state_nums)
            # store metrics of interest
            R_list[i, j] = metrics["R"]
            max_S_list[i, j] = metrics["max_S"]
            t_ext_list[i, j] = metrics["t_ext"]
            t_peak_list[i, j] = metrics["t_peak"]
            inv_tc_list[i, j] = metrics["inv_tc"]
            max_dS4_list[i, j] = metrics["max_dS4"]
            max_dS1_list[i, j] = metrics["max_dS1"]

    def plot(Y, y, ylabel, filename):
        """
        Plot the simulation instance results histogram and the mean histogram for each network instance.
        Overlay scatterplot results for fixed random spreader simulations.
        """
        Y = np.asarray(Y, dtype=float)
        bins = np.histogram_bin_edges(Y, bins=NBINS)
        y = np.asarray(y, dtype=float)

        # initialise the figure
        fig = plt.figure(figsize=(8, 6), layout='constrained')
        plt.xlabel(r'\# occurrences')
        plt.ylabel(ylabel)
        # create list of colours from cmap
        colours = plt.cm.tab10.colors
        histogram_counts = []

        # iterate over each network instance
        for i in range(instances):
            # plot overlapping, horizontally-aligned histograms of results for each network instance
            counts, bin_edges = np.histogram(Y[i, :], bins=bins)
            histogram_counts.append(counts)
            plt.hist(Y[i, :], bins=bin_edges, alpha=0.5, color=colours[i], orientation='horizontal')

        # overlay the mean histogram across network instances
        mean_counts = np.mean(histogram_counts, axis=0)
        plt.stairs(mean_counts, bin_edges, orientation='horizontal', color='red', linestyle='--', linewidth=2, label='network bin mean')

        # show the median result across network instances
        plt.axhline(np.median(Y), color='red', linestyle='dotted', linewidth=2, label='network median')

        # scatter plot results for fixed random spreader simulations
        plt.scatter(-np.ones(len(y)), y, color='black', marker='x', s=100, label='fixed spreader')
        plt.axhline(np.median(y), color='black', linestyle='dotted', linewidth=2, label='fixed spreader median')

        # add legend
        plt.legend()
        # save the plot
        save_plot(filename)

    # resolve filepath to figure output
    if model == 'ER' or model == 'BA' or model == 'REG':
        f = f'{model}/variability/randomspreader/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}'
    elif model == 'SWSF':
        f = f'{model}/variability/randomspreader/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
    elif model == 'DCSB':
        f = f'{model}/variability/randomspreader/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'

    # plot and save the results
    plot(R_list, R_list_rs, 'final scope of rumour, $R$', f'{f}/R.png')
    plot(max_S_list, max_S_list_rs, r'max$(S_2)$', f'{f}/max_S.png')
    plot(t_ext_list, t_ext_list_rs, r'time to extinction, $t_{\mathrm{ext}}$', f'{f}/t_ext.png')
    plot(t_peak_list, t_peak_list_rs, r'time to Spreader peak, $t_{\mathrm{peak}}$', f'{f}/t_peak.png')
    plot(inv_tc_list, inv_tc_list_rs, r'inverse crossover time, $1/t_c$', f'{f}/inv_tc.png')
    plot(max_dS4_list, max_dS4_list_rs, r'max$(|dS_4/dt|)$', f'{f}/max_dS4.png')
    plot(max_dS1_list, max_dS1_list_rs, r'max$(|dS_1/dt|)$', f'{f}/max_dS1.png')    

    # print standard deviation of fixed random spreader results compared to the standard deviation of the results across network instances
    print(f"Ratio of standard deviations for R: {np.std(R_list_rs, ddof=1) / np.std(R_list, ddof=1)}")
    print(f"Ratio of standard deviations for max_S: {np.std(max_S_list_rs, ddof=1) / np.std(max_S_list, ddof=1)}")
    print(f"Ratio of standard deviations for t_ext: {np.std(t_ext_list_rs, ddof=1) / np.std(t_ext_list, ddof=1)}")
    print(f"Ratio of standard deviations for t_peak: {np.std(t_peak_list_rs, ddof=1) / np.std(t_peak_list, ddof=1)}")
    print(f"Ratio of standard deviations for inv_tc: {np.std(inv_tc_list_rs, ddof=1) / np.std(inv_tc_list, ddof=1)}")
    print(f"Ratio of standard deviations for max_dS4: {np.std(max_dS4_list_rs, ddof=1) / np.std(max_dS4_list, ddof=1)}")
    print(f"Ratio of standard deviations for max_dS1: {np.std(max_dS1_list_rs, ddof=1) / np.std(max_dS1_list, ddof=1)}")

def plot_results_1d_stage1_mean(model, N, stage, nS, nD, p_file, instance=0, jnstances=1):
    """
    Plot the results of the stage 1 simulations as a function of average degree using means and standard errors.
    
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
    p_file: list
        file with list of graph input parameters
    instance: int, default=0
        instance of the network to use
    jnstances: int, default=1
        number of instances of the simulation to use
    """
    # read graph parameters
    p_list = np.loadtxt(p_file, dtype=str)

    # initialise arrays to store results
    R_mean_list = np.empty(len(p_list))
    R_sem_list = np.empty(len(p_list))
    max_S_mean_list = np.empty(len(p_list))
    max_S_sem_list = np.empty(len(p_list))
    t_ext_mean_list = np.empty(len(p_list))
    t_ext_sem_list = np.empty(len(p_list))
    t_peak_mean_list = np.empty(len(p_list))
    t_peak_sem_list = np.empty(len(p_list))
    inv_tc_mean_list = np.empty(len(p_list))
    inv_tc_sem_list = np.empty(len(p_list))
    max_dS4_mean_list = np.empty(len(p_list))
    max_dS4_sem_list = np.empty(len(p_list))
    max_dS1_mean_list = np.empty(len(p_list))
    max_dS1_sem_list = np.empty(len(p_list))

    # initialise array to store average degree of each network
    k_list = np.empty(len(p_list))

    # iterate over graph parameters
    for i, p, in enumerate(p_list):
        # initialise arrays to store results for each instance of the simulation
        R_list = np.empty(jnstances)
        max_S_list = np.empty(jnstances)
        t_ext_list = np.empty(jnstances)
        t_peak_list = np.empty(jnstances)
        inv_tc_list = np.empty(jnstances)
        max_dS4_list = np.empty(jnstances)
        max_dS1_list = np.empty(jnstances)
        # obtain and add average degree of the network to the list
        if model == 'REG':
            k_list[i] = int(p)
        else:
            graph_file = f'graphs/data/{model}/uncombined/{N} {''.join(p.split('.'))}.txt'
            # read the row corresponding to the instance of the network
            graph_data = pd.read_csv(graph_file, delimiter=',', usecols=['avg_k'])
            k_list[i] = graph_data.iloc[instance]['avg_k']
        # read in results for each instance of the simulation
        for j in range(jnstances):
            # load in simulation results
            state_fracs = read_data(model, N, stage, nS, nD, p, instance=instance, jnstance=j)
            # calculate metrics
            metrics = calculate_all_metrics(state_fracs)
            # store metrics of interest
            R_list[j] = metrics["R"]
            max_S_list[j] = metrics["max_S"]
            t_ext_list[j] = metrics["t_ext"]
            t_peak_list[j] = metrics["t_peak"]
            inv_tc_list[j] = metrics["inv_tc"]
            max_dS4_list[j] = metrics["max_dS4"]
            max_dS1_list[j] = metrics["max_dS1"]
        # calculate mean and standard error on the mean for each metric
        R_mean_list[i] = np.mean(R_list)
        R_sem_list[i] = np.std(R_list, ddof=1) / np.sqrt(jnstances)
        max_S_mean_list[i] = np.mean(max_S_list)
        max_S_sem_list[i] = np.std(max_S_list, ddof=1) / np.sqrt(jnstances)
        t_ext_mean_list[i] = np.mean(t_ext_list)
        t_ext_sem_list[i] = np.std(t_ext_list, ddof=1) / np.sqrt(jnstances)
        t_peak_mean_list[i] = np.mean(t_peak_list)
        t_peak_sem_list[i] = np.std(t_peak_list, ddof=1) / np.sqrt(jnstances)
        inv_tc_mean_list[i] = np.mean(inv_tc_list)
        inv_tc_sem_list[i] = np.std(inv_tc_list, ddof=1) / np.sqrt(jnstances)
        max_dS4_mean_list[i] = np.mean(max_dS4_list)
        max_dS4_sem_list[i] = np.std(max_dS4_list, ddof=1) / np.sqrt(jnstances)
        max_dS1_mean_list[i] = np.mean(max_dS1_list)
        max_dS1_sem_list[i] = np.std(max_dS1_list, ddof=1) / np.sqrt(jnstances)

    def plot(y, y_err, ylabel, filename):
        """
        Plot some epidemic metric y as a function of average degree with error bars y_err.
        """
        fig, ax = plt.subplots(1, 1, layout='constrained')

        ax.errorbar(k_list, y, yerr=y_err, marker='o', linestyle='-', color=ed.saphire)
        ax.set_xlabel(r'average degree, $\langle k \rangle$')
        ax.set_ylabel(ylabel)

        save_plot(filename)

    # resolve filepath to figure output
    f = f'{model}/graphparams/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}'

    # plot and save the results
    plot(R_mean_list, R_sem_list, 'final scope of rumour, $R$', f'{f}/R.png')
    plot(max_S_mean_list, max_S_sem_list, r'max$(S_2)$', f'{f}/max_S.png')
    plot(t_ext_mean_list, t_ext_sem_list, r'time to extinction, $t_{\mathrm{ext}}$', f'{f}/t_ext.png')
    plot(t_peak_mean_list, t_peak_sem_list, r'time to Spreader peak, $t_{\mathrm{peak}}$', f'{f}/t_peak.png')
    plot(inv_tc_mean_list, inv_tc_sem_list, r'inverse crossover time, $1/t_c$', f'{f}/inv_tc.png')
    plot(max_dS4_mean_list, max_dS4_sem_list, r'max$(|dS_4/dt|)$', f'{f}/max_dS4.png')
    plot(max_dS1_mean_list, max_dS1_sem_list, r'max$(|dS_1/dt|)$', f'{f}/max_dS1.png')

def plot_results_1d_stage1(model, N, stage, nS, nD, p_file, instance=0, jnstances=1):
    """
    Plot the results of the stage 1 simulations as a function of average degree using medians and box plots.
    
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
    # read graph parameters
    p_list = np.loadtxt(p_file, dtype=str)

    # initialise arrays to store results
    R_list_list = np.empty((len(p_list), jnstances))
    max_S_list_list = np.empty((len(p_list), jnstances))
    t_ext_list_list = np.empty((len(p_list), jnstances))
    t_peak_list_list = np.empty((len(p_list), jnstances))
    inv_tc_list_list = np.empty((len(p_list), jnstances))
    max_dS4_list_list = np.empty((len(p_list), jnstances))
    max_dS1_list_list = np.empty((len(p_list), jnstances))

    # initialise array to store variance of R and errors
    R_var_list = np.empty(len(p_list))
    R_err_list = np.empty(len(p_list))

    # initialise array to store average degree of each network
    k_list = np.empty(len(p_list))

    # iterate over graph parameters
    for i, p, in enumerate(p_list):
        # obtain and add average degree of the network to the list
        if model == 'REG':
            k_list[i] = int(p)
        else:
            # read the graph data for the specified instance
            graph_file = f'graphs/data/{model}/uncombined/{N} {''.join(p.split('.'))}.txt'
            # read the row corresponding to the instance of the network
            graph_data = pd.read_csv(graph_file, delimiter=',', usecols=['avg_k'])
            k_list[i] = graph_data.iloc[instance]['avg_k']
        # read in results for each instance of the simulation
        for j in range(jnstances):
            # load in simulation results
            state_nums = read_data(model, N, stage, nS, nD, p, instance=instance, jnstance=j)
            # calculate metrics
            metrics = calculate_all_metrics(state_nums)
            # store metrics of interest
            R_list_list[i, j] = metrics["R"]
            max_S_list_list[i, j] = metrics["max_S"]
            t_ext_list_list[i, j] = metrics["t_ext"]
            t_peak_list_list[i, j] = metrics["t_peak"]
            inv_tc_list_list[i, j] = metrics["inv_tc"]
            max_dS4_list_list[i, j] = metrics["max_dS4"]
            max_dS1_list_list[i, j] = metrics["max_dS1"]

        # calculate variance of R and associated jackknife error
        R_var_list[i] = np.var(R_list_list[i, :], ddof=1) / N
        R_err_list[i] = jackknife(R_list_list[i, :], R_var_list[i], N)

    def plot(y, ylabel, filename):
        """
        Plot some epidemic metric y as a function of average degree as a box plot.
        """
        fig, ax = plt.subplots(1, 1, layout='constrained')
        # convert y to correct type for boxplotting
        y = np.asarray(y, dtype=float)
        datasets = [y[i, :] for i in range(len(k_list))]
        ax.boxplot(datasets, positions=k_list, widths=3, whis=(0, 100), patch_artist=True, boxprops=dict(facecolor=ed.amber), medianprops=dict(color=ed.crimson, linewidth=2))
        # overlay medians as a dotted line
        medians = [np.median(y[i, :]) for i in range(len(k_list))]
        ax.plot(k_list, medians, color=ed.crimson, linestyle='dotted', linewidth=2, label='median')
        # keep the actual box positions, but label only k=0-100 in steps of 20
        xticks = np.arange(0, 101, 20)
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(k) for k in xticks])
        ax.set_xlabel(r'average degree, $\langle k \rangle$')
        ax.set_ylabel(ylabel)
        ax.legend()

        save_plot(filename)
        plt.close(fig)

    def plot_var(y, yerr, ylabel, filename):
        """
        Plot the variance of some epidemic metric as a function of average degree with jackknife errors.
        """
        fig, ax = plt.subplots(1, 1, layout='constrained')

        ax.errorbar(k_list, y, yerr=yerr, marker='o', linestyle='-', color=ed.saphire)
        ax.set_xlabel(r'average degree, $\langle k \rangle$')
        ax.set_ylabel(ylabel)

        save_plot(filename)
        plt.close(fig)

    # resolve filepath to figure output
    f = f'{model}/graphparams/{N} stage{stage} nS{nS} nD{nD}'

    # plot and save the results
    plot(R_list_list, 'final scope of rumour, $R$', f'{f}/R.png')
    plot(max_S_list_list, 'max$(S_2)$', f'{f}/max_S.png')
    plot(t_ext_list_list, r'time to extinction, $t_{\mathrm{ext}}$', f'{f}/t_ext.png')
    plot(t_peak_list_list, r'time to Spreader peak, $t_{\mathrm{peak}}$', f'{f}/t_peak.png')
    plot(inv_tc_list_list, 'inverse crossover time, $1/t_c$', f'{f}/inv_tc.png')
    plot(max_dS4_list_list, 'max$(|dS_4/dt|)$', f'{f}/max_dS4.png')
    plot(max_dS1_list_list, 'max$(|dS_1/dt|)$', f'{f}/max_dS1.png')
    plot_var(R_var_list, R_err_list, r'$(\langle R^2 \rangle - \langle R \rangle^2)/N$', f'{f}/R_var.png')

def plot_results_2d_stage1(model, N, stage, nS, nD, p_file, q_file, K=None, instance=0, jnstances=1):
    """
    Plot the results of the stage 1 simulations as a function of average degree and one other metric on a phase diagram.
    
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
        file with list of primary graph input parameters
    q_file: str
        file with list of secondary graph input parameters
    K: int, optional
        number of groups for DCSBM
    instance: int, default=0
        instance of the network to use
    jnstances: int, default=1
        number of instances of the simulation to use
    """
    # read graph parameters
    p_list = np.unique(np.loadtxt(p_file, dtype=str))
    q_list = np.unique(np.loadtxt(q_file, dtype=str))
    # sort the lists in numeric order
    p_list = sorted(p_list, key=lambda x: float(x))
    q_list = sorted(q_list, key=lambda x: float(x))

    print(f"p_list: {p_list}")
    print(f"q_list: {q_list}")

    # initialise arrays to store results
    R_list = np.empty((len(p_list), len(q_list)))
    max_S_list = np.empty((len(p_list), len(q_list)))
    t_ext_list = np.empty((len(p_list), len(q_list)))
    t_peak_list = np.empty((len(p_list), len(q_list)))
    inv_tc_list = np.empty((len(p_list), len(q_list)))
    max_dS4_list = np.empty((len(p_list), len(q_list)))
    max_dS1_list = np.empty((len(p_list), len(q_list)))

    # initialise arrays to store variance of R
    R_var_list = np.empty((len(p_list), len(q_list)))

    # initialize arrays to store average degree and other graph metrics
    k_list_2d = np.empty((len(p_list), len(q_list)))
    cq_list_2d = np.empty((len(p_list), len(q_list)))

    # iterate over primary graph parameters
    for i, p, in enumerate(p_list):
        # iterate over secondary graph parameters
        for j, q in enumerate(q_list):
            # add graph structural metrics to lists
            if model == 'SWSF':
                # read the graph data for the specified instance
                graph_file = f'graphs/data/{model}/uncombined/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.txt'
                # read the row corresponding to the instance of the network
                graph_data = pd.read_csv(graph_file, delimiter=',', usecols=['avg_k', 'avg_cc'])
                k_list_2d[i, j] = graph_data.iloc[instance]['avg_k']
                cq_list_2d[i, j] = graph_data.iloc[instance]['avg_cc']
            elif model == 'DCSB':
                # read the graph data for the specified instance
                graph_file = f'graphs/data/{model}/uncombined/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.txt'
                # read the row corresponding to the instance of the network
                graph_data = pd.read_csv(graph_file, delimiter=',', usecols=['avg_k', 'modularity'])
                k_list_2d[i, j] = graph_data.iloc[instance]['avg_k']
                cq_list_2d[i, j] = graph_data.iloc[instance]['modularity']
            # initialise arrays to store results across instances
            R = np.empty(jnstances)
            max_S = np.empty(jnstances)
            t_ext = np.empty(jnstances)
            t_peak = np.empty(jnstances)
            inv_tc = np.empty(jnstances)
            max_dS4 = np.empty(jnstances)
            max_dS1 = np.empty(jnstances)
            # read in results for each instance of the simulation
            for k in range(jnstances):
                # load in simulation results
                state_nums = read_data(model, N, stage, nS, nD, p, q, K, instance=instance, jnstance=k)
                # calculate metrics
                metrics = calculate_all_metrics(state_nums)
                # store metrics of interest
                R[k] = metrics["R"]
                max_S[k] = metrics["max_S"]
                t_ext[k] = metrics["t_ext"]
                t_peak[k] = metrics["t_peak"]
                inv_tc[k] = metrics["inv_tc"]
                max_dS4[k] = metrics["max_dS4"]
                max_dS1[k] = metrics["max_dS1"]
            # calculate variance of R across simulation instances
            R_var_list[i, j] = np.var(R, ddof=1) / N
            # store median of metrics for each set of network parameters
            R_list[i, j] = np.median(R)
            max_S_list[i, j] = np.median(max_S)
            t_ext_list[i, j] = np.median(t_ext)
            t_peak_list[i, j] = np.median(t_peak)
            inv_tc_list[i, j] = np.median(inv_tc)
            max_dS4_list[i, j] = np.median(max_dS4)
            max_dS1_list[i, j] = np.median(max_dS1)

    # convert k and c/q arrays into means along corresponding axes
    k_list = np.mean(k_list_2d, axis=1)
    cq_list = np.mean(cq_list_2d, axis=0)
            
    def plot(z, clabel, filename):
        """
        Plot an epidemic metric on a uniform square grid ordered by average degree and clustering/modularity.
        """
        x = np.asarray(k_list)
        y = np.asarray(cq_list)
        z = np.asarray(z)

        # Sort both axes in ascending order and reorder z along BOTH dimensions
        x_order = np.argsort(x)
        y_order = np.argsort(y)
        x_sorted = x[x_order]
        y_sorted = y[y_order]
        z_sorted = z[np.ix_(x_order, y_order)]

        fig, ax = plt.subplots(1, 1, layout='constrained')

        # Uniform 1x1 cell edges so every cell is an identical square
        x_edges = np.arange(len(x_sorted) + 1) - 0.5
        y_edges = np.arange(len(y_sorted) + 1) - 0.5
        heatmap = ax.pcolormesh(x_edges, y_edges, z_sorted.T, cmap=ed.inferno)
        ax.set_aspect('equal')

        # Place ticks at the center of each square cell
        ax.set_xticks(np.arange(len(x_sorted))[::2], [f'{val:.1f}' for val in x_sorted][::2])
        ax.set_yticks(np.arange(len(y_sorted))[::2], [f'{val:.2f}' for val in y_sorted][::2])

        ax.set_xlabel(r'average degree, $\langle k \rangle$')
        if model == 'SWSF':
            ax.set_ylabel(r'average clustering coefficient, $\langle C \rangle$')
        elif model == 'DCSB':
            ax.set_ylabel('modularity, $Q$')

        cbar = plt.colorbar(heatmap, ax=ax, label=clabel)

        save_plot(filename)
        plt.close(fig)

    # generate filepath to figure output
    if model == 'SWSF':
        f = f'{model}/graphparams/{N} stage{stage} nS{nS} nD{nD}'
    elif model == 'DCSB':
        f = f'{model}/graphparams/{N} {K} stage{stage} nS{nS} nD{nD}'

    # plot and save the results
    plot(R_list, 'final scope of rumour, $R$', f'{f}/R.png')
    plot(max_S_list, 'max$(S_2)$', f'{f}/max_S.png')
    plot(t_ext_list, r'time to extinction, $t_{\mathrm{ext}}$', f'{f}/t_ext.png')
    plot(t_peak_list, r'time to Spreader peak, $t_{\mathrm{peak}}$', f'{f}/t_peak.png')
    plot(inv_tc_list, 'inverse crossover time, $1/t_c$', f'{f}/inv_tc.png')
    plot(max_dS4_list, 'max$(|dS_4/dt|)$', f'{f}/max_dS4.png')
    plot(max_dS1_list, 'max$(|dS_1/dt|)$', f'{f}/max_dS1.png')
    plot(R_var_list, r'$(\langle R^2 \rangle - \langle R \rangle^2)/N$', f'{f}/R_var.png')


def plot_results_1d(N, stage, nS, nD, instance=0):
    """
    Plot combined results of epidemic simulations for the REG, ER, and BA models, split by outbreak vs epidemic outcomes, as a function of average degree.

    Parameters
    ----------
    N: int
        network size
    stage: int
        stage of the rumour life-cycle
    nS: int
        number of initial spreaders
    nD: int
        number of initial debunkers
    instance: int, default=0
        instance of the network to use
    """
    # read in results for each model
    REG_file = f'epidemics/results/REG/{instance}/{N} stage{stage} nS{nS} nD{nD}.npz'
    REG_results = np.load(REG_file)
    ER_file = f'epidemics/results/ER/{instance}/{N} stage{stage} nS{nS} nD{nD}.npz'
    ER_results = np.load(ER_file)
    BA_file = f'epidemics/results/BA/{instance}/{N} stage{stage} nS{nS} nD{nD}.npz'
    BA_results = np.load(BA_file)

    def plot(y1, y1_err, y2, y2_err, y3, y3_err, ylabel, filename):
        """
        Plot some epidemic metric y as a function of average degree with error bars for REG, ER, and BA models.
        """
        fig, ax = plt.subplots(1, 1, layout='constrained')

        ax.errorbar(REG_results['avg_degree'], y1, yerr=y1_err, marker='o', linestyle='-', color=ed.saphire, label='REG')
        ax.errorbar(ER_results['avg_degree'], y2, yerr=y2_err, marker='o', linestyle='-', color=ed.crimson, label='ER')
        ax.errorbar(BA_results['avg_degree'], y3, yerr=y3_err, marker='o', linestyle='-', color=ed.capri, label='BA')

        ax.set_xlabel(r'average degree, $\langle k \rangle$')
        ax.set_ylabel(ylabel)
        ax.legend()

        save_plot(filename)
        plt.close(fig)

    # plot and save metrics using both outcomes
    folder = f'ER+BA+REG/graphparams/{N} stage{stage} nS{nS} nD{nD}'
    # variability of R
    plot(REG_results['R_variability'], REG_results['R_variability_errs'], ER_results['R_variability'], ER_results['R_variability_errs'], BA_results['R_variability'], BA_results['R_variability_errs'], r'$\sqrt{(\langle R^2 \rangle - \langle R \rangle^2)}/\langle R \rangle$', f'{folder}/R_var.png')
    # fraction of outcomes that are epidemics (no errors)
    plot(REG_results['frac_epidemics'], np.zeros_like(REG_results['frac_epidemics']), ER_results['frac_epidemics'], np.zeros_like(ER_results['frac_epidemics']), BA_results['frac_epidemics'], np.zeros_like(BA_results['frac_epidemics']), 'fraction of epidemics', f'{folder}/frac_epidemics.png')
    # also print minimum epidemic fraction for each model
    print(f"Minimum epidemic fraction for REG: {np.min(REG_results['frac_epidemics'])}")
    print(f"Minimum epidemic fraction for ER: {np.min(ER_results['frac_epidemics'])}")
    print(f"Minimum epidemic fraction for BA: {np.min(BA_results['frac_epidemics'])}")

    # iterate over both outbreak and epidemic outcomes
    outcomes = ['outbreak', 'epidemic']
    for i in range(len(outcomes)):
        # plot and save each metric
        folder = f'ER+BA+REG/graphparams/{N} stage{stage} nS{nS} nD{nD}/{outcomes[i]}'
        # final scope of rumour, R
        plot(REG_results['R_means'][i], REG_results['R_errs'][i], ER_results['R_means'][i], ER_results['R_errs'][i], BA_results['R_means'][i], BA_results['R_errs'][i], 'final scope of rumour, $R$', f'{folder}/R.png')
        # maximal scale of Spreaders
        plot(REG_results['max_S2_means'][i], REG_results['max_S2_errs'][i], ER_results['max_S2_means'][i], ER_results['max_S2_errs'][i], BA_results['max_S2_means'][i], BA_results['max_S2_errs'][i], r'max$(S_2)$', f'{folder}/max_S2.png')
        # time to reach extinction
        plot(REG_results['t_ext_means'][i], REG_results['t_ext_errs'][i], ER_results['t_ext_means'][i], ER_results['t_ext_errs'][i], BA_results['t_ext_means'][i], BA_results['t_ext_errs'][i], r'time to extinction, $t_{\mathrm{ext}}$', f'{folder}/t_ext.png')
        # time to reach Spreader peak
        plot(REG_results['t_peak_S2_means'][i], REG_results['t_peak_S2_errs'][i], ER_results['t_peak_S2_means'][i], ER_results['t_peak_S2_errs'][i], BA_results['t_peak_S2_means'][i], BA_results['t_peak_S2_errs'][i], r'time to Spreader peak, $t_{\mathrm{peak}, S_2}$', f'{folder}/t_peak_S2.png')
        # time for rumour Stiflers to overtake Ignorants
        plot(REG_results['inv_tc_S4_list'][i], REG_results['inv_tc_S4_errs'][i], ER_results['inv_tc_S4_list'][i], ER_results['inv_tc_S4_errs'][i], BA_results['inv_tc_S4_list'][i], BA_results['inv_tc_S4_errs'][i], r'$S_4$ crossover rate, $t_{c,S_4}^{-1}$', f'{folder}/inv_tc_S4.png')
        # maximal rate of change of Ignorants
        plot(REG_results['max_dS1_list'][i], REG_results['max_dS1_errs'][i], ER_results['max_dS1_list'][i], ER_results['max_dS1_errs'][i], BA_results['max_dS1_list'][i], BA_results['max_dS1_errs'][i], r'max$(|dS_1/dt|)$', f'{folder}/max_dS1.png')
        # maximal rate of change of rumour Stiflers
        plot(REG_results['max_dS4_list'][i], REG_results['max_dS4_errs'][i], ER_results['max_dS4_list'][i], ER_results['max_dS4_errs'][i], BA_results['max_dS4_list'][i], BA_results['max_dS4_errs'][i], r'max$(|dS_4/dt|)$', f'{folder}/max_dS4.png')

def plot_results_2d(model, N, stage, nS, nD, K=None, instance=0):
    """
    Plot results of epidemic simulations for the SWSF or DCSB models as a function of average degree and clustering/modularity.
    
    Parameters
    ----------
    model: str
        model to plot results for
    N: int
        network size
    stage: int
        stage of the rumour life-cycle
    nS: int
        number of initial spreaders
    nD: int
        number of initial debunkers
    K: int, optional
        number of groups for DCSBM
    instance: int, default=0
        instance of the network to use
    """
    # read in results for chosen model
    if model == 'SWSF':
        results_file = f'epidemics/results/SWSF/{instance}/{N} stage{stage} nS{nS} nD{nD}.npz'
    elif model == 'DCSB':
        results_file = f'epidemics/results/DCSB/{instance}/{N} {K} stage{stage} nS{nS} nD{nD}.npz'
    results = np.load(results_file)

    def plot(z, clabel, filename):
        """
        Plot an epidemic metric on a uniform square grid ordered by average degree and clustering/modularity.
        """
        x = np.asarray(results['avg_degree'])
        y = np.asarray(results['avg_CorQ'])
        z = np.asarray(z)

        # Sort both axes in ascending order and reorder z along BOTH dimensions
        x_order = np.argsort(x)
        y_order = np.argsort(y)
        x_sorted = x[x_order]
        y_sorted = y[y_order]
        z_sorted = z[np.ix_(x_order, y_order)]

        fig, ax = plt.subplots(1, 1, layout='constrained')

        # Uniform 1x1 cell edges so every cell is an identical square
        x_edges = np.arange(len(x_sorted) + 1) - 0.5
        y_edges = np.arange(len(y_sorted) + 1) - 0.5
        heatmap = ax.pcolormesh(x_edges, y_edges, z_sorted.T, cmap=ed.inferno)
        ax.set_aspect('equal')

        # Place ticks at the center of each square cell
        ax.set_xticks(np.arange(len(x_sorted))[::2], [f'{val:.1f}' for val in x_sorted][::2])
        ax.set_yticks(np.arange(len(y_sorted))[::2], [f'{val:.2f}' for val in y_sorted][::2])

        ax.set_xlabel(r'average degree, $\langle k \rangle$')
        if model == 'SWSF':
            ax.set_ylabel(r'average clustering coefficient, $\langle C \rangle$')
        elif model == 'DCSB':
            ax.set_ylabel('modularity, $Q$')

        cbar = plt.colorbar(heatmap, ax=ax, label=clabel)

        save_plot(filename)
        plt.close(fig)

    # plot and save metrics using both outcomes
    if model == 'SWSF':
        folder = f'SWSF/graphparams/{N} stage{stage} nS{nS} nD{nD}'
    elif model == 'DCSB':
        folder = f'DCSB/graphparams/{N} {K} stage{stage} nS{nS} nD{nD}'
    # variability of R
    plot(results['R_variability'], r'$\sqrt{(\langle R^2 \rangle - \langle R \rangle^2)}/\langle R \rangle$', f'{folder}/R_var.png')
    # fraction of outcomes that are epidemics (no errors)
    plot(results['frac_epidemics'], 'fraction of epidemics', f'{folder}/frac_epidemics.png')
    # also print minimum epidemic fraction for each model
    print(f"Minimum epidemic fraction for {model}: {np.min(results['frac_epidemics'])}")

    # iterate over both outbreak and epidemic outcomes
    outcomes = ['outbreak', 'epidemic']
    for i in range(len(outcomes)):
        # plot and save each metric
        if model == 'SWSF':
            folder = f'SWSF/graphparams/{N} stage{stage} nS{nS} nD{nD}/{outcomes[i]}'
        elif model == 'DCSB':
            folder = f'DCSB/graphparams/{N} {K} stage{stage} nS{nS} nD{nD}/{outcomes[i]}'

        # final scope of rumour, R
        plot(results['R_means'][i], 'final scope of rumour, $R$', f'{folder}/R.png')
        # maximal scale of Spreaders
        plot(results['max_S2_means'][i], r'max$(S_2)$', f'{folder}/max_S2.png')
        # time to reach extinction
        plot(results['t_ext_means'][i], r'time to extinction, $t_{\mathrm{ext}}$', f'{folder}/t_ext.png')
        # time to reach Spreader peak
        plot(results['t_peak_S2_means'][i], r'time to Spreader peak, $t_{\mathrm{peak}, S_2}$', f'{folder}/t_peak_S2.png')
        # time for rumour Stiflers to overtake Ignorants
        plot(results['inv_tc_S4_list'][i], r'$S_4$ crossover rate, $t_{c,S_4}^{-1}$', f'{folder}/inv_tc_S4.png')
        # maximal rate of change of Ignorants
        plot(results['max_dS1_list'][i], r'max$(|dS_1/dt|)$', f'{folder}/max_dS1.png')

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
    parser.add_argument('-i', type=int, default=0, help='instance(s) of the network to use')
    parser.add_argument('-j', type=int, default=0, help='instance(s) of the simulation to use')
    parser.add_argument('-irs', type=int, default=0, help='instance of the network used in randomspreader')
    parser.add_argument('-jrs', type=int, default=1, help='instances of the simulation used in randomspreader')
    parser.add_argument('--fracs', action='store_true', help='plot state fractions over time')
    parser.add_argument('--variability', action='store_true', help='plot variability of results for a given set of network instances')
    parser.add_argument('--varPDF', action='store_true', help='plot variability PDFs of results for a given set of network instances')
    parser.add_argument('--randomspreader', action='store_true', help='plot variability of results for fixed random spreader')
    parser.add_argument('--oned', action='store_true', help='plot epidemic results for 1d graphs')
    parser.add_argument('--twod', action='store_true', help='plot epidemic results for 2d graphs')
    args = parser.parse_args()

    if args.fracs:
        plot_infection_curves(args.m, args.N, args.s, args.nS, args.nD, args.p, args.q, args.K, args.i)
    elif args.varPDF:
        plot_variability_pdf(args.m, args.N, args.s, args.nS, args.nD, args.p, args.q, args.K, args.i, args.j)
    elif args.randomspreader:
        plot_randomspreader_variability(args.m, args.N, args.s, args.nS, args.nD, args.p, args.q, args.K, args.i, args.j, args.irs, args.jrs)
    elif args.oned:
        plot_results_1d(args.N, args.s, args.nS, args.nD, args.i)
    elif args.twod:
        plot_results_2d(args.m, args.N, args.s, args.nS, args.nD, args.K, args.i)