import numpy as np
import networkx as nx
from epidemic_rds import RDS
import os
import argparse

# define transition probabilities for stages 1 and 2, for a given k
k = 100
EPIDEMICS_DIR = f'epidemics/k{k}'
beta1 = np.zeros(9)
beta1[0:3] = [0.34 / k, 1 / 24, 0.0009 / k]
beta2 = np.array([0.02 / k, 0.02, 0.0009 / k, 0.0009 / k, 0.15 / k, 0.04, 0.2 / k, 0.4 / k, 0.0009 / k])

def run_sim(nS, nD, t, stage, model, N, p, q=None, K=None, instances=1, jnstances=1):
    """
    Run the RDS simulation for a given set of network instances, simulation instances, stage, and initial state.
    Save results to npz file.
    
    Parameters
    ----------
    nS: int
        number of Spreaders at t=0
    nD: int
        number of Debunkers at t=0
    t: int
        number of sweeps over which to run the simulation
    stage: int
        stage of the rumour life-cycle
    model: str
        network model to use
    N: int
        network size
    p: float
        first parameter for the network model
    q: float, optional
        second parameter for the network model
    K: int, optional
        number of groups for the DCSB model
    instances: int, default=1
        instances of the network to use
    jnstances: int, default=1
        instances of the simulation to run for each network
    """
    # select parameters based on stage
    if stage == 1:
        beta = beta1
    elif stage == 2:
        beta = beta2
        # read in initial state from file
        if model == 'ER' or model == 'BA' or model == 'REG':
            f = f'{EPIDEMICS_DIR}/data/{model}/{nS} spreaders/{N} {''.join(p.split('.'))}.npz'
            output = f'{EPIDEMICS_DIR}/data/{model}/0/0/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}'
        elif model == 'SWSF':
            f = f'{EPIDEMICS_DIR}/data/{model}/{nS} spreaders/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.npz'
            output = f'{EPIDEMICS_DIR}/data/{model}/0/0/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
        elif model == 'DCSB':
            f = f'{EPIDEMICS_DIR}/data/{model}/{nS} spreaders/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.npz'
            output = f'{EPIDEMICS_DIR}/data/{model}/0/0/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
        # check if the file exists
        if not os.path.exists(f):
            # save null result to npz file
            os.makedirs(f'{EPIDEMICS_DIR}/data/{model}/0/0', exist_ok=True)
            np.savez_compressed(output, state_nums=np.nan)
            # exit the function
            print(f'No stage 1 simulations reached {nS} spreaders for {model} with N={N}, p={p}, q={q}, K={K}')
            return
        else:
            # load initial state from file
            with np.load(f, allow_pickle=True) as data:
                initial_state = data['node_states'].item()

    # simulate over each instance
    for i in range(instances):
        # read in the network
        if model == 'ER' or model == 'BA' or model == 'REG':
            f = f'graphs/pajek/{model}/{i}/{N} {''.join(p.split('.'))}.net.gz'
            G = nx.read_pajek(f)
        elif model == 'SWSF':
            f = f'graphs/pajek/{model}/{i}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
            G = nx.read_pajek(f)
        elif model == 'DCSB':
            f = f'graphs/pajek/{model}/{i}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
            G = nx.read_pajek(f)

        # extract the largest connected component of the graph
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()

        # repeat simulation jnstances for each network instance
        for j in range(jnstances):
            # print status
            print(f'Running network {i}, simulation {j}')
            # write output path
            if model == 'ER' or model == 'BA' or model == 'REG':
                output = f'{EPIDEMICS_DIR}/data/{model}/{i}/{j}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}'
            elif model == 'SWSF':
                output = f'{EPIDEMICS_DIR}/data/{model}/{i}/{j}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
            elif model == 'DCSB':
                output = f'{EPIDEMICS_DIR}/data/{model}/{i}/{j}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'

            if stage == 2:
                # set up RDS simulation object with initial state from stage 1
                rds = RDS(G, beta, nS, nD, t, initial_state=initial_state)
            else:
                # set up RDS simulation object with default initial state
                rds = RDS(G, beta, nS, nD, t)

            # run the RDS simulation
            rds.run()

            # save the results to a npz file
            os.makedirs(f'{EPIDEMICS_DIR}/data/{model}/{i}/{j}', exist_ok=True)
            np.savez_compressed(
                output, 
                state_nums=rds.state_nums,
                rumour_degree=rds.rumour_degree,
                truth_degree=rds.truth_degree,
                t_exit=rds.t_exit,
                final_group_assignments=rds.final_group_assignments,
                final_node_states=rds.node_states
                )

            # save 100 spreader state if it exists
            if rds.node_states_100spreaders is not None:
                # define output filepath
                if model == 'ER' or model == 'BA' or model == 'REG':
                    output100 = f'{EPIDEMICS_DIR}/data/{model}/100 spreaders/{N} {''.join(p.split('.'))}'
                elif model == 'SWSF':
                    output100 = f'{EPIDEMICS_DIR}/data/{model}/100 spreaders/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}'
                elif model == 'DCSB':
                    output100 = f'{EPIDEMICS_DIR}/data/{model}/100 spreaders/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}'
                # check if the file already exists
                if os.path.exists(output100 + '.npz'):
                    # load existing data
                    with np.load(output100 + '.npz', allow_pickle=True) as data:
                        existing_node_states = data['node_states'].item()
                    # check how many spreaders are in the existing data
                    existing_S2_count = sum(state == 'S2' for state in existing_node_states.values())
                    # check how many spreaders are in the new data
                    new_S2_count = sum(state == 'S2' for state in rds.node_states_100spreaders.values())
                    # overwrite existing file only if new data has less spreaders
                    if new_S2_count < existing_S2_count:
                        np.savez_compressed(output100, node_states=rds.node_states_100spreaders)
                else:
                    # save the state of the system upon reaching at least 100 spreaders
                    os.makedirs(f'{EPIDEMICS_DIR}/data/{model}/100 spreaders', exist_ok=True)
                    np.savez_compressed(output100, node_states=rds.node_states_100spreaders)

def run_sim_save100spreaders(nS, nD, t, model, N, p, q=None, K=None, instances=1, jnstances=1):
    """
    Run the RDS simulation for a given set of network instances and simulation instances in stage 1. Function to only save the 100 spreader state if it exists, ignoring remaining results.
    
    Parameters
    ----------
    nS: int
        number of Spreaders at t=0
    nD: int
        number of Debunkers at t=0
    t: int
        number of sweeps over which to run the simulation
    model: str
        network model to use
    N: int
        network size
    p: float
        first parameter for the network model
    q: float, optional
        second parameter for the network model
    K: int, optional
        number of groups for the DCSB model
    instances: int, default=1
        instances of the network to use
    jnstances: int, default=1
        instances of the simulation to run for each network
    """
    # select parameters based on stage
    beta = beta1

    # simulate over each instance
    for i in range(instances):
        # read in the network
        if model == 'ER' or model == 'BA' or model == 'REG':
            f = f'graphs/pajek/{model}/{i}/{N} {''.join(p.split('.'))}.net.gz'
            G = nx.read_pajek(f)
        elif model == 'SWSF':
            f = f'graphs/pajek/{model}/{i}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
            G = nx.read_pajek(f)
        elif model == 'DCSB':
            f = f'graphs/pajek/{model}/{i}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
            G = nx.read_pajek(f)

        # extract the largest connected component of the graph
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()

        # repeat simulation jnstances for each network instance
        for j in range(jnstances):
            # print status
            print(f'Running network {i}, simulation {j}')
            
            # set up RDS simulation object with default initial state
            rds = RDS(G, beta, nS, nD, t)

            # run the RDS simulation
            rds.run()

            # save 100 spreader state if it exists
            if rds.node_states_100spreaders is not None:
                # define output filepath
                if model == 'ER' or model == 'BA' or model == 'REG':
                    output100 = f'{EPIDEMICS_DIR}/data/{model}/100 spreaders/{N} {''.join(p.split('.'))}'
                elif model == 'SWSF':
                    output100 = f'{EPIDEMICS_DIR}/data/{model}/100 spreaders/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}'
                elif model == 'DCSB':
                    output100 = f'{EPIDEMICS_DIR}/data/{model}/100 spreaders/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}'
                # check if the file already exists
                if os.path.exists(output100 + '.npz'):
                    # load existing data
                    with np.load(output100 + '.npz', allow_pickle=True) as data:
                        existing_node_states = data['node_states'].item()
                    # check how many spreaders are in the existing data
                    existing_S2_count = sum(state == 'S2' for state in existing_node_states.values())
                    # check how many spreaders are in the new data
                    new_S2_count = sum(state == 'S2' for state in rds.node_states_100spreaders.values())
                    # overwrite existing file only if new data has less spreaders
                    if new_S2_count < existing_S2_count:
                        np.savez_compressed(output100, node_states=rds.node_states_100spreaders)
                else:
                    # save the state of the system upon reaching at least 100 spreaders
                    os.makedirs(f'{EPIDEMICS_DIR}/data/{model}/100 spreaders', exist_ok=True)
                    np.savez_compressed(output100, node_states=rds.node_states_100spreaders)

def run_sim_jnstance(nS, nD, t, stage, model, N, p, q=None, K=None, instances=1, jnstance=0):
    """
    Run the RDS simulation for a given set of network instances, specific simulation instance, stage, and initial state.
    Save results to npz file.
    
    Parameters
    ----------
    nS: int
        number of Spreaders at t=0
    nD: int
        number of Debunkers at t=0
    t: int
        number of sweeps over which to run the simulation
    stage: int
        stage of the rumour life-cycle
    model: str
        network model to use
    N: int
        network size
    p: float
        first parameter for the network model
    q: float, optional
        second parameter for the network model
    K: int, optional
        number of groups for the DCSB model
    instances: int, default=1
        instances of the network to use
    jnstance: int, default=0
        instance of the simulation to run for each network
    """
    # select parameters based on stage
    if stage == 1:
        beta = beta1
    elif stage == 2:
        beta = beta2
        # read in initial state from file
        if model == 'ER' or model == 'BA' or model == 'REG':
            f = f'{EPIDEMICS_DIR}/data/{model}/{nS} spreaders/{N} {''.join(p.split('.'))}.npz'
            output = f'{EPIDEMICS_DIR}/data/{model}/0/0/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}'
        elif model == 'SWSF':
            f = f'{EPIDEMICS_DIR}/data/{model}/{nS} spreaders/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.npz'
            output = f'{EPIDEMICS_DIR}/data/{model}/0/0/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
        elif model == 'DCSB':
            f = f'{EPIDEMICS_DIR}/data/{model}/{nS} spreaders/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.npz'
            output = f'{EPIDEMICS_DIR}/data/{model}/0/0/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
        # check if the file exists
        if not os.path.exists(f):
            # save null result to npz file
            os.makedirs(f'{EPIDEMICS_DIR}/data/{model}/0/0', exist_ok=True)
            np.savez_compressed(output, state_nums=np.nan)
            # exit the function
            print(f'No stage 1 simulations reached {nS} spreaders for {model} with N={N}, p={p}, q={q}, K={K}')
            return
        else:
            # load initial state from file
            with np.load(f, allow_pickle=True) as data:
                initial_state = data['node_states'].item()

    # simulate over each instance
    for i in range(instances):
        # print status
        print(f'Running network {i}, simulation {jnstance}')
        # read in the network
        if model == 'ER' or model == 'BA' or model == 'REG':
            f = f'graphs/pajek/{model}/{i}/{N} {''.join(p.split('.'))}.net.gz'
            output = f'{EPIDEMICS_DIR}/data/{model}/{i}/{jnstance}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD{nD}'
            G = nx.read_pajek(f)
        elif model == 'SWSF':
            f = f'graphs/pajek/{model}/{i}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
            output = f'{EPIDEMICS_DIR}/data/{model}/{i}/{jnstance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
            G = nx.read_pajek(f)
        elif model == 'DCSB':
            f = f'graphs/pajek/{model}/{i}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
            output = f'{EPIDEMICS_DIR}/data/{model}/{i}/{jnstance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD{nD}'
            G = nx.read_pajek(f)

        # extract the largest connected component of the graph
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()

        if stage == 2:
            # set up RDS simulation object with initial state from stage 1
            rds = RDS(G, beta, nS, nD, t, initial_state=initial_state)
        else:
            # set up RDS simulation object with default initial state
            rds = RDS(G, beta, nS, nD, t)

        # run the RDS simulation
        rds.run()

        # save the results to a npz file
        os.makedirs(f'{EPIDEMICS_DIR}/data/{model}/{i}/{jnstance}', exist_ok=True)
        np.savez_compressed(output, state_fracs=rds.state_nums)

def run_sim_randomspreader(nS, t, stage, model, N, p, q=None, K=None, instance=0, jnstances=1):
    """
    Run the RDS simulation for a specific network instance, set of simulation instances, stage, and initial state, using the same (randomly chosen) initial Spreader node each time.
    Save results to npz file.
    
    Parameters
    ----------
    nS: ndarray
        number of spreader nodes at t=0
    t: int
        number of sweeps over which to run the simulation
    stage: int
        stage of the rumour life-cycle
    model: str
        network model to use
    N: int
        network size
    p: float
        first parameter for the network model
    q: float, optional
        second parameter for the network model
    K: int, optional
        number of groups for the DCSB model
    instance: int, default=0
        instance of the network to use
    jnstances: int, default=1
        instances of the simulation to run for each network

    Returns
    -------
    state_fracs: ndarray
        fraction of nodes in each state over time
    """
    # select parameters based on stage
    if stage == 1:
        beta = beta1
    elif stage == 2:
        beta = beta2
    
    # read in the network
    if model == 'ER' or model == 'BA' or model == 'REG':
        f = f'graphs/pajek/{model}/{instance}/{N} {''.join(p.split('.'))}.net.gz'
    elif model == 'SWSF':
        f = f'graphs/pajek/{model}/{instance}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
    elif model == 'DCSB':
        f = f'graphs/pajek/{model}/{instance}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))}.net.gz'
        
    G = nx.read_pajek(f)
    
    # choose random node from the list of nodes in G
    spreader_node = np.random.choice(list(G.nodes()))

    # repeat simulation jnstances for specified network instance
    for j in range(jnstances):
        # print status
        print(f'Running network {instance}, simulation {j}')
        # write output path
        if model == 'ER' or model == 'BA' or model == 'REG':
            output = f'{EPIDEMICS_DIR}/data/{model}/randomspreader/{instance}/{j}/{N} {''.join(p.split('.'))} stage{stage} nS{nS} nD0'
        elif model == 'SWSF':
            output = f'{EPIDEMICS_DIR}/data/{model}/randomspreader/{instance}/{j}/{N} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD0'
        elif model == 'DCSB':
            output = f'{EPIDEMICS_DIR}/data/{model}/randomspreader/{instance}/{j}/{N} {K} {''.join(p.split('.'))} {''.join(q.split('.'))} stage{stage} nS{nS} nD0'

        # set up RDS simulation object
        rds = RDS(G, beta, nS, 0, t)
        # reassign spreader node
        rds.reassign_state('S2', spreader_node) 
        # run simulation
        rds.run()

        # save the results to a npz file
        os.makedirs(f'{EPIDEMICS_DIR}/data/{model}/randomspreader/{instance}/{j}', exist_ok=True)
        np.savez_compressed(output, state_fracs=rds.state_nums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-N', type=int, default=5000, help='network size')
    parser.add_argument('-n', nargs='+', type=int, default=[4999, 1, 0, 0, 0], help='number of nodes in each state at t=0')
    parser.add_argument('-nS', type=int, default=1, help='number of Spreaders at t=0')
    parser.add_argument('-nD', type=int, default=0, help='number of Debunkers at t=0')
    parser.add_argument('-t', type=int, default=2000, help='number of sweeps')
    parser.add_argument('-p', type=str, help='first graph input parameter')
    parser.add_argument('-q', type=str, help='second graph input parameter')
    parser.add_argument('-K', type=int, default=10, help='number of groups for DCSBM')
    parser.add_argument('-m', type=str, choices=['ER', 'BA', 'DCSB', 'SWSF', 'REG'], help='network model to simulate')
    parser.add_argument('-s', type=int, choices=[1, 2], help='stage of the rumour life-cycle')
    parser.add_argument('-i', type=int, default=1, help='number of network instances to run')
    parser.add_argument('-j', type=int, default=1, help='number of simulation instances to run')
    parser.add_argument('--specj', action='store_true', help='run the simulation for a specific jnstance')
    parser.add_argument('--randomspreader', action='store_true', help='run the simulations using the same random initial Spreader node each time')
    parser.add_argument('--run', action='store_true', help='run the simulation')
    parser.add_argument('--save100', action='store_true', help='run the simulation and save only the 100 spreader state if it exists')
    args = parser.parse_args()

    if args.run:
        if args.specj:
            run_sim_jnstance(args.nS, args.nD, args.t, args.s, args.m, args.N, args.p, args.q, args.K, args.i, args.j)
        elif args.randomspreader:
            run_sim_randomspreader(args.nS, args.t, args.s, args.m, args.N, args.p, args.q, args.K, args.i, args.j)
        elif args.save100:
            run_sim_save100spreaders(args.nS, args.nD, args.t, args.m, args.N, args.p, args.q, args.K, args.i, args.j)
        else:
            run_sim(args.nS, args.nD, args.t, args.s, args.m, args.N, args.p, args.q, args.K, args.i, args.j)
        
    
