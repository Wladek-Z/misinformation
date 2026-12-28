import numpy as np
import networkx as nx

class RDS():
    """
    class for simulating the RDS (rumour spreader-debunker) model on a networkx graph.
    """

    def __init__(self, G, beta, nS, nD, t, initial_state=None):
        """
        Initialise the RDS model with the given parameters.
        
        Parameters
        ----------
        G: networkx Graph
            the graph on which to simulate the RDS model.
        beta: ndarray
            array of the 9 possible transition probabilities
        nS: int
            number of Spreaders at t=0
        nD: int
            number of Debunkers at t=0
        t: int
            the number of sweeps over which to run the simulation
        initial_state: dict, optional
            a dictionary specifying the initial state of each node in the graph
        """
        # initialise variables
        self.G = G
        self.beta = beta
        self.t = t

        # track the number of nodes in each state over time
        self.state_nums = np.zeros((t, 5))
        # track the mean degree of newly infected nodes over time
        self.rumour_degree = np.zeros(t)
        self.truth_degree = np.zeros(t)

        # define possible states
        self.state_labels = ['S1', 'S2', 'S3', 'S4', 'S5']

        # get size of graph
        self.N = G.number_of_nodes()

        # initialise the node states
        if initial_state is None:
            # assign initial states to nodes based number of initial Spreaders (stage 1 simulation)
            self.assign_node_states_stage1(nS)
            self.stage = 1
        else:
            # replace Spreaders with Debunkers based on initial state and number of initial Debunkers (stage 2 simulation)
            self.assign_node_states_stage2(nD, initial_state)
            self.stage = 2

        # initialise the state numbers for the first sweep
        self.state_nums[0] = [
            sum(state == label for state in self.node_states.values())
            for label in self.state_labels
        ]

        # calculate mean degree of all S2 and S4 nodes at t=0
        initial_rumour_degrees = [
            self.G.degree(node)
            for node, state in self.node_states.items()
            if state in ['S2', 'S4']
        ]
        self.rumour_degree[0] = np.mean(initial_rumour_degrees) if initial_rumour_degrees else 0
        # calculate mean degree of all S3 and S5 nodes at t=0
        initial_truth_degrees = [
            self.G.degree(node)
            for node, state in self.node_states.items()
            if state in ['S3', 'S5']
        ]
        self.truth_degree[0] = np.mean(initial_truth_degrees) if initial_truth_degrees else 0

        # get list of all nodes exposed to the rumour at t=0 (S2 and S4 nodes)
        self.rumour_exposed_nodes = [node for node, state in self.node_states.items() if state in ['S2', 'S4']]
        # get list of all nodes exposed to the truth at t=0 (S3 and S5 nodes)
        self.truth_exposed_nodes = [node for node, state in self.node_states.items() if state in ['S3', 'S5']]

        # find group assignment of initial Spreader or Debunker for DCSB networks (only relevant if nS or nD is 1)
        self.find_initial_group(nS, nD)
        # initialse time for rumour/truth to exit initial group
        self.t_exit = None


    def assign_node_states_stage1(self, nS):
        """
        Initialise the states of the nodes in the graph from initial number of Spreaders, for the first stage of the rumour.
        
        Parameters
        ----------
        nS: int
            number of Spreaders at t=0
        """
        # initialise dictionary to hold the state of each node
        self.node_states = {}

        # choose nS random nodes as Spreaders (S2)
        spreader_nodes = np.random.choice(self.G.nodes(), nS, replace=False)

        # iterate over all nodes in the graph
        for node in self.G.nodes():
            # assign Spreaders (S2) to nodes chosen above
            if node in spreader_nodes:
                self.node_states[node] = 'S2'
            # assign Ignorants (S1) to all other nodes
            else:
                self.node_states[node] = 'S1'

    def assign_node_states_stage2(self, nD, initial_state):
        """
        Assign node states starting from a given initial state by replacing Spreaders with Debunkers, for the second stage of the rumour.

        Parameters
        ----------
        nD: int
            number of Debunkers at t=0
        initial_state: dict
            a dictionary specifying the initial state of each node in the graph
        """
        # copy the provided state so each simulation starts from the same initial conditions
        self.node_states = initial_state.copy()

        # obtain list of spreader nodes
        spreader_nodes = [node for node, state in self.node_states.items() if state == 'S2']

        # check for valid number of debunkers to convert
        if nD > len(spreader_nodes):
            raise ValueError("Not enough Spreaders to convert to Debunkers.")

        # replace randomly selected Spreaders with Debunkers
        debunker_nodes = np.random.choice(spreader_nodes, nD, replace=False)

        for node in debunker_nodes:
            self.node_states[node] = 'S3'

    def run(self):
        """
        Run the RDS simulation for t sweeps.
        """
        # initialise check for first time reaching exactly 100 spreaders
        self.node_states_100spreaders = None

        # iterate over the number of sweeps
        for sweep in range(1, self.t):
            # count the number of S2 nodes before the sweep
            previous_S2_count = sum(
                state == 'S2' for state in self.node_states.values()
            )
            # create a copy of the current node states to update
            new_node_states = self.node_states.copy()

            # iterate over randomly selected nodes in the graph
            nodes = list(self.G.nodes())
            for node_index in np.random.permutation(len(nodes)):
                node = nodes[node_index]
                # get the current state of the node
                current_state = self.node_states[node]

                # get the neighbors of the node
                neighbours = list(self.G.neighbors(node))

                # count neighbors in each state
                neighbour_counts = {label: 0 for label in self.state_labels}

                for neighbour in neighbours:
                    neighbour_counts[self.node_states[neighbour]] += 1

                # calculate new state of the current node
                new_state = self.get_new_state(current_state, neighbour_counts)
                new_node_states[node] = new_state

            # update the node states for this sweep
            self.node_states = new_node_states
            current_S2_count = sum(
                state == 'S2' for state in self.node_states.values()
            )

            # update the state numbers for this sweep
            self.state_nums[sweep] = [
                sum(state == label for state in self.node_states.values())
                for label in self.state_labels
            ]

            # calculate mean degree of all newly infected nodes during this sweep
            self.get_mean_degrees(sweep)

            # check if the rumour or truth has exited the initial group (for DCSB networks only)
            if self.initial_group is not None and self.t_exit is None:
                # check if any S2 or S4 are outside the initial group if running stage 1 simulation
                if self.stage == 1 and any(self.G.nodes[node].get('block') != self.initial_group and state in ['S2', 'S4'] for node, state in self.node_states.items()):
                    # record the sweep number when the rumour exits the initial group
                    self.t_exit = sweep
                # check if any S3 or S5 are outside the initial group if running stage 2 simulation
                elif self.stage == 2 and any(self.G.nodes[node].get('block') != self.initial_group and state in ['S3', 'S5'] for node, state in self.node_states.items()):
                    # record the sweep number when the truth exits the initial group
                    self.t_exit = sweep

            # check if there are zero spreaders remaining
            if current_S2_count == 0:
                # truncate the state_nums array to the current sweep and break the simulation
                self.state_nums = self.state_nums[:sweep + 1]
                break
            # save the first completed sweep that crosses the 100-spreader threshold
            elif (
                previous_S2_count < 100
                and current_S2_count >= 100
                and sum(state == 'S3' for state in self.node_states.values()) == 0
                and self.node_states_100spreaders is None
            ):
                self.node_states_100spreaders = self.node_states.copy()

        # obtain the group assignment of each node in the final state of the simulation
        if self.initial_group is not None:
            self.final_group_assignments = {node: self.G.nodes[node].get('block') for node in self.G.nodes()}
        else:
            self.final_group_assignments = None

    def get_new_state(self, current_state, neighbour_counts):
        """
        Calculate the new state of a node based on its current state and the states of its neighbours.
        
        Parameters
        ----------
        current_state: str
            the current state of the node
        neighbour_counts: dict
            a dictionary containing the number of neighbours in each state

        Returns
        -------
        new_state: str
            the new state of the node
        """
        # calculate all transition probabilities
        if current_state == 'S1':
            # transition probabilities for S1
            p12 = 1 - (1 - self.beta[0]) ** neighbour_counts['S2']
            p14 = 1 - (1 - self.beta[2]) ** neighbour_counts['S2']
            p15 = 1 - (1 - self.beta[3]) ** neighbour_counts['S3']
            p13 = 1 - (1 - self.beta[4]) ** neighbour_counts['S3']
            p11 = 1 - p12 - p14 - p15 - p13
            # choose new state based on probabilities
            new_state = np.random.choice(['S1', 'S2', 'S3', 'S4', 'S5'], p=[p11, p12, p13, p14, p15])
            return new_state
        elif current_state == 'S2':
            # transition probabilities for S2
            p24 = self.beta[1]
            p23 = 1 - (1 - self.beta[6]) ** neighbour_counts['S3']
            p22 = 1 - p24 - p23
            # choose new state based on probabilities
            new_state = np.random.choice(['S2', 'S3', 'S4'], p=[p22, p23, p24])
            return new_state
        elif current_state == 'S3':
            # transition probabilities for S3
            p35 = self.beta[5]
            p33 = 1 - p35
            # choose new state based on probabilities
            new_state = np.random.choice(['S3', 'S5'], p=[p33, p35])
            return new_state
        elif current_state == 'S4':
            # transition probabilities for S4
            p43 = 1 - (1 - self.beta[7]) ** neighbour_counts['S3']
            p45 = 1 - (1 - self.beta[8]) ** neighbour_counts['S3']
            p44 = 1 - p43 - p45
            # choose new state based on probabilities
            new_state = np.random.choice(['S4', 'S3', 'S5'], p=[p44, p43, p45])
            return new_state
        elif current_state == 'S5':
            # S5 is an absorbing state
            return 'S5'

    def get_mean_degrees(self, sweep):
        """
        Calculate the mean degree of all newly infected nodes (S2 and S4 for rumour, S3 and S5 for truth) over time.

        Parameters
        ----------
        sweep: int
            the current sweep number
        """
        # obtain list of all nodes currently exposed to the rumour (S2 and S4 nodes)
        all_rumour_exposed_nodes = [node for node, state in self.node_states.items() if state in ['S2', 'S4']]
        # subtract nodes that were already exposed in previous sweeps to get newly exposed nodes
        newly_rumour_exposed_nodes = [node for node in all_rumour_exposed_nodes if node not in self.rumour_exposed_nodes]
        # calculate mean degree of newly infected nodes during this sweep
        if newly_rumour_exposed_nodes:
            self.rumour_degree[sweep] = np.mean([self.G.degree(node) for node in newly_rumour_exposed_nodes])
            self.rumour_exposed_nodes.extend(newly_rumour_exposed_nodes)
        else:
            self.rumour_degree[sweep] = 0

        # obtain list of all nodes currently exposed to the truth (S3 and S5 nodes)
        all_truth_exposed_nodes = [node for node, state in self.node_states.items() if state in ['S3', 'S5']]
        # subtract nodes that were already exposed in previous sweeps to get newly exposed nodes
        newly_truth_exposed_nodes = [node for node in all_truth_exposed_nodes if node not in self.truth_exposed_nodes]
        # calculate mean degree of newly infected nodes during this sweep
        if newly_truth_exposed_nodes:
            self.truth_degree[sweep] = np.mean([self.G.degree(node) for node in newly_truth_exposed_nodes])
            self.truth_exposed_nodes.extend(newly_truth_exposed_nodes)
        else:
            self.truth_degree[sweep] = 0

    def find_initial_group(self, nS, nD):
        """
        Find the group assignment of the initial Spreader or Debunker for DCSB networks (only relevant if nS or nD is 1).

        Parameters
        ----------
        nS: int
            number of Spreaders at t=0
        nD: int
            number of Debunkers at t=0
        """
        self.initial_group = None

        # select seed state based on whether there is exactly one Spreader or Debunker
        if nD == 1:
            seed_state = 'S3'
        elif nS == 1:
            seed_state = 'S2'
        else:
            return

        # get node ID of all nodes in the seed state
        seed_nodes = [
            node for node, state in self.node_states.items()
            if state == seed_state
        ]
        # confirm that there is exactly one node in the seed state
        if len(seed_nodes) != 1:
            return

        # get the group assignment of the initial Spreader or Debunker
        self.initial_group = self.G.nodes[seed_nodes[0]].get('block')


    def reassign_state(self, state, node):
        """
        Reassign the initial single Spreader or Debunker to a specified node in the graph.

        Parameters
        ----------
        state: str
            the state to assign to the node ('S2' for Spreader, 'S3' for Debunker)
        node: int
            the node to which the state should be assigned
        """
        # check if the state is valid
        if state not in ['S2', 'S3']:
            raise ValueError("State must be 'S2' (Spreader) or 'S3' (Debunker).")
        
        # check if the node is valid
        if node not in self.G.nodes():
            raise ValueError(f"Node {node} is not in the graph.")
        
        # check if there is exactly one Spreader or Debunker in the graph
        if np.sum([s == state for s in self.node_states.values()]) != 1:
            raise ValueError(f"There must be exactly one node in state {state} to reassign.")

        # get state of the specified node id
        current_state = self.node_states[node]

        # get id of the current Spreader or Debunker
        current_node = next(node for node, s in self.node_states.items() if s == state)
        
        # reassign the state of the specified node
        self.node_states[node] = state

        # reassign the old node to the state of the swapped node
        self.node_states[current_node] = current_state