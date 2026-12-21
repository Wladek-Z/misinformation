import numpy as np
import networkx as nx

class RDS():
    """
    class for simulating the RDS (rumour spreader-debunker) model on a networkx graph.
    """

    def __init__(self, G, beta, n, t, initial_state=None):
        """
        Initialise the RDS model with the given parameters.
        
        Parameters
        ----------
        G: networkx Graph
            the graph on which to simulate the RDS model.
        beta: ndarray
            array of the 9 possible transition probabilities
        n: ndarray
            array of the number of nodes in each state at t=0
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

        # define possible states
        self.state_labels = ['S1', 'S2', 'S3', 'S4', 'S5']

        # get size of graph
        self.N = G.number_of_nodes()

        # check for valid input
        if np.sum(n) != self.N:
            raise ValueError("The sum of the initial state counts must equal the number of nodes in the graph.")

        if initial_state is None:
            # assign initial states to nodes based on provided counts (stage 1 simulation)
            self.assign_node_states_stage1(n)
        else:
            # replace Spreaders with Debunkers based on provided counts and initial state (stage 2 simulation)
            self.assign_node_states_stage2(n, initial_state)

        # initialise the state numbers for the first sweep
        self.state_nums[0] = [
            sum(state == label for state in self.node_states.values())
            for label in self.state_labels
        ]

    def assign_node_states_stage1(self, n):
        """
        Initialise the states of the nodes in the graph based on the provided counts for each state, for the first stage of the rumour.
        
        Parameters
        ----------
        n: ndarray
            array of the number of nodes in each state at t=0
        """
        # populate the initial states of the nodes in the graph
        self.node_states = {}
        unassigned_nodes = list(self.G.nodes())

        for num, label in zip(n, self.state_labels):
            assigned_indices = np.random.choice(len(unassigned_nodes), num, replace=False)
            assigned_nodes = [unassigned_nodes[index] for index in assigned_indices]
            for node in assigned_nodes:
                self.node_states[node] = label
            assigned_nodes = set(assigned_nodes)
            unassigned_nodes = [node for node in unassigned_nodes if node not in assigned_nodes]

    def assign_node_states_stage2(self, n, initial_state):
        """
        Assign node states starting from a given initial state by replacing Spreaders with Debunkers, for the second stage of the rumour.

        Parameters
        ----------
        n: ndarray
            array of the number of nodes in each state at t=0
        initial_state: dict
            a dictionary specifying the initial state of each node in the graph
        """
        # initialize node states with the provided initial state
        self.node_states = initial_state

        # obtain list of spreader nodes
        spreader_nodes = [node for node, state in initial_state.items() if state == 'S2']

        # check for valid number of debunkers to convert
        if n[2] > len(spreader_nodes):
            raise ValueError("Not enough Spreaders to convert to Debunkers.")

        # replace randomly selected Spreaders with Debunkers
        debunker_nodes = np.random.choice(spreader_nodes, n[2], replace=False)

        for node in debunker_nodes:
            initial_state[node] = 'S3'

    def run(self):
        """
        Run the RDS simulation for t sweeps.
        """
        # initialise check for first time reaching exactly 100 spreaders
        self.node_states_100spreaders = None

        # iterate over the number of sweeps
        for sweep in range(1, self.t):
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

            # update the state numbers for this sweep
            self.state_nums[sweep] = [
                sum(state == label for state in self.node_states.values())
                for label in self.state_labels
            ]

            # check if there are zero spreaders remaining
            if sum(state == 'S2' for state in self.node_states.values()) == 0:
                # truncate the state_nums array to the current sweep and break the simulation
                self.state_nums = self.state_nums[:sweep + 1]
                break
            # save the state of the system upon reaching exactly 100 spreaders (in stage 1 simulations only)
            elif (sum(state == 'S2' for state in self.node_states.values()) == 100) and (sum(state == 'S3' for state in self.node_states.values()) == 0) and (self.node_states_100spreaders is None):
                self.node_states_100spreaders = self.node_states.copy()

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