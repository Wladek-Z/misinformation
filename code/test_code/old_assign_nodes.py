def assign_node_states_stage1(self, n):
    """
    Initialise the states of the nodes in the graph based on the provided counts for each state, for the first stage of the rumour.
    
    Parameters
    ----------
    n: ndarray
        array of the number of nodes in each state at t=0
    """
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