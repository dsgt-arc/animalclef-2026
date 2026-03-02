# Louvain Method
### Definition
**Louvain method**: greedy optimization algorithm used to extract non-overlapping communities from large networks

* **greedy algorithm**: problem-solving heuristic of making locally optimal choice at each stage i.e. for travelling salesman problem, use heurisitic "At each step of journey, visit nearest unvisited city"

* **community structure**: nodes of network can easily be grouped into (potentially overlapping) sets of nodes such that each set of nodes is densely connected interally

---

### How it Works
* optimizes modularity (scale from -1 to 1) that measures density of edges (links) inside community compared to density of edges between different communities

* higher modularity -> more distinct node groupings

### Time Complexity
* $O(n \log n)$  

* or $O(m)$ (linear in relation to number of edges, $m$).

---

### Pseudocode
**Algorithm works by repeating 2 phases:**
* **PHASE 1**: nodes sorted into communities based on modularity of graph changes when node moves communities

<center>

![louvain_fig1](https://upload.wikimedia.org/wikipedia/commons/thumb/f/f8/Louvain_Step1.png/250px-Louvain_Step1.png)

</center>

Figure 1: Each node in the graph is randomly assigned to a singleton community

<center>

![louvain_fig2](https://upload.wikimedia.org/wikipedia/commons/thumb/8/82/Louvain_Step2.png/250px-Louvain_Step2.png)

</center>

Figure 2: Nodes are assigned to communities based on their modularities

```
function moveNodes(Graph G, Partition P):
    do 
        old_modularity <- current_modularity_of_partition
        for v in V(G), do
            # find the community that causes the largest increase in modularity when v is moved into it
            C' <- argmax(delta_Q) # delta_Q is the change in modularity
            if delta_Q > 0, then
                move v into C'
            end if 
        end for
    update current_modularity_of_partition
    while current_modularity_of_partition > old_modularity
    return P 
end function
```

* **PHASE 2**: graph reinterpreted so that communities seen as individual nodes

<center>

![louvain_fig3](https://upload.wikimedia.org/wikipedia/commons/thumb/c/c1/Louvain_Step3.png/250px-Louvain_Step3.png)

</center>

Figure 3: Communities are reduced to a single node with weighted edges

```
function aggregateGraph(Graph G, Partition P):
    V <- P 
    E <- [(A,B) | (x,y) is in E(G), x is in A and A is in P, y is in B and B is in P]
    return Graph(V,E)
end function
```

* **LOUVAIN**

```
function louvain(Graph G, Partition P):
    do 
        P <- moveNodes(G, P)
        done <- length(P) == length(V(G)) # every community is a single node, despite running moveNodes
        if not done, then:
            G <- aggregateGraph(G, P)
            P <- singletonPartition(G)
        end if
    while not done 
end function

function singletonPartition(Graph G):
    return [{v} | v is in V(G)] # each node is placed in its own community
end function
```

---

### Advantages / Disadvantages
**+** faster than Clauset-Newman-Moore or Pons-Latapy

**+** scalable

**-** non-overlapping restriction, forces each node to belong to only 1 community

**-** tends to lump smaller communities into single larger communities, hiding distinct subgroups

**-** can occasionally generate arbitrarily badly connected communities ie disconnected communities

**-** superseded by **Leiden algorithm** that fixes some of these issues see https://en.wikipedia.org/wiki/Leiden_algorithm






