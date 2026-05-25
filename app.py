import streamlit as st
import networkx as nx
import torch
import torch.nn as nn
from torch.optim import SGD
import pandas as pd
import numpy as np
import json
import random
from sklearn.decomposition import PCA

# --- App Configuration & Styling ---
st.set_page_col_config(
    page_title="CS224W Colab 1 - Node Embedding Pipeline",
    page_icon="🕸️",
    layout="wide"
)

# Set random seeds for reproducibility
torch.manual_seed(1)
random.seed(1)
np.random.seed(1)

# --- Load Zachary's Karate Club Graph ---
@st.cache_data
def load_karate_club_graph():
    return nx.karate_club_graph()

G = load_karate_club_graph()
num_nodes = G.number_of_nodes()
num_edges = G.number_of_edges()

# --- Title and Header ---
st.title("🕸️ CS224W: Machine Learning with Graphs")
st.subheader("Interactive Graph Representation & Node Embedding Pipeline (Colab 1)")
st.write(
    "Welcome! This Streamlit application interactive visualizes and breaks down the core sections of "
    "Stanford's CS224W Colab 1 notebook. Explore graph structural topology, convert networks into machine-readable tensors, "
    "and train an un-supervised deep-learning node embedding model from scratch."
)

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio(
    "Go to Section:",
    ["Overview & Interactive D3.js Network", "Part 1: Graph Basics", "Part 2: Graph to Tensor", "Part 3: Node Embedding Learning"]
)

# --- D3.js Interactive Graph Code Helper ---
def render_d3_graph(graph):
    nodes_data = [{"id": int(n), "club": data["club"]} for n, data in graph.nodes(data=True)]
    links_data = [{"source": int(u), "target": int(v)} for u, v in graph.edges()]
    graph_json = json.dumps({"nodes": nodes_data, "links": links_data})

    d3_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            .node {{ stroke: #ffffff; stroke-width: 1.5px; cursor: pointer; }}
            .link {{ stroke: #aaaaaa; stroke-opacity: 0.6; stroke-width: 1.5px; }}
            text {{ font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; font-size: 11px; pointer-events: none; fill: #333333; }}
            body {{ margin: 0; background-color: #fcfcfc; overflow: hidden; }}
            #tooltip {{
                position: absolute; text-align: center; padding: 6px; font-size: 12px;
                background: white; border: 1px solid #ccc; border-radius: 4px;
                pointer-events: none; opacity: 0; font-family: sans-serif; box-shadow: 2px 2px 6px rgba(0,0,0,0.1);
            }}
        </style>
    </head>
    <body>
        <div id="tooltip"></div>
        <div id="graph-container"></div>
        <script>
            const graphData = {graph_json};
            const width = window.innerWidth || 800;
            const height = 450;

            const svg = d3.select("#graph-container")
                .append("svg")
                .attr("width", width)
                .attr("height", height);

            const simulation = d3.forceSimulation(graphData.nodes)
                .force("link", d3.forceLink(graphData.links).id(d => d.id).distance(45))
                .force("charge", d3.forceManyBody().strength(-140))
                .force("center", d3.forceCenter(width / 2, height / 2));

            const link = svg.append("g")
                .selectAll("line")
                .data(graphData.links)
                .enter().append("line")
                .attr("class", "link");

            const tooltip = d3.select("#tooltip");

            const node = svg.append("g")
                .selectAll("circle")
                .data(graphData.nodes)
                .enter().append("circle")
                .attr("class", "node")
                .attr("r", 10)
                .attr("fill", d => d.club === "Mr. Hi" ? "#FF4B4B" : "#1F77B4")
                .call(d3.drag()
                    .on("start", dragstarted)
                    .on("drag", dragged)
                    .on("end", dragended));

            const labels = svg.append("g")
                .selectAll("text")
                .data(graphData.nodes)
                .enter().append("text")
                .attr("dx", 14)
                .attr("dy", ".35em")
                .text(d => d.id);

            node.on("mouseover", function(event, d) {{
                tooltip.transition().duration(200).style("opacity", .9);
                tooltip.html("Node ID: <b>" + d.id + "</b><br/>Club: <b>" + d.club + "</b>")
                    .style("left", (event.clientX + 10) + "px")
                    .style("top", (event.clientY - 20) + "px");
                d3.select(this).attr("r", 13).style("stroke-width", "2.5px");
            }}).on("mousemove", function(event) {{
                tooltip.style("left", (event.clientX + 10) + "px")
                    .style("top", (event.clientY - 20) + "px");
            }}).on("mouseout", function() {{
                tooltip.transition().duration(500).style("opacity", 0);
                d3.select(this).attr("r", 10).style("stroke-width", "1.5px");
            }});

            simulation.on("tick", () => {{
                link.attr("x1", d => d.source.x).attr("y1", d => d.source.y)
                    .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
                node.attr("cx", d => d.x).attr("cy", d => d.y);
                labels.attr("x", d => d.x).attr("y", d => d.y);
            }});

            function dragstarted(event, d) {{
                if (!event.active) simulation.alphaTarget(0.3).restart();
                d.fx = d.x; d.fy = d.y;
            }}
            function dragged(event, d) {{ d.fx = event.x; d.fy = event.y; }}
            function dragended(event, d) {{
                if (!event.active) simulation.alphaTarget(0);
                d.fx = null; d.fy = null;
            }}
        </script>
    </body>
    </html>
    """
    st.components.v1.html(d3_html, height=460)

# ==========================================
# SECTION: OVERVIEW
# ==========================================
if app_mode == "Overview & Interactive D3.js Network":
    st.header("Graph Context: Zachary's Karate Club")
    st.write(
        "The **Zachary's Karate Club Network** is a classic social graph mapping $34$ members of a karate club. "
        "Edges represent interactions outside the official club environment. Due to a real-life ideological conflict between "
        "the instructor (**Mr. Hi**, shown in <span style='color:#FF4B4B; font-weight:bold;'>Red</span>) and the administrator "
        "(**Officer**, shown in <span style='color:#1F77B4; font-weight:bold;'>Blue</span>), the network fractured cleanly into two separate factions.",
        unsafe_allow_html=True
    )

    st.subheader("Interactive Force-Directed Layout (D3.js)")
    st.info("💡 **Interaction Tip:** Drag individual nodes around to observe topological spring-physics forces. Hover to identify structural club allegiance.")
    render_d3_graph(G)

    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Total Number of Nodes ($|V|$)", value=num_nodes)
    with col2:
        st.metric(label="Total Number of Edges ($|E|$)", value=num_edges)

# ==========================================
# SECTION 1: GRAPH BASICS
# ==========================================
elif app_mode == "Part 1: Graph Basics":
    st.header("Part 1: Network Topological Basics & Centralities")
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "Q1: Average Degree", 
        "Q2: Average Clustering Coefficient", 
        "Q3: One-Iteration PageRank", 
        "Q4: Closeness Centrality"
    ])

    with tab1:
        st.subheader("Question 1: Average Node Degree")
        st.write("The average degree maps the total edge density across the graph. Mathematically specified as:")
        st.latex(r"\text{Avg. Degree} = \frac{2 \times |E|}{|V|}")
        
        avg_degree_raw = (2 * num_edges) / num_nodes
        st.metric(label="Calculated Average Degree (Unrounded)", value=f"{avg_degree_raw:.4f}")
        st.metric(label="Rounded to Nearest Integer (Colab Answer)", value=int(round(avg_degree_raw)))
        
        with st.expander("Show Python Implementation"):
            st.code("""
def average_degree(num_edges, num_nodes):
    # Total sum of degrees is equal to 2 * number of edges
    return int(round((2 * num_edges) / num_nodes))

num_edges = G.number_of_edges()
num_nodes = G.number_of_nodes()
print(average_degree(num_edges, num_nodes)) # Returns 5
            """, language="python")

    with tab2:
        st.subheader("Question 2: Average Clustering Coefficient")
        st.write("Measures how tight-knit local neighborhoods are (the probability that a node's friends are friends with each other):")
        st.latex(r"C = \frac{1}{|V|} \sum_{v \in V} \frac{2 \times T(v)}{d_v(d_v - 1)}")
        
        avg_cc = nx.average_clustering(G)
        st.metric(label="NetworkX Average Clustering Coefficient", value=f"{avg_cc:.4f}")
        st.metric(label="Rounded to 2 Decimal Places (Colab Answer)", value=f"{round(avg_cc, 2):.2f}")
        
        with st.expander("Show Python Implementation"):
            st.code("""
def average_clustering_coefficient(G):
    # Utilizing NetworkX native optimization
    return round(nx.average_clustering(G), 2)

print(average_clustering_coefficient(G)) # Returns 0.57
            """, language="python")

    with tab3:
        st.subheader("Question 3: Live PageRank Step Estimation")
        st.write("Computes the flow of importance over structural linkages. For damping factor $\\beta$ and $N$ nodes:")
        st.latex(r"r_j = \sum_{i \rightarrow j} \beta \frac{r_i}{d_i} + (1 - \beta) \frac{1}{N}")
        
        beta_val = st.slider("Adjust Damping Factor Parameter ($\\beta$)", 0.0, 1.0, 0.8, 0.05)
        r0 = 1 / num_nodes
        
        # Exact mathematical computation loop for one explicit node 0 iteration
        incoming_sum = sum([r0 / G.degree(nbr) for nbr in G.neighbors(0)])
        r1_computed = (beta_val * incoming_sum) + ((1 - beta_val) / num_nodes)
        
        st.metric(label=f"PageRank Importance Value for Node 0 (After 1 iteration at $\\beta$={beta_val})", value=f"{r1_computed:.4f}")
        if beta_val == 0.8:
            st.success(f"🎯 Colab Answer Match (Rounded to 2 decimals): {round(r1_computed, 2)}")

        with st.expander("Show Python Implementation"):
            st.code("""
def one_iter_pagerank(G, beta, r0, node_id):
    # Calculates incoming node rank importance votes
    incoming_votes = 0
    for neighbor in G.neighbors(node_id):
        d_i = G.degree(neighbor)
        incoming_votes += r0 / d_i
    
    r1 = (beta * incoming_votes) + ((1 - beta) / G.number_of_nodes())
    return round(r1, 2)

# Parameters matching assignment criteria
print(one_iter_pagerank(G, 0.8, 1/34, 0)) # Returns 0.13
            """, language="python")

    with tab4:
        st.subheader("Question 4: Raw Closeness Centrality")
        st.write("Identifies nodes positioned centrally based on minimal topological geodesic distances:")
        st.latex(r"c(v) = \frac{1}{\sum_{u \neq v} \text{shortest path length}(u, v)}")
        
        # NetworkX calculates the normalized variant: (N-1) / sum(d(u,v))
        nx_normalized_closeness = nx.closeness_centrality(G, u=5)
        raw_closeness = nx_normalized_closeness / (num_nodes - 1)
        
        st.metric(label="NetworkX Normalized Closeness (Node 5)", value=f"{nx_normalized_closeness:.4f}")
        st.metric(label="Raw, Unnormalized Closeness Centrality (Colab Answer)", value=f"{raw_closeness:.4f}")
        st.metric(label="Rounded to 2 Decimal Places", value=f"{round(raw_closeness, 2):.2f}")

        with st.expander("Show Python Implementation"):
            st.code("""
def closeness_centrality(G, node=5):
    # Scale back normalized value by dividing by (N - 1)
    normalized_val = nx.closeness_centrality(G, u=node)
    raw_val = normalized_val / (G.number_of_nodes() - 1)
    return round(raw_val, 2)

print(closeness_centrality(G, node=5)) # Returns 0.01
            """, language="python")

# ==========================================
# SECTION 2: GRAPH TO TENSOR
# ==========================================
elif app_mode == "Part 2: Graph to Tensor":
    st.header("Part 2: Tensorization & Edge Space Representation")
    st.write(
        "To perform machine learning using PyTorch, graphs are structured into continuous mathematical grids called **Tensors**. "
        "Positive edges reflect existing links, while negative sampling extracts missing connections to teach models how to isolate true associations."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Positive Edge Tensor construction")
        pos_edges = list(G.edges())
        pos_edge_index = torch.tensor(pos_edges, dtype=torch.long).t()
        st.dataframe(pd.DataFrame(pos_edge_index.numpy(), index=["Source (Row 0)", "Target (Row 1)"]), use_container_width=True)
        st.metric(label="Sum of `pos_edge_index` Tensor Elements", value=int(torch.sum(pos_edge_index)))

    with col2:
        st.subheader("Negative Edge Verification Matrix")
        st.write("Test whether a potential edge pairing represents a structural **Negative Edge** (meaning it does *not* exist in the network):")
        
        node_a = st.selectbox("Select Node A", list(range(num_nodes)), index=7)
        node_b = st.selectbox("Select Node B", list(range(num_nodes)), index=1)
        
        has_edge = G.has_edge(node_a, node_b)
        is_neg = (node_a != node_b) and (not has_edge)
        
        if is_neg:
            st.success(f"✅ Edge ({node_a}, {node_b}) is a VALID Negative Edge (No connection exists).")
        else:
            if node_a == node_b:
                st.error(f"❌ Edge ({node_a}, {node_b}) is INVALID: Self-loops are prohibited.")
            else:
                st.warning(f"⚠️ Edge ({node_a}, {node_b}) is an EXISTING Positive Edge.")

    with st.expander("Show Solution Implementation"):
        st.code("""
def graph_to_edge_list(G):
    return list(G.edges())

def edge_list_to_tensor(edge_list):
    return torch.tensor(edge_list, dtype=torch.long).t()

def can_be_negative(G, edge):
    u, v = edge
    return (u != v) and (not G.has_edge(u, v))

# Evaluating specific question configurations:
print("Edge (7,1) negative:", can_be_negative(G, (7,1)))    # False
print("Edge (1,33) negative:", can_be_negative(G, (1,33)))  # True
print("Edge (33,22) negative:", can_be_negative(G, (33,22)))# False
        """, language="python")

# ==========================================
# SECTION 3: EMBEDDING LEARNING
# ==========================================
elif app_mode == "Part 3: Node Embedding Learning":
    st.header("Part 3: Non-Supervised Shallow Optimization Loop")
    st.write(
        "This section optimizes a shallow `nn.Embedding` lookup matrix mapping all $34$ users into a structural "
        "$16$-dimensional space. Link evaluation scores are calculated via continuous dot-products pushed through a Sigmoid activation layer:"
    )
    st.latex(r"\hat{y}_{uv} = \sigma(\mathbf{z}_u^T \mathbf{z}_v)")

    # Interactive User Hyperparameters
    st.sidebar.subheader("Training Parameters")
    epochs = st.sidebar.slider("Training Epochs Count", 50, 600, 300, 50)
    lr_val = st.sidebar.slider("Learning Rate ($\eta$)", 0.01, 0.5, 0.1, 0.01)
    
    # Initialization of State
    if "trained" not in st.session_state:
        st.session_state.trained = False
        st.session_state.loss_history = []
        st.session_state.acc_history = []
        st.session_state.embeddings = None

    if st.button("🚀 Run PyTorch Embedding Optimization Loop"):
        # Explicit Reconstruction matching setup script constraints
        torch.manual_seed(1)
        random.seed(1)
        
        # Setup Tensors
        pos_edges = list(G.edges())
        pos_edge_index = torch.tensor(pos_edges, dtype=torch.long).t()
        
        # Construct full safe negative pool samples
        neg_edges = []
        all_nodes = list(G.nodes())
        while len(neg_edges) < len(pos_edges):
            u, v = random.choice(all_nodes), random.choice(all_nodes)
            if u != v and not G.has_edge(u, v) and (u, v) not in neg_edges and (v, u) not in neg_edges:
                neg_edges.append((u, v))
        neg_edge_index = torch.tensor(neg_edges, dtype=torch.long).t()
        
        train_edge = torch.cat([pos_edge_index, neg_edge_index], dim=1)
        train_label = torch.cat([
            torch.ones(pos_edge_index.shape[1]),
            torch.zeros(neg_edge_index.shape[1])
        ], dim=0)

        # Setup lookup space Layer
        emb = nn.Embedding(num_embeddings=34, embedding_dim=16)
        emb.weight.data = torch.rand(34, 16) # initialized uniform
        
        optimizer = SGD(emb.parameters(), lr=lr_val, momentum=0.9)
        loss_fn = nn.BCELoss()
        
        loss_hist = []
        acc_hist = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()

        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # Forward Computation Matrix
            u_embeds = emb(train_edge[0])
            v_embeds = emb(train_edge[1])
            dot_products = torch.sum(u_embeds * v_embeds, dim=1)
            predictions = torch.sigmoid(dot_products)
            
            loss = loss_fn(predictions, train_label)
            loss.backward()
            optimizer.step()
            
            # Record Accuracy
            pred_labels = (predictions > 0.5).float()
            acc = (pred_labels == train_label).float().mean().item()
            
            loss_hist.append(loss.item())
            acc_hist.append(acc)
            
            if (epoch + 1) % max(1, epochs // 20) == 0:
                progress_bar.progress((epoch + 1) / epochs)
                status_text.text(f"Processing Epoch {epoch+1}/{epochs} — Current Loss: {loss.item():.4f}")

        st.session_state.loss_history = loss_hist
        st.session_state.acc_history = acc_hist
        st.session_state.embeddings = emb.weight.data.numpy()
        st.session_state.trained = True
        status_text.text("✨ Model Optimization Loop Completed Successfully!")

    # Display results if optimization has been executed
    if st.session_state.trained:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Convergence Diagnostics Metric Curves")
            chart_df = pd.DataFrame({
                "Binary Cross Entropy Loss": st.session_state.loss_history,
                "Model Accuracy Metric": st.session_state.acc_history
            })
            st.line_chart(chart_df)
            st.metric("Final Model Accuracy Achieved", f"{st.session_state.acc_history[-1]*100:.2f}%")

        with col2:
            st.subheader("Post-Convergence $2\text{D}$ Embedding Space Projection")
            st.write("Using Principal Component Analysis (PCA) to squash $16$-dimensional weights down into a clear visual map:")
            
            # Perform Dimension Reduction
            pca = PCA(n_components=2)
            reduced_coords = pca.fit_transform(st.session_state.embeddings)
            
            pca_df = pd.DataFrame({
                "PCA Axis 1": reduced_coords[:, 0],
                "PCA Axis 2": reduced_coords[:, 1],
                "Faction Allegiance": [G.nodes[i]["club"] for i in range(num_nodes)],
                "Node ID Labels": [f"Member {i}" for i in range(num_nodes)]
            })
            
            st.scatter_chart(
                pca_df,
                x="PCA Axis 1",
                y="PCA Axis 2",
                color="Faction Allegiance",
                size=None
            )
            st.caption("Notice how the red dots ('Mr. Hi') and blue dots ('Officer') spontaneously aggregate into distinct clusters, completely mirroring the social rift!")
