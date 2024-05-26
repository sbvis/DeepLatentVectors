import pandas as pd
import ast
import matplotlib.pyplot as plt
import mplcursors
from sklearn.manifold import TSNE
from ipywidgets import interact, Dropdown
import ipywidgets as widgets
from IPython.display import display
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN, KMeans
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
df = pd.read_csv("analytics_cropped_hecktor2022.csv")
def scale_size(val, minVal,maxVal):

    return 3000 * (val - minVal) / (maxVal - minVal)

if 0:
    df['Labels'] = df['Labels'].apply(ast.literal_eval)
    df['total_volume'] = df['Labels'].apply(lambda x: sum([x.get(key, 0) if not isinstance(x.get(key, 0), list) else sum(x.get(key, 0)) for key in [2, 1]]))
    plt.clf()
    normalize_volumes = False  # Set this to True if you want to normalize the volumes
    if normalize_volumes:
        df['total_volume'] = (df['total_volume'] - df['total_volume'].min()) / (df['total_volume'].max() - df['total_volume'].min())


    threshold = 6  # Set the threshold value

    df['number_of_components'] = df['Labels'].apply(lambda x: min((1 if 1 in x else 0) + len(x.get(2.1, [])), threshold))

    df['color'] = df['Labels'].apply(lambda x: 'red' if 1 in x and 2 not in x else ('green' if 2 in x and 1 not in x else ('blue' if 1 in x and 2 in x else 'black')))

    # Plot each group of points with the same color separately and add them to the legend
    for color, label in [('red', 'Only key 1 present'), ('green', 'Only key 2 present'), ('blue', 'Both keys present'), ('black', 'Neither key present')]:
        scatter = plt.scatter(df[df['color'] == color]['total_volume'], df[df['color'] == color]['number_of_components'], c=color, label=label)
        cursor = mplcursors.cursor(scatter, hover=True)
        cursor.connect("add", lambda sel: sel.annotation.set_text(df['Patient'][sel.target.index]))

    plt.xlabel('Total Tumor Volume')
    plt.ylabel('Number of Components')
    plt.title('Scatter plot: Total Tumor vs Number of Components')

    plt.legend()

    plt.show()

    # Save the plot as an image in the current folder
    #plt.savefig('scatter_plot.png')
    #df.to_csv('output.csv', index=False)

if 0:
    
    #create columns GTVp_Vol, GTVp_SUV, GTVp_Count, GTVn_Vol, GTVn_SUV, GTVn_Count,, total_volume, number_of_components
    #description:
    #column names in the csv file Unnamed: 0	Iter	Hospital	Patient	Labels	CT_Shape	CT_Spacing	Brain Threshold (SUV)	Mean SUV
    #GTVp_Vol= key 1 in the Labels column
    #GTVp_SUV= key 1 in the Mean SUV column
    #GTVp_Count= 0 if key 1 is not present in the Labels column, 1 if key 1 is present in the Labels column
    #GTVn_Vol= key 2 in the Labels column
    #GTVn_SUV= key 2 in the Mean SUV column
    #GTVn_Count= number of elements in the array of key 2.1 in the Labels column
    #total_volume= GTVp_Vol + GTVn_Vol
    #number_of_components= gtvp_count + gtvn_count
    # Convert 'Labels' and 'Mean SUV' columns to dictionaries
    df['Labels'] = df['Labels'].apply(ast.literal_eval)
    df['Mean SUV'] = df['Mean SUV'].apply(ast.literal_eval)

    # Create new columns based on 'Labels' and 'Mean SUV' columns
    df['GTVp_Vol'] = df['Labels'].apply(lambda x: x.get(1, 0))
    df['GTVp_SUV'] = df['Mean SUV'].apply(lambda x: x.get(1, 0))
    df['GTVp_Count'] = df['Labels'].apply(lambda x: 1 if 1 in x else 0)
    df['GTVn_Vol'] = df['Labels'].apply(lambda x: x.get(2, 0))
    df['GTVn_SUV'] = df['Mean SUV'].apply(lambda x: x.get(2, 0))
    df['GTVn_Count'] = df['Labels'].apply(lambda x: len(x.get(2.1, [])) if isinstance(x.get(2.1, []), list) else 0)
    df['total_volume'] = df['GTVp_Vol'] + df['GTVn_Vol']
    df['number_of_components'] = df['GTVp_Count'] + df['GTVn_Count']

    # Perform t-SNE
    tsne = TSNE(n_components=2, 
                #random_state=42,
                perplexity=12, 
                n_iter=1000, 
                #verbose=1
                )
    
    X = df[['GTVp_Vol', 'GTVp_SUV', 'GTVp_Count', 'GTVn_Vol', 'GTVn_SUV', 'GTVn_Count', 'total_volume', 'number_of_components']]
    X_embedded = tsne.fit_transform(X)
    df['x'] = X_embedded[:, 0]
    df['y'] = X_embedded[:, 1]

    X_Reduced = df[['x', 'y']]  
    # Determine the k-distance graph to help find an appropriate eps value
    neighbors = NearestNeighbors(n_neighbors=2)
    neighbors_fit = neighbors.fit(X_Reduced)
    distances, indices = neighbors_fit.kneighbors(X_Reduced)
    distances = np.sort(distances[:, 1], axis=0)
    #plt.clf()
    #plt.plot(distances)
    #plt.xlabel('Data Points sorted by distance')
    #plt.ylabel('2nd Nearest Neighbor Distance')
    #plt.title('k-distance Graph')
    #plt.show()

    # Adjust 
    # DBSCAN parameters based on k-distance graph
    eps = 6.5
    min_samples = 5  
    

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_Reduced)
    
    # Map the cluster labels to the desired format
    clusters = ["Cluster " + str(cluster+1) for cluster in clusters]
    
    df['dBScan'] = clusters
    wss = []
    K = range(1,12)
    for k in K:
        kmeanModel = KMeans(n_clusters=k)
        kmeanModel.fit(X_Reduced)
        wss.append(kmeanModel.inertia_)
    #plt.clf()
    #plt.figure(figsize=(16,8))
    #plt.plot(K, wss, 'bx-')
    #plt.xlabel('k')
    #plt.ylabel('Within-cluster sum of square')
    #plt.title('The Elbow Method showing the optimal k')
    #plt.show()

    # Existing code
    kmeans = KMeans(n_clusters=5, random_state=0,n_init=10).fit(X_Reduced)
    df['kMeans'] = kmeans.labels_
    
    # New code to rename labels
    label_dict = {i: f'Cluster {i+1}' for i in range(6)}
    df['kMeans'] = df['kMeans'].map(label_dict)



    # Save to CSV
    df.to_csv('output.csv', index=False)
    plt.clf()
    color_by = 'GTVn_Vol'# GTVp_Vol, GTVp_SUV, GTVp_Count, GTVn_Vol, GTVn_SUV, GTVn_Count,, total_volume, number_of_components
    cmap = plt.colormaps['Oranges']
    size_by = 'GTVp_Vol' # GTVp_Vol, GTVp_SUV, GTVp_Count, GTVn_Vol, GTVn_SUV, GTVn_Count,, total_volume, number_of_components
    #get max and min value from size column
    min_val = df[size_by].min()
    max_val = df[size_by].max()
    print("min and max value of size column")
    print(min_val, max_val)


    df['scaled_size'] = df[size_by].apply(scale_size, args=(min_val, max_val))
    size = df['scaled_size']
    #size = 100 * df[size_by] / df[size_by].max()

    # Normalize the color_by column to range between 0 and 1
    norm = plt.Normalize(df[color_by].min(), df[color_by].max())
    
    # Create a new figure and axes
    fig, ax = plt.subplots()
    
    # Plot the scatter plot
    scatter = ax.scatter(df['x'], df['y'], c=cmap(norm(df[color_by].values)), s=size, edgecolors='grey', alpha=0.7)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Scatter Plot')
    
    # Add a colorbar to the axes
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=color_by)
    
    # Add tooltips
    cursor = mplcursors.cursor(scatter, hover=True)
    cursor.connect("add", lambda sel: sel.annotation.set_text(df["Patient"].iloc[sel.target.index]))
    
    # Create legend for sizes
    sizes = [df[size_by].min(), df[size_by].median(), df[size_by].max()]  # Get representative sizes from your data
    
    labels = [str(s) for s in sizes]  # Convert sizes to string for labels
    points = [ax.scatter([], [], s=100*(s-min(sizes))/(max(sizes)-min(sizes)), edgecolors='black', facecolors='none', label=label) for s, label in zip(sizes, labels)]
    ax.legend(handles=points, title=size_by)

    #bottom of the plot write the perplexity
    plt.text(0.5, 0.01, 'Perplexity: '+str(tsne.perplexity), ha='center', va='center', transform=ax.transAxes)
    
    plt.show()
    #save the plot as an image in the current folder

    plt.savefig('scatter_plot_points.png')

if 1:

    # read the output.csv file
    df = pd.read_csv('output.csv')

    #reinitialize plt
    plt.clf()

    #plot a scatterplot with columns x and y and color by either dBScan or kMeans
    #dBScan or kMeans
    #color_by = 'kMeans'
    color_by= 'dBScan' 

    
    
    # Define a colormap
    colors = ['red', 'green', 'blue', 'yellow', 'purple']  # Add more colors if you have more categories
    cmap = ListedColormap(colors)
    
    # Create a dictionary to map cluster names to numbers
    cluster_mapping = {cluster: i for i, cluster in enumerate(df[color_by].unique())}
    
    # Map the cluster names in the DataFrame to numbers
    df['color_by_mapped'] = df[color_by].map(cluster_mapping)
    
    # Use the mapped column for color
    plt.scatter(df['x'], df['y'], c=df['color_by_mapped'], cmap=cmap)
    
    # Create a legend
    patches = [mpatches.Patch(color=color, label=cluster) for color, cluster in zip(colors, cluster_mapping)]
    plt.legend(handles=patches)
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Scatter plot with color by '+color_by)
    plt.show()
    
    #save the plot as an image in the current folder
    plt.savefig('scatter_plot_color.png')




