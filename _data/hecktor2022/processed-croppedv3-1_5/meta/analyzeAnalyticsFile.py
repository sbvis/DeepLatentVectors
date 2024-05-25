import pandas as pd
import ast
import matplotlib.pyplot as plt
import mplcursors
from sklearn.manifold import TSNE
from ipywidgets import interact, Dropdown
import ipywidgets as widgets
from IPython.display import display
import numpy as np
df = pd.read_csv("analytics_cropped_hecktor2022.csv")
def scale_size(val, minVal,maxVal):

    return 3000 * (val - minVal) / (maxVal - minVal)

if 0:
    df['Labels'] = df['Labels'].apply(ast.literal_eval)
    df['total_volume'] = df['Labels'].apply(lambda x: sum([x.get(key, 0) if not isinstance(x.get(key, 0), list) else sum(x.get(key, 0)) for key in [2, 1]]))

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

if 1:
    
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
    tsne = TSNE(n_components=2, random_state=42, perplexity=10, n_iter=1000, verbose=1)
    X = df[['GTVp_Vol', 'GTVp_SUV', 'GTVp_Count', 'GTVn_Vol', 'GTVn_SUV', 'GTVn_Count', 'total_volume', 'number_of_components']]
    X_embedded = tsne.fit_transform(X)
    df['x'] = X_embedded[:, 0]
    df['y'] = X_embedded[:, 1]

    # Save to CSV
    #df.to_csv('output.csv', index=False)

    color_by = 'GTVn_Vol'# GTVp_Vol, GTVp_SUV, GTVp_Count, GTVn_Vol, GTVn_SUV, GTVn_Count,, total_volume, number_of_components
    cmap = plt.cm.get_cmap('Oranges')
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
    
    plt.show()


