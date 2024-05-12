import pandas as pd
import ast

df = pd.read_csv("analytics_cropped_hecktor2022.csv")

# Convert 'Labels' column from string to dictionary
df['Labels'] = df['Labels'].apply(ast.literal_eval)

# Create 'total_volume' column
df['total_volume'] = df['Labels'].apply(lambda x: sum([x.get(key, 0) if not isinstance(x.get(key, 0), list) else sum(x.get(key, 0)) for key in [2, 1]]))

# Create 'number_of_components' column
df['number_of_components'] = df['Labels'].apply(lambda x: (1 if 1 in x else 0) + len(x.get(2.1, [])))
# Export the DataFrame to a CSV file
#df.to_csv('output.csv', index=False)
import matplotlib.pyplot as plt

plt.scatter(df['total_volume'], df['number_of_components'])
plt.xlabel('Total Tumor Volume')
plt.ylabel('Number of Components')
plt.title('Scatter plot: Total Tumor vs Number of Components')

# Save the plot as an image in the current folder
plt.savefig('scatter_plot.png')

#plt.show()