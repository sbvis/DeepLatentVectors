import pandas as pd

group_mapping = {
    "CHUM": 1,
    "CHUP": 2,
    "CHUS": 3,
    "CHUV": 4,
    "MDA": 5,
    "HGJ": 6,
    ' CHUM': 1,
    ' CHUP': 2,
    ' CHUS': 3,
    ' CHUV': 4,
    ' MDA': 5,
    
    ' HGJ': 6,

}

def read_save_csv(file):
    df = pd.read_csv(file + ".csv", header=None, dtype=str, low_memory=False)
    
    df.fillna(-1, inplace=True)  # Fill NaN values in the entire DataFrame

    last_column = df.columns[-1]

    for idx, row in df.iterrows():
        value = row[last_column]  # Access the value from the last column
        vkey = value.split('-')[0]
        print(group_mapping[vkey])
        row[last_column] =group_mapping[vkey]

    df.to_csv(file + "_modifiedGroups.csv", index=False, header=False)

# Example usage
read_save_csv("original_embeddings")
read_save_csv("poisoned_embeddings")