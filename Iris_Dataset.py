

import pandas as pd
from sklearn.datasets import load_iris

# Loading the iris dataset
iris = load_iris()
iris_data = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_data['target'] = iris.target

# Setting to display all rows
pd.set_option('display.max_rows', None)  # None means no limit

# Displaying all rows of the dataset
print(iris_data)

iris_data.to_excel('iris_dataset_full.xlsx', index=False)