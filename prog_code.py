#!/usr/bin/env python
# coding: utf-8
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns


# Now is the time to normalize and scale the train dataset
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from pandas.api.types import is_string_dtype, is_object_dtype, is_numeric_dtype
#from keras.utils import np_utils
import category_encoders as ce
from sklearn.feature_selection import SelectPercentile
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import sklearn.metrics as metrics
from sklearn.feature_selection import chi2
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV

from sklearn import preprocessing 
from keras.models import Sequential
from keras.layers import Dense
from tensorflow import keras
from pylab import rcParams


from datetime import datetime 
from tqdm import tqdm
from sklearn.preprocessing import PowerTransformer
import umap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy import stats

from sklearn.cluster import KMeans

from lightgbm import LGBMClassifier
import shap
from sklearn.model_selection import cross_val_score

import warnings
warnings.filterwarnings("ignore")


def msgDesc(msg):
    print()
    print(msg)
    print("\t", "**********" * 3)
def msgInfo(msg):
    print("\n\t", msg)
    print()



msgInfo("Loading dataset..")
# A function to load the dataset
def load_dataset():
    path_to_csv = "data/customer-events.csv"
    return pd.read_csv(path_to_csv)


#dframe, test = divide_dataset(load_dataset())
dframe = load_dataset()
dframe = dframe.iloc[:2000].copy()   # took just a slide from the whole dataset

print("Dataset loaded")


msg ="Time to understand the dataset. Exploring it will give us a more meaningful \ninformation that will help us decide how we could used analyse it."
msgDesc(msg)

msg='info() on the dataset provides us with some information about the data type of the columns'
msgInfo(msg)
print(dframe.info())



msgInfo("Raw dataset Describ() method.")
print(dframe.describe())

msgDesc("looking at the missing data out of 2000 samples.all the data that were assign NaN are missing data.")
print(dframe.isnull().sum())


print(dframe['event_type'].value_counts())


print(dframe.hist())

msgInfo("Scatter Plotting on the raw dataset")
dframe.plot(kind="scatter", x="price", y="event_type")


dframe.plot(kind="scatter", x="category_id", y="event_type")




dframe.drop_duplicates()
print(dframe.info())



msgInfo("Dataset preprocessing")

data = dframe.copy()

label_class_name = data["event_type"].unique()

y_label = data["event_type"].copy()
label_class_number = LabelEncoder().fit_transform(label_class_name)

y_label = pd.DataFrame(LabelEncoder().fit_transform(y_label))

data = data.drop(columns=["event_type"])



# Function to separate the categorical and numerical data.
def cat_num(x_features):
    df = x_features
    num_attr = []
    cat_attr = []
    for i in range(len(df.columns)):
        if  is_numeric_dtype(df[df.columns[i]]) is True:
            num_attr.append(df.columns[i])
        else:
            cat_attr.append(df.columns[i])
    return cat_attr, num_attr


print(label_class_name)
print(label_class_number)


data.head(3) 


def encode_data(df, drop_list):
    cat_attr, num_attr = cat_num(df)
    df_num = df[num_attr]
    df_cat = df[cat_attr]
    
    #creating a pipeline for the numerical attrib
    num_transf = [('imputer', SimpleImputer(strategy="constant", fill_value=0)), ('standard_scaler', StandardScaler())]
    num_pipeline= Pipeline(num_transf)
    
    full_pipeline = ColumnTransformer(
            [('numerical', num_pipeline, num_attr),('categorical', OneHotEncoder(), cat_attr), ('drop', 'drop', drop_list)],
            remainder = 'passthrough'
        )
    df_transf = full_pipeline.fit_transform(df)
    return df_transf 



x_features = encode_data(data, ['event_time', 'user_session', 'user_id'])

x_features.shape

label_class_number


# Now it is time to divide our dframe into the train and test set
x_train, x_test, y_train, y_test = train_test_split(x_features, y_label, test_size=0.3, stratify=y_label,  random_state=1)



x_train.shape



msgInfo("*********************  Randome Forest Classifier   ******************")

print("Building the model with some basic and default parameters values")

rfc_m = RandomForestClassifier(verbose=0, random_state=0)

rfc_m.fit(x_train, y_train)


print("model score: %.3f" % rfc_m.score(x_test, y_test))

y_pred = rfc_m.predict(x_test)

print("RandomForestClassifier Accuracy: %.7f" % accuracy_score(y_test, y_pred))


print("Searching for best parameters values")
from sklearn.model_selection import GridSearchCV
param_grid = [
     {"n_estimators" : [4, 10, 20, 30], "max_features": [2, 4, 6, 8, 10]}
    ]

rdf_cl = RandomForestClassifier(random_state=42)
rdf_grid_search = GridSearchCV(rdf_cl, param_grid, cv=5, scoring="accuracy" )
rdf_grid_search.fit(x_train, y_train)



print("printing out the best parameters values")
print(rdf_grid_search.best_params_)



#fit the model, predict and get the accuracy 
rfc_m = RandomForestClassifier(n_estimators=30, max_features=8, verbose=0, random_state=0)
rfc_m.fit(x_train, y_train)
y_pred = rfc_m.predict(x_test)
rdf_accuracy = accuracy_score(y_test, y_pred)
print("RandomForestClassifier Accuracy: %.3f" % rdf_accuracy)



msgInfo("*********************  MLPClassifier   ******************")

print("To apply the MLPClassifier with the basic and default parameters")
mlp = MLPClassifier(hidden_layer_sizes=(20, 15, 10), activation="logistic", random_state=0)
mlp.fit(x_train, y_train)
y_pred = mlp.predict(x_test)
print("MLPClassisifier Acuracy: %.3f" % accuracy_score(y_test, y_pred))


#searching for the best parameters
print("Searching for the best parameters..")
param_grid = {
    "activation" : ['identity', 'relu', 'tanh', 'logistic'], 
    "solver": ['adam','sgd'],
    'learning_rate':['constant', 'adaptive']
    }
    
mlp_cl = MLPClassifier(hidden_layer_sizes=(20, 15, 10), random_state=42)
mlp_grid_search = GridSearchCV(mlp_cl,param_grid, cv=5, scoring="accuracy" )
mlp_grid_search.fit(x_train, y_train)


print("best parameters form MLP Classifier")
print(mlp_grid_search.best_params_)


#Applying best parameters to the  MLPClassifier
print("Applying the best parameters..")
mlp = MLPClassifier(
    hidden_layer_sizes=(20, 15, 10),
    activation="identity",
    learning_rate='constant',
    solver="adam",
    random_state=0
    )

mlp.fit(x_train, y_train)
y_pred = mlp.predict(x_test)
mlp_accuracy = accuracy_score(y_test, y_pred)
print("MLPClassisifier Acuracy: %.3f" % mlp_accuracy)



msgInfo('*********************   K-Means Cluster   **************************')


data = dframe.copy()
sns.pairplot(data.drop(["event_time", "category_code", "user_session", "user_id"], axis=1), hue='event_type');


data = data.drop(["event_time", "category_code", "user_session", "user_id"], axis=1)
target = LabelEncoder().fit_transform(data["event_type"])
data = data.drop("event_type", axis=1)
data["brand"] = LabelEncoder().fit_transform(data["brand"])

#Pre-processing
for c in data.columns:
    pt = PowerTransformer()
    data.loc[:, c] = pt.fit_transform(np.array(data[c]).reshape(-1, 1))
    
data["target"] = pd.DataFrame(target)
print(data.head())


# Embedding 
reducer = umap.UMAP(random_state=42)
reducer.fit(data)
embedding = reducer.transform(data)
plt.scatter(embedding[:, 0], embedding[:, 1], c=data.target, cmap='Spectral', s=5)

plt.gca().set_aspect('equal', 'datalim')
plt.colorbar(boundaries=np.arange(11)-0.5).set_ticks(np.arange(10))
plt.title('cart:0, purchase:1, remove_from_cart:2, view:3 ', fontsize=10);

 
print('OPTIONAL: Elbow plot with inertia')
msgInfo('Elbow method to choose the optimal number of clusters')
sse = {}
for k in tqdm(range(2, 50)):
    kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto", max_iter=200).fit(data)
    sse[k] = kmeans.inertia_ # Inertia: Sum of distances of samples to their closest cluster center
    
fig = go.Figure(data=go.Scatter(x=list(sse.keys()), y=list(sse.values())))
fig.show()


#Actual Clustering
kmeans = KMeans(n_clusters=10, random_state=42, n_init='auto').fit(data)
kmeans_labels = kmeans.labels_
  
print("Kmeans Labels: ", kmeans_labels)

# K-Means Evaluation
msgInfo("K-Means Evaluation")
fig, ax = plt.subplots()
fig.set_size_inches((20, 10))
scatter = ax.scatter(embedding[:, 0], embedding[:, 1], s=2, c=kmeans_labels, cmap='tab20b', alpha=1.0)

# produce a legend with the unique colors from the scatter
legend1 = ax.legend(*scatter.legend_elements(num=15), loc="lower left", title="Classes")
ax.add_artist(legend1)



#Setting the objects to category 
lgbm_data = dframe.copy()
for c in lgbm_data.select_dtypes(include='object'):
    lgbm_data[c] = lgbm_data[c].astype('category')

#KMeans clusters
clf_km = LGBMClassifier(colsample_bytree=0.8)
cv_scores_km = cross_val_score(clf_km, lgbm_data, kmeans_labels, scoring='f1_weighted')
print(f'CV F1 score for K-Means clusters is %.4f' % np.mean(cv_scores_km))



# A CV score for K-means is 0.986 which means that the customers are grouped in meaningful and distinguishable clusters.
# Now, let’s see the feature importances to determine if the classifier has used all the information available to it.


print("Printing out the K-means Sihlouette score")
from sklearn.metrics import silhouette_score
s_score = silhouette_score(data, kmeans.predict(data))
kmean_accuracy = s_score
print("Kmeans Sihlouette_score : %.4f" % s_score)



print("***"*20)
print(" \n\t ** Evaluation ** \n")
print("* Random Forest Accuracy: %.4f" % rdf_accuracy)
print("* MultiLayer Perceptron Accuracy: %.4f" % mlp_accuracy)
print("* K-Means Sihlouette Score Accuracy: %.4f" % kmean_accuracy)
print()
print("***"*20)



