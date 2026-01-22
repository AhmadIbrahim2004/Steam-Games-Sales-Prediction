import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pickle
from sklearn.feature_selection import (
    RFECV, SelectKBest, f_classif, mutual_info_classif, RFE, chi2
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

###################Functions
def clean_release_date(df):

    # 1. Handle potential 'Coming Soon' or similar strings
    df['release_date'] = df['release_date'].astype(str).str.replace(
        'Coming soon', '2025', regex=False  # Or a future placeholder year
    ).str.replace(
        'To be announced', '2025', regex=False # Or another placeholder
    )

    # 2. Extract year if it's in a 'Q1 2023' format
    def extract_year_from_quarter(date_str):
        if isinstance(date_str, str) and date_str.startswith('Q') and len(date_str.split()) == 2:
            return date_str.split()[1]
        return date_str

    df['release_date'] = df['release_date'].apply(extract_year_from_quarter)

        # 1. Convert to datetime (handling errors as 'NaT' if invalid)
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')

    # 2. Extract the year from release_date and convert it to integer
    df['release_date_year'] = 2025 - df['release_date'].dt.year 

    # 3. Fill missing values in release_date_year with the mean
    year_mean = df['release_date_year'].mean()
    
    # Fill NaNs with the mean year
    df['release_date_year'] = df['release_date_year'].fillna(year_mean).astype(int)
    dict_means['release_date_year']=year_mean
    ###save mean year
    return df
#######################Save with pickles
dict_modes={}
dict_means={}
######################

ibg= pd.read_csv(r"D:\SteamGamesData - Sales (M2)\SteamGamesData - Sales (M2)\\Milestone 2\info_base_games.csv",low_memory=False)
demos=pd.read_csv(r"D:\SteamGamesData - Sales (M2)\SteamGamesData - Sales (M2)\\Milestone 2\demos.csv")
dlcs=pd.read_csv(r"D:\SteamGamesData - Sales (M2)\SteamGamesData - Sales (M2)\\Milestone 2\dlcs.csv")
gsg=pd.read_csv(r"D:\SteamGamesData - Sales (M2)\SteamGamesData - Sales (M2)\\Milestone 2\ms2_gamalytic_steam_games.csv")



######### make in every csv the id name the same as gsg
ibg.rename(columns={'appid':'steamId'},inplace=True)
demos.rename(columns={'full_game_appid':'steamId'},inplace=True)
dlcs.rename(columns={'base_appid':'steamId'},inplace=True)


########## make same type for merging to work
gsg['steamId'] = gsg['steamId'].astype(str)
ibg['steamId'] = ibg['steamId'].astype(str)
dlcs['steamId'] = dlcs['steamId'].astype(str)
demos['steamId'] = demos['steamId'].astype(str)

############# merge
merged = gsg.merge(ibg, on='steamId', how='left')
merged = merged.merge(dlcs, on='steamId', how='left')
merged = merged.merge(demos, on='steamId', how='left')


X = merged.drop(columns=['copiesSold'])
y = merged['copiesSold']

# Split 80 20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


##Work on X_train
###########work normally like this (but save everything using pickles and dictionaries)
##Feature engineering
# Scale,normalize,one hot encode 
##Feature selection 
##train model




##apply everything used in training in testing 
# (if used one hot encoding then save it in pickle and apply it)
# (if filled mean using a value for a column named x make dictionary and inside it write x:mean then fill it in test)
# if(we choosed a*b and a+c columns in feature selection then add a*b and a+c in test)
##predict test using saved model above







#Basic Checks of merged data
###################################

missing = X_train.isnull().sum()
print("Missing values per column:")
print(missing)
#############################

duplicates = X_train.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")
############################

nulls = X_train.isna().sum()
print("Null values per column:")
print(nulls)



##drop unmeaningful columns after merge
X_train = X_train.drop(columns=['dlc_appid', 'name_y','Unnamed: 0','demo_appid','name','steamId','name_x'])

##drop very high missing values columns (won't benefit us in training)
X_train = X_train.drop(columns=['metacritic','aiContent'])


X_train['achievements_total'] = pd.to_numeric(X_train['achievements_total'], errors='coerce')



##############################################################

print(X_train.head())  # First 5 rows
print(X_train.tail())  # Last 5 rows


print(X_train.dtypes)
################Fill nulls

list_of_columns_that_have_missing_categorical=['publisherClass','steam_achievements','steam_trading_cards','workshop_support','genres','supported_platforms']
list_of_columns_that_have_missing_numerical=['price','reviewScore','achievements_total']

list_of_categorical_columns=list_of_columns_that_have_missing_categorical
list_of_current_numerical_columns=list_of_columns_that_have_missing_numerical



for col in list_of_columns_that_have_missing_categorical:
    mode=  X_train[col].mode()[0] 
    X_train[col] = X_train[col].fillna(mode)
    dict_modes[col]=mode


for col in list_of_columns_that_have_missing_numerical:
    mean= X_train[col].mean()
    X_train[col] = X_train[col].fillna(mean)
    
    dict_means[col]=mean

with open(r'D:\MS2_ML_FINAL_#\dictionaries.pkl', 'wb') as f:
    pickle.dump({'modes': dict_modes, 'means': dict_means}, f)

##########################################
#price	publisherClass	reviewScore	steam_achievements	steam_trading_cards	workshop_support	genres	achievements_total	release_date	supported_platforms

##work with date column
X_train=clean_release_date(X_train)



X_train = X_train.drop('release_date', axis=1)


##feature engineering
X_train["Price*review"]=(X_train['price']+1) * (X_train['reviewScore']+1)
X_train["Price+review"]=(X_train['price']+1)+(X_train['reviewScore'] + 1)

X_train["Price*Review*release"]=(X_train['price']+1)* (X_train['reviewScore']+1)*(X_train['release_date_year']+1)

X_train["achievements*review"]=(X_train['price']+1)* (X_train['reviewScore']+1)

X_train["Price*Achievements"] =(X_train['price']+1) *(X_train['achievements_total']+1)
X_train["Price+Achievements"] =(X_train['price']+1) + (X_train['achievements_total']+1)

X_train["Price*ReviewScore*Achievements"] = (X_train['price']+1) *  (X_train['reviewScore']+1) * (X_train['achievements_total']+1)
X_train["Price+ReviewScore+Achievements"] = (X_train['price'] + 1) + (X_train['reviewScore']+1) + (X_train['achievements_total']+1)
X_train["Price*ReviewScore+Achievements"] = (X_train['price']+1)  *(X_train['reviewScore']+1) + (X_train['achievements_total']+1)







new_columns = [
    "Price*review", "Price+review", "Price*Review*release", "achievements*review",
    "Price*Achievements", "Price+Achievements",
    "Price*ReviewScore*Achievements", "Price+ReviewScore+Achievements", "Price*ReviewScore+Achievements"
]

list_of_current_numerical_columns.extend(new_columns)
list_of_current_numerical_columns.append('release_date_year')


scaler = MinMaxScaler()


old_shape = X_train[list_of_current_numerical_columns].shape 

X_train[list_of_current_numerical_columns] = scaler.fit_transform(X_train[list_of_current_numerical_columns].to_numpy().reshape(-1,1)).reshape(old_shape)
with open(r'D:\MS2_ML_FINAL_#\scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

##save scaler



X_train_scaled=X_train
# Step 4: Concatenate the scaled DataFrame with the remaining features
#X_train_scaled = pd.concat([scaled_features_df, X_train_scaled], axis=1)


# X_train_scaled_encoded = pd.get_dummies(X_train_scaled, columns=list_of_categorical_columns)





###############Next
##one hot encode categorical

#turn true false to 0
bool_columns = ["steam_achievements", "steam_trading_cards", "workshop_support"]
X_train_scaled[bool_columns] = X_train_scaled[bool_columns].astype(int)



###################






# Apply pd.get_dummies to one-hot encode the 'publisherClass' column
publisher_dummies = pd.get_dummies(X_train_scaled['publisherClass'])



# Drop the original 'publisherClass' column and concatenate the new dummy columns
X_train_scaled.drop('publisherClass', axis=1,inplace=True)
X_train_scaled = pd.concat([X_train_scaled,publisher_dummies], axis=1)

X_train_scaled = X_train_scaled.rename(columns={'Indie': 'publisher_Indie'})



bool_columns = ["publisher_Indie", "Hobbyist", "AA",'AAA']
X_train_scaled[bool_columns] = X_train_scaled[bool_columns].astype(int)

#################################################Genres


genres_dummies = X_train_scaled['genres'].str.get_dummies(sep=', ')
X_train_scaled.drop('genres', axis=1,inplace=True)
X_train_scaled = pd.concat([X_train_scaled,genres_dummies], axis=1)
################################


# Convert 'supported_platforms' to platform-specific binary columns

X_train_scaled['windows'] = X_train_scaled['supported_platforms'].apply(lambda x: 1 if 'windows' in x else 0)
X_train_scaled['mac'] = X_train_scaled['supported_platforms'].apply(lambda x: 1 if 'mac' in x else 0)
X_train_scaled['linux'] = X_train_scaled['supported_platforms'].apply(lambda x: 1 if 'linux' in x else 0)

# Drop the 'supported_platforms' column after processing
X_train_scaled = X_train_scaled.drop('supported_platforms', axis=1)




X_train_scaled_encoded=X_train_scaled
################feature selection
# Use a linear kernel for SVM (required for feature importance)





###numerical list
specific_cols = ['price', 'reviewScore']  
range_cols = X_train_scaled_encoded.loc[:, 'achievements_total':'Price*ReviewScore+Achievements'].columns
all_cols = specific_cols + list(range_cols)

X_numerical = X_train_scaled_encoded[all_cols]






###categorical list
base_cols = ['steam_achievements', 'steam_trading_cards', 'workshop_support']
additional_cols = X_train_scaled_encoded.loc[:, 'AA':].columns.tolist()
cat_cols = base_cols + additional_cols
X_categorical = X_train_scaled_encoded[cat_cols]



##chi
selector = SelectKBest(chi2, k=9)
selector.fit(X_categorical, y_train)

# Get selected feature names
selected_cat_features = X_categorical.columns[selector.get_support()]
print("Top 10 Categorical Features (Chi²):")
print(selected_cat_features.tolist())

best_num_list=selected_cat_features.tolist()


##mutual
selector = SelectKBest(f_classif, k=9)
selector.fit(X_numerical, y_train)


# Get selected feature names
selected_num_features = X_numerical.columns[selector.get_support()]
print("\nTop 10 Numerical Features (f_classif):")
print(selected_num_features.tolist())

best_numerical_last_list=selected_num_features.tolist()



best_cat_list=selected_num_features.tolist()

##combine

mixed_best_list = best_num_list + best_cat_list






#############
# Split training data into train and validation sets
# Split full encoded data and labels into train/validation sets
"""
X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train_scaled_encoded, y_train, test_size=0.2, random_state=42
)

max_k = min(13, len(best_num_list))  # max k can't exceed available features
results = {}

# For SelectKBest, we need the numerical features only — so extract from X_train_scaled_encoded
# We'll fit SelectKBest on training subset only using numerical features in best_num_list
X_numerical_train = X_train_sub[best_num_list]

for k in range(1, max_k + 1):
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_numerical_train, y_train_sub)

    selected_features = X_numerical_train.columns[selector.get_support()]
    selected_features_list = selected_features.tolist()

    # Use selected features from the full encoded train/val split
    X_train_feat = X_train_sub[selected_features_list]
    X_val_feat = X_val[selected_features_list]

    # Train SVM and evaluate
    svm = SVC()
    svm.fit(X_train_feat, y_train_sub)

    preds = svm.predict(X_val_feat)
    acc = accuracy_score(y_val, preds)

    print(f"k={k}, Accuracy: {acc:.4f}")
    results[k] = acc

# Best k and accuracy
best_k = max(results, key=results.get)
print(f"\n✅ Best k: {best_k} with accuracy: {results[best_k]:.4f}")
######
"""






best_features=X_train_scaled_encoded[best_numerical_last_list]

with open(r'D:\MS2_ML_FINAL_#\best_features.pkl', 'wb') as f:
    pickle.dump(best_features, f)




#####replace comments below




##mahmoud ->fit and save all other models
# svm.fit(best_features, y_train)

# with open(r'C:\Users\LoudHoka2004\Desktop\my college\Machine Project\svm_model.pkl', 'wb') as f:
#     pickle.dump(svm, f)




#knn.fit(best_features, y_train)

#with open(r'D:\MS2_ML_FINAL_#\knn_model.pkl', 'wb') as f:
 #   pickle.dump(svm, f)


















###

###########################check
X_train_scaled_encoded.to_csv(r"x_train.csv", index=False)














###################################################################################################################X test preprocessing

##drop unmeaningful columns after merge
X_test = X_test.drop(columns=['dlc_appid', 'name_y','Unnamed: 0','demo_appid','name','steamId','name_x'])

##drop very high missing values columns (won't benefit us in training)
X_test = X_test.drop(columns=['metacritic','aiContent'])


X_test['achievements_total'] = pd.to_numeric(X_test['achievements_total'], errors='coerce')



##############################################################

print(X_test.head())  # First 5 rows
print(X_test.tail())  # Last 5 rows


print(X_test.dtypes)
################Fill nulls

list_of_columns_that_have_missing_categorical=['publisherClass','steam_achievements','steam_trading_cards','workshop_support','genres','supported_platforms']
list_of_columns_that_have_missing_numerical=['price','reviewScore','achievements_total']

list_of_categorical_columns=list_of_columns_that_have_missing_categorical
list_of_current_numerical_columns=list_of_columns_that_have_missing_numerical



for col in list_of_columns_that_have_missing_categorical:
    mode=  dict_modes[col]
    X_test[col] = X_test[col].fillna(mode)
   


for col in list_of_columns_that_have_missing_numerical:
    mean= dict_means[col]
    X_test[col] = X_test[col].fillna(mean)
    




##########################################
#price	publisherClass	reviewScore	steam_achievements	steam_trading_cards	workshop_support	genres	achievements_total	release_date	supported_platforms

##work with date column
X_test=clean_release_date(X_test)



X_test = X_test.drop('release_date', axis=1)


##feature engineering
X_test["Price*review"]=(X_test['price']+1) * (X_test['reviewScore']+1)
X_test["Price+review"]=(X_test['price']+1)+(X_test['reviewScore'] + 1)

X_test["Price*Review*release"]=(X_test['price']+1)* (X_test['reviewScore']+1)*(X_test['release_date_year']+1)

X_test["achievements*review"]=(X_test['price']+1)* (X_test['reviewScore']+1)

X_test["Price*Achievements"] =(X_test['price']+1) *(X_test['achievements_total']+1)
X_test["Price+Achievements"] =(X_test['price']+1) + (X_test['achievements_total']+1)

X_test["Price*ReviewScore*Achievements"] = (X_test['price']+1) *  (X_test['reviewScore']+1) * (X_test['achievements_total']+1)
X_test["Price+ReviewScore+Achievements"] = (X_test['price'] + 1) + (X_test['reviewScore']+1) + (X_test['achievements_total']+1)
X_test["Price*ReviewScore+Achievements"] = (X_test['price']+1)  *(X_test['reviewScore']+1) + (X_test['achievements_total']+1)







new_columns = [
    "Price*review", "Price+review", "Price*Review*release", "achievements*review",
    "Price*Achievements", "Price+Achievements",
    "Price*ReviewScore*Achievements", "Price+ReviewScore+Achievements", "Price*ReviewScore+Achievements"
]

list_of_current_numerical_columns.extend(new_columns)
list_of_current_numerical_columns.append('release_date_year')





old_shape = X_test[list_of_current_numerical_columns].shape 

X_test[list_of_current_numerical_columns] = scaler.transform(X_test[list_of_current_numerical_columns].to_numpy().reshape(-1,1)).reshape(old_shape)






X_test_scaled=X_test
# Step 4: Concatenate the scaled DataFrame with the remaining features
#X_train_scaled = pd.concat([scaled_features_df, X_train_scaled], axis=1)


# X_train_scaled_encoded = pd.get_dummies(X_train_scaled, columns=list_of_categorical_columns)





###############Next
##one hot encode categorical

#turn true false to 0
bool_columns = ["steam_achievements", "steam_trading_cards", "workshop_support"]
X_test_scaled[bool_columns] = X_test_scaled[bool_columns].astype(int)



###################






# Apply pd.get_dummies to one-hot encode the 'publisherClass' column
publisher_dummies = pd.get_dummies(X_test_scaled['publisherClass'])



# Drop the original 'publisherClass' column and concatenate the new dummy columns
X_test_scaled.drop('publisherClass', axis=1,inplace=True)
X_test_scaled = pd.concat([X_test_scaled,publisher_dummies], axis=1)

X_test_scaled = X_test_scaled.rename(columns={'Indie': 'publisher_Indie'})



bool_columns = ["publisher_Indie", "Hobbyist", "AA",'AAA']
X_test_scaled[bool_columns] = X_test_scaled[bool_columns].astype(int)

#################################################Genres


genres_dummies = X_test_scaled['genres'].str.get_dummies(sep=', ')
X_test_scaled.drop('genres', axis=1,inplace=True)
X_test_scaled = pd.concat([X_test_scaled,genres_dummies], axis=1)
################################

# Convert 'supported_platforms' to platform-specific binary columns

X_test_scaled['windows'] = X_test_scaled['supported_platforms'].apply(lambda x: 1 if 'windows' in x else 0)
X_test_scaled['mac'] = X_test_scaled['supported_platforms'].apply(lambda x: 1 if 'mac' in x else 0)
X_test_scaled['linux'] = X_test_scaled['supported_platforms'].apply(lambda x: 1 if 'linux' in x else 0)

# Drop the 'supported_platforms' column after processing
X_test_scaled = X_test_scaled.drop('supported_platforms', axis=1)




X_test_scaled_encoded=X_test_scaled
best_features_xtrain=X_train_scaled_encoded[best_numerical_last_list]
best_features_xtest=X_test_scaled_encoded[best_numerical_last_list]




# --------- KNN Models ---------
# KNN 1
knn1 = KNeighborsClassifier(n_neighbors=3, weights='uniform')
start_train = time.time()
knn1.fit(best_features_xtrain, y_train)
end_train = time.time()
train_time_knn1 = end_train - start_train

start_test = time.time()
y_pred1 = knn1.predict(best_features_xtest)
end_test = time.time()
test_time_knn1 = end_test - start_test

acc1 = accuracy_score(y_test, y_pred1)
print(f"KNN1 - Train time: {train_time_knn1:.4f}s, Test time: {test_time_knn1:.4f}s, Accuracy: {acc1:.4f}")
##saving Model:

with open(r'D:\MS2_ML_FINAL_#\knn1.pkl', 'wb') as f:
    pickle.dump(knn1, f)

# KNN 2
knn2 = KNeighborsClassifier(n_neighbors=5, weights='distance')
start_train = time.time()
knn2.fit(best_features_xtrain, y_train)
end_train = time.time()
train_time_knn2 = end_train - start_train

start_test = time.time()
y_pred2 = knn2.predict(best_features_xtest)
end_test = time.time()
test_time_knn2 = end_test - start_test

acc2 = accuracy_score(y_test, y_pred2)
print(f"KNN2 - Train time: {train_time_knn2:.4f}s, Test time: {test_time_knn2:.4f}s, Accuracy: {acc2:.4f}")
##saving Model:

with open(r'D:\MS2_ML_FINAL_#\knn2.pkl', 'wb') as f:
    pickle.dump(knn2, f)

# KNN 3
knn3 = KNeighborsClassifier(n_neighbors=100, weights='distance')
start_train = time.time()
knn3.fit(best_features_xtrain, y_train)
end_train = time.time()
train_time_knn3 = end_train - start_train

start_test = time.time()
y_pred3 = knn3.predict(best_features_xtest)
end_test = time.time()
test_time_knn3 = end_test - start_test

acc3 = accuracy_score(y_test, y_pred3)
print(f"KNN3 - Train time: {train_time_knn3:.4f}s, Test time: {test_time_knn3:.4f}s, Accuracy: {acc3:.4f}")

#saving model:

with open(r'D:\MS2_ML_FINAL_#\knn3.pkl', 'wb') as f:
    pickle.dump(knn3, f)

# --------- Logistic Regression with Grid Search ---------
param_grid = {
    'C': [0.01, 0.1, 1.0, 10.0],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear', 'saga']
}

logreg = LogisticRegression(random_state=42, max_iter=1000)
grid_search = GridSearchCV(logreg, param_grid, cv=5, n_jobs=-1, scoring='accuracy')

start_train = time.time()
grid_search.fit(best_features_xtrain, y_train)
end_train = time.time()
train_time_logreg = end_train - start_train

best_logreg = grid_search.best_estimator_

start_test = time.time()
y_pred_logreg = best_logreg.predict(best_features_xtest)
end_test = time.time()
test_time_logreg = end_test - start_test

acc_logreg = accuracy_score(y_test, y_pred_logreg)
print(f"Logistic Regression - Train time: {train_time_logreg:.4f}s, Test time: {test_time_logreg:.4f}s")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Accuracy: {acc_logreg:.4f}")

##saving Model:

with open(r'D:\MS2_ML_FINAL_#\logreg_best.pkl', 'wb') as f:
    pickle.dump(best_logreg, f)

# --------- Random Forest Models ---------
# RF 1
rf1 = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
start_train = time.time()
rf1.fit(best_features_xtrain, y_train)
end_train = time.time()
train_time_rf1 = end_train - start_train

start_test = time.time()
y_pred_rf1 = rf1.predict(best_features_xtest)
end_test = time.time()
test_time_rf1 = end_test - start_test

acc_rf1 = accuracy_score(y_test, y_pred_rf1)
print(f"RF1 - Train time: {train_time_rf1:.4f}s, Test time: {test_time_rf1:.4f}s, Accuracy: {acc_rf1:.4f}")

##saving Model:
with open(r'D:\MS2_ML_FINAL_#\rf1_model.pkl', 'wb') as f:
    pickle.dump(rf1, f)


# RF 2
rf2 = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)
start_train = time.time()
rf2.fit(best_features_xtrain, y_train)
end_train = time.time()
train_time_rf2 = end_train - start_train

start_test = time.time()
y_pred_rf2 = rf2.predict(best_features_xtest)
end_test = time.time()
test_time_rf2 = end_test - start_test

acc_rf2 = accuracy_score(y_test, y_pred_rf2)
print(f"RF2 - Train time: {train_time_rf2:.4f}s, Test time: {test_time_rf2:.4f}s, Accuracy: {acc_rf2:.4f}")

##saving Model:

with open(r'D:\MS2_ML_FINAL_#\rf2_model.pkl', 'wb') as f:
    pickle.dump(rf2, f)

rf3 = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

# Measure training time
start_train = time.time()
rf3.fit(best_features_xtrain, y_train)
end_train = time.time()
train_time_rf3 = end_train - start_train

# Measure prediction (test) time
start_test = time.time()
y_pred_rf3 = rf3.predict(best_features_xtest)
end_test = time.time()
test_time_rf3 = end_test - start_test

# Calculate accuracy
acc_rf3 = accuracy_score(y_test, y_pred_rf3)

print(f"RF Model 3 - n_estimators=150, max_depth=15, min_samples_split=5")
print(f"Accuracy: {acc_rf3:.4f}")
print(f"Training time: {train_time_rf3:.4f} seconds")
print(f"Prediction time: {test_time_rf3:.4f} seconds")

##saving Model:

with open(r'D:\MS2_ML_FINAL_#\rf3_model.pkl', 'wb') as f:
    pickle.dump(rf3, f)

# from sklearn.svm import SVC
# from sklearn.metrics import accuracy_score

# # Define three sets of hyperparameters for C and gamma
# svm_params = [
#     {'C': 0.1, 'gamma': 0.01, 'kernel': 'rbf'},
#     {'C': 1,   'gamma': 0.1,  'kernel': 'rbf'},
#     {'C': 10,  'gamma': 1,    'kernel': 'rbf'}
# ]

# for i, params in enumerate(svm_params, 1):
#     svm = SVC(C=params['C'], gamma=params['gamma'], kernel=params['kernel'], random_state=42)
#     svm.fit(best_features_xtrain, y_train)
    
#     y_pred = svm.predict(best_features_xtest)
#     acc = accuracy_score(y_test, y_pred)
    
#     print(f"SVM Model {i} - C: {params['C']}, gamma: {params['gamma']}, Test Accuracy: {acc:.4f}")




# Model names (labels)
models = [
    '1st KNN',
    '2ND KNN',
    '3rd KNN',
    'Logistic Regression(gridSearch)',
    '1st Random Forest',
    '2nd Random Forest',
    '3rd Random Forest'
]


# Corresponding accuracies (replace with your results)
accuracies = [
    acc1, acc2, acc3,
    acc_logreg,
    acc_rf1, acc_rf2, acc_rf3,
    
]

# Corresponding training times (seconds)
train_times = [
    train_time_knn1, train_time_knn2, train_time_knn3,
    train_time_logreg,
    train_time_rf1, train_time_rf2, train_time_rf3,
   
]

# Corresponding testing times (seconds)
test_times = [
    test_time_knn1, test_time_knn2, test_time_knn3,
    test_time_logreg,
    test_time_rf1, test_time_rf2, test_time_rf3,
    
]



x = np.arange(len(models))
width = 0.7

# Accuracy vs Model
plt.figure(figsize=(12, 6))
plt.bar(x, accuracies, width, color='skyblue')
plt.xticks(x, models, rotation=45, ha='right')
plt.ylabel('Accuracy')
plt.title('Accuracy vs Model')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Training Time vs Model
plt.figure(figsize=(12, 6))
plt.bar(x, train_times, width, color='lightgreen')
plt.xticks(x, models, rotation=45, ha='right')
plt.ylabel('Training Time (seconds)')
plt.title('Training Time vs Model')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Testing Time vs Model
plt.figure(figsize=(12, 6))
plt.bar(x, test_times, width, color='salmon')
plt.xticks(x, models, rotation=45, ha='right')
plt.ylabel('Testing Time (seconds)')
plt.title('Testing Time vs Model')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Prepare the dictionary
model_comparison_data = {
    'models': models,
    'accuracies': accuracies,
    'train_times': train_times,
    'test_times': test_times
}











# Save to a pickle file
with open(r'D:\MS2_ML_FINAL_#\model_comparison.pkl', 'wb') as f:
    pickle.dump(model_comparison_data, f)

print("Model comparison data saved successfully.")

###########################check

X_train_scaled_encoded.to_csv(r"x_test.csv", index=False)