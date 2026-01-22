import pickle
from statistics import LinearRegression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFECV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, classification_report, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import RFE
from sklearn.svm import SVC
from sklearn.metrics import r2_score

##################
#load all pickles
with open(r'D:\MS1_ML_FINAL_#\dictionaries.pkl', 'rb') as f:
    data = pickle.load(f)

dict_modes = data['modes']
dict_means = data['means']



with open(r'D:\MS1_ML_FINAL_#\scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)


# Load Linear Regression model
with open(r'D:\MS1_ML_FINAL_#\linear_model.pkl', 'rb') as f:
    linear_model = pickle.load(f)

# Load Ridge Regression model
with open(r'D:\MS1_ML_FINAL_#\ridge_model.pkl', 'rb') as f:
    ridge_model = pickle.load(f)

# Load Random Forest model
with open(r'D:\MS1_ML_FINAL_#\rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f) 

with open(r'D:\MS1_ML_FINAL_#\best_features_list.pkl', 'rb') as f:
    best_features_list = pickle.load(f)

###################Functions


def clean_release_date(df):
    # 1. Handle potential 'Coming Soon' or similar strings
    df['release_date'] = df['release_date'].astype(str).str.replace(
        'Coming soon', '2025', regex=False  # Or a future placeholder year
    ).str.replace(
        'To be announced', '2025', regex=False  # Or another placeholder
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
    dict_means['release_date_year'] = year_mean
    ###save mean year
    return df



######################

ibg= pd.read_csv(r"D:\Steam Test - Sales\info_base_games.csv",low_memory=False)
demos=pd.read_csv(r"D:\Steam Test - Sales\demos.csv")
dlcs=pd.read_csv(r"D:\Steam Test - Sales\dlcs.csv")
gsg=pd.read_csv(r"D:\Steam Test - Sales\gamalytic_steam_games_reg.csv")

######### make in every csv the id name the same as gsg
ibg.rename(columns={'steam_appid':'steamId'},inplace=True)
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

X_test = merged.drop(columns=['copiesSold'])
Y_test = merged['copiesSold']

#Basic Checks of merged data
###################################

missing = X_test.isnull().sum()
print("Missing values per column:")
print(missing)
#############################

duplicates = X_test.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")
############################

nulls = X_test.isna().sum()
print("Null values per column:")
print(nulls)

##drop unmeaningful columns after merge
X_test = X_test.drop(columns=['dlc_appid', 'name_y','demo_appid','name','steamId','name_x'])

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




















###########################check
X_test_scaled_encoded.to_csv(r"D:\MS2_ML_FINAL_#\test_script.csv", index=False)




best_features=X_test_scaled_encoded[best_features_list]
# Predict test labels

#linear
y_pred_linear = linear_model.predict(best_features)

mae_linear = mean_absolute_error(Y_test, y_pred_linear)
mse_linear = mean_squared_error(Y_test, y_pred_linear)
r2_scor=r2_score(Y_test,y_pred_linear)
print(f"Linear Regression - MAE: {mae_linear:.4f}, MSE: {mse_linear:.4f}")
print("r2score " + str(r2_scor))
# Plot Actual vs Predicted for Linear Regression
plt.figure(figsize=(8,6))
plt.scatter(Y_test, y_pred_linear, alpha=0.6, color='b')
plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'k--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Linear Regression: Actual vs Predicted')
plt.grid(True)
plt.show()



# Ridge Regression





y_pred_ridge = ridge_model.predict(best_features)

mae_ridge = mean_absolute_error(Y_test, y_pred_ridge)
mse_ridge = mean_squared_error(Y_test, y_pred_ridge)
r2_scor=r2_score(Y_test,y_pred_ridge)
print(f"Ridge Regression - MAE: {mae_ridge:.4f}, MSE: {mse_ridge:.4f}")
print("r2score " + str(r2_scor))

plt.figure(figsize=(8,6))
plt.scatter(Y_test, y_pred_ridge, alpha=0.6, color='purple')
plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'k--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Ridge Regression: Actual vs Predicted')
plt.grid(True)
plt.show()

# Random Forest

y_pred_rf = rf_model.predict(best_features)

mae_rf = mean_absolute_error(Y_test, y_pred_rf)
mse_rf = mean_squared_error(Y_test, y_pred_rf)
r2_scor=r2_score(Y_test,y_pred_rf)
print(f"Random Forest - MAE: {mae_rf:.4f}, MSE: {mse_rf:.4f}")
print("r2score " + str(r2_scor))
# Plot Actual vs Predicted for Random Forest
plt.figure(figsize=(8,6))
plt.scatter(Y_test, y_pred_rf, alpha=0.6, color='forestgreen')
plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'k--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Random Forest: Actual vs Predicted')
plt.grid(True)
plt.show()























## add one to new numerical features multiply

##feature selection
##train models

##do everythin we did on train on test
##predict using the trained models
