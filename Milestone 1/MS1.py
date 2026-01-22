

import pickle
import pandas as pd
import numpy as np


import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold, RFE, RFECV, f_classif

# Model Selection & Evaluation
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (
    mean_squared_error, 
    mean_absolute_error, 
    r2_score, 
)

# Regression Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_score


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










################################################################################################
#Functions needed
################################################################################################














# %%
# Cell 5: Evaluate Top Features Function
def evaluate_top_features(x_train, y_train, model=LinearRegression(), n_features=10, dataset_name="Dataset"):
    # Perform RFE on the training data
    selector = RFE(model, n_features_to_select=n_features)
    selector.fit(x_train, y_train)

    # Get the selected features
    selected_features = x_train.columns[selector.support_]
    print(f"\nTop {n_features} features for {dataset_name}:")
    print(selected_features.tolist())

    # Fit the model on the selected features
    model.fit(x_train[selected_features], y_train)

  

    # Evaluate on training data
    y_pred_train = model.predict(x_train[selected_features])
    r2 = r2_score(y_train, y_pred_train)
    mse = mean_squared_error(y_train, y_pred_train)
    mae = mean_absolute_error(y_train, y_pred_train)

    print(f"Training R² score (accuracy): {r2:.4f}")
    print(f"Training MSE: {mse:.4f}")
    print(f"Training MAE: {mae:.4f}")

    return selected_features.tolist()




























################################################################################################
#Cleaning Data
################################################################################################




##read the 4 csv's
ibg= pd.read_csv(r"D:\Data_ML\Data - Sales\info_base_games.csv")
demos=pd.read_csv(r"D:\Data_ML\Data - Sales\demos.csv")
dlcs=pd.read_csv(r"D:\Data_ML\Data - Sales\dlcs.csv")
gsg=pd.read_csv(r"D:\Data_ML\Data - Sales\gamalytic_steam_games.csv")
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

with open(r'D:\MS1_ML_FINAL_#\dictionaries.pkl', 'wb') as f:
    pickle.dump({'modes': dict_modes, 'means': dict_means}, f)

##########################################
#price	publisherClass	reviewScore	steam_achievements	steam_trading_cards	workshop_support	genres	achievements_total	release_date	supported_platforms

##work with date column
X_train=clean_release_date(X_train)



X_train = X_train.drop('release_date', axis=1)




print(X_train.columns.tolist())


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



X_train.to_csv(r"D:\MS1_ML_FINAL_#\x_train.csv", index=False)





















scaler = MinMaxScaler()


old_shape = X_train[list_of_current_numerical_columns].shape 

X_train[list_of_current_numerical_columns] = scaler.fit_transform(X_train[list_of_current_numerical_columns].to_numpy().reshape(-1,1)).reshape(old_shape)
with open(r'D:\MS1_ML_FINAL_#\scaler.pkl', 'wb') as f:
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























#############
# Split training data into train and validation sets
# Split full encoded data and labels into train/validation sets




#for n in range(1, X_train_scaled_encoded.shape[1] + 1):
 #   evaluate_top_features(X_train_scaled_encoded, y_train, n_features=n)

best_features_list=['price', 'reviewScore', 'steam_trading_cards', 'workshop_support', 'achievements_total', 'release_date_year', 'Price*review', 'Price+review', 'Price*Review*release', 'achievements*review', 'Price*Achievements', 'Price+Achievements', 'Price*ReviewScore*Achievements', 'Price+ReviewScore+Achievements', 'Price*ReviewScore+Achievements', 'AA', 'AAA', 'Hobbyist', 'publisher_Indie', 'Action', 'Design & Illustration', 'Free To Play', 'Massively Multiplayer',  'Sexual Content', 'Sports', 'Utilities', 'Violent', 'windows', 'mac', 'linux']

with open(r'D:\MS1_ML_FINAL_#\best_features_list.pkl', 'wb') as f:
    pickle.dump(best_features_list, f)








##################train x_train




X_selected = X_train_scaled_encoded[best_features_list]

# Fit Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_selected, y_train)
with open(r'D:\MS1_ML_FINAL_#\linear_model.pkl', 'wb') as f:
    pickle.dump(linear_model, f)


# Fit Ridge Regression
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_selected, y_train)
with open(r'D:\MS1_ML_FINAL_#\ridge_model.pkl', 'wb') as f:
    pickle.dump(ridge_model, f)
# Fit Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_selected, y_train)
with open(r'D:\MS1_ML_FINAL_#\rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)




###################################################################################################################X test preprocessing***********************************************************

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









##mahmoud ->fill other model
####predict



X_selected_test = ['price', 'reviewScore', 'steam_trading_cards', 'workshop_support', 'achievements_total', 'release_date_year', 'Price*review', 'Price+review', 'Price*Review*release', 'achievements*review', 'Price*Achievements', 'Price+Achievements', 'Price*ReviewScore*Achievements', 'Price+ReviewScore+Achievements', 'Price*ReviewScore+Achievements', 'AA', 'AAA', 'Hobbyist', 'publisher_Indie', 'Action', 'Design & Illustration', 'Free To Play', 'Massively Multiplayer', 'Sexual Content', 'Sports', 'Utilities', 'Violent', 'windows', 'mac', 'linux']
best_features=X_test_scaled_encoded[X_selected_test]



y_pred_linear = linear_model.predict(best_features)

mae_linear = mean_absolute_error(y_test, y_pred_linear)
mse_linear = mean_squared_error(y_test, y_pred_linear)
print(f"Linear Regression - MAE: {mae_linear:.4f}, MSE: {mse_linear:.4f}")


# Plot Actual vs Predicted for Linear Regression
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_linear, alpha=0.6, color='b')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Linear Regression: Actual vs Predicted')
plt.grid(True)
plt.show()



# Ridge Regression


y_pred_ridge = ridge_model.predict(best_features)

mae_ridge = mean_absolute_error(y_test, y_pred_ridge)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
print(f"Ridge Regression - MAE: {mae_ridge:.4f}, MSE: {mse_ridge:.4f}")

# Plot Actual vs Predicted for Ridge Regression
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_ridge, alpha=0.6, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Ridge Regression: Actual vs Predicted')
plt.grid(True)
plt.show()

# Random Forest


y_pred_rf = rf_model.predict(best_features)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
print(f"Random Forest - MAE: {mae_rf:.4f}, MSE: {mse_rf:.4f}")

# Plot Actual vs Predicted for Random Forest
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_rf, alpha=0.6, color='forestgreen')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Random Forest: Actual vs Predicted')
plt.grid(True)
plt.show()














###########################check
X_test_scaled_encoded.to_csv(r"D:\MS1_ML_FINAL_#\x_test.csv", index=False)























###















