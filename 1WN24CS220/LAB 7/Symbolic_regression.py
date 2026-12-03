
import numpy as np
import pandas as pd

from gplearn.genetic import SymbolicRegressor
from gplearn.functions import make_function
from sklearn.metrics import mean_squared_error, r2_score


# ----------------------------------
# 1. Load the insurance dataset
# ----------------------------------

import pandas as pd

data = pd.read_csv("insurance_data.csv")


# Convert year into a numerical variable
data["Year"] = data["Year"] - data["Year"].min() + 1

# Input variables
X = data[
    ["Year", "UrbanIncome", "RuralIncome", "Savings"]
].values

# Target variable
y = data["EarnedPremium"].values


# ----------------------------------
# 2. Define mathematical functions
# ----------------------------------

def protected_sqrt(x):
    return np.sqrt(np.abs(x))


def protected_sin(x):
    return np.sin(x)


sqrt_function = make_function(
    function=protected_sqrt,
    name="sqrt",
    arity=1
)

sin_function = make_function(
    function=protected_sin,
    name="sin",
    arity=1
)


# ----------------------------------
# 3. Split training and testing data
# ----------------------------------

# Train using data from 1985 to 2004
# Test using data from 2005 onward

train_data = data[data["Year"] <= 20]
test_data = data[data["Year"] > 20]

X_train = train_data[
    ["Year", "UrbanIncome", "RuralIncome", "Savings"]
].values

y_train = train_data["EarnedPremium"].values

X_test = test_data[
    ["Year", "UrbanIncome", "RuralIncome", "Savings"]
].values

y_test = test_data["EarnedPremium"].values


# ----------------------------------
# 4. Create symbolic regression model
# ----------------------------------

model = SymbolicRegressor(
    population_size=300,
    generations=1000,

    function_set=[
        "add",
        "sub",
        "mul",
        "div",
        sin_function,
        sqrt_function
    ],

    metric="mean squared error",

    parsimony_coefficient=0.001,

    stopping_criteria=0.001,

    p_crossover=0.3,
    p_subtree_mutation=0.1,
    p_hoist_mutation=0.05,
    p_point_mutation=0.1,

    max_samples=1.0,

    verbose=1,
    random_state=42,
    n_jobs=-1
)


# ----------------------------------
# 5. Train the model
# ----------------------------------

model.fit(X_train, y_train)


# ----------------------------------
# 6. Generate predictions
# ----------------------------------

train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)


# ----------------------------------
# 7. Evaluate the model
# ----------------------------------

train_mse = mean_squared_error(
    y_train,
    train_predictions
)

test_mse = mean_squared_error(
    y_test,
    test_predictions
)

train_r2 = r2_score(
    y_train,
    train_predictions
)

test_r2 = r2_score(
    y_test,
    test_predictions
)


print("\nBest mathematical expression:")
print(model._program)

print("\nTraining Results")
print("----------------")
print("Training MSE:", train_mse)
print("Training R2:", train_r2)

print("\nTesting Results")
print("----------------")
print("Testing MSE:", test_mse)
print("Testing R2:", test_r2)


# ----------------------------------
# 8. Display actual and predicted values
# ----------------------------------

result = pd.DataFrame({
    "Actual": y_test,
    "Predicted": test_predictions
})

print("\nActual vs Predicted Values")
print(result)
