import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load the data
train = pd.read_csv('Titanic_train.csv')
test = pd.read_csv('Titanic_test.csv')

# Prepare features
features = ["Pclass", "Sex", "SibSp", "Parch"]
X = pd.get_dummies(train[features])
y = train["Survived"]
X_test = pd.get_dummies(test[features])

# Train the model
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
model.fit(X, y)

# Predict and Save
predictions = model.predict(X_test)
output = pd.DataFrame({'PassengerId': test.PassengerId, 'Survived': predictions})
output.to_csv('submission.csv', index=False)

print("Model trained and submission.csv created!")