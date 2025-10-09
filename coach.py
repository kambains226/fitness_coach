
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# ================================
# Load dataset
# ================================
df = pd.read_csv('megaGymDataset.csv')

# The target column (the thing you want to predict)
target = "Title"

# ================================
# Encode categorical columns
# ================================
encoders = {}
for col in ['BodyPart', 'Level', 'RatingDesc']:
    enc = LabelEncoder()
    df[col] = enc.fit_transform(df[col].astype(str))
    encoders[col] = enc

# ================================
# Encode target (ensure 0...N)
# ================================

y_unique = sorted(df[target].unique())

y_map = {old: new for new, old in enumerate(y_unique)}
df[target] = df[target].map(y_map)

# ================================
# Drop columns not used for prediction
# ================================
if "Desc" in df.columns:
    df = df.drop(columns=["Desc"])

# ================================
# Split features and labels

# Encode target column cleanly
X = df.drop(columns=[target])
y = df[target]

unique_labels = pd.Series(y.unique()).sort_values().reset_index(drop=True)
label_to_index = {label: i for i, label in enumerate(unique_labels)}
index_to_label = {i: label for label, i in label_to_index.items()}

y = y.map(label_to_index).astype(int)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Model
bst = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    objective='multi:softmax',
    num_class=len(unique_labels),
    eval_metric='mlogloss'
)

# Fit
bst.fit(X_train, y_train)

# ================================
# Get user input
# ================================
body = input("Enter the body part you want to exercise: ")
level = input("Enter level of exercise: ")

# Encode input using same encoders
user_input = pd.DataFrame([[body, level]], columns=['BodyPart', 'Level'])
user_input['BodyPart'] = encoders['BodyPart'].transform(user_input['BodyPart'])
user_input['Level'] = encoders['Level'].transform(user_input['Level'])

# ================================
# Predict
# ================================
prediction = bst.predict(user_input)[0]

# Reverse-map numeric prediction to original title
reverse_map = {v: k for k, v in y_map.items()}
predicted_title = reverse_map[prediction]

print("\n🏋️ Recommended exercise:", predicted_title)

