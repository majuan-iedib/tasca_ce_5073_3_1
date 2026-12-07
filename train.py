import os
import pickle
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from config.cfg import Species, CATEGORICAL, NUMERICAL, MODELS_DIR

df = sns.load_dataset("penguins").dropna()
df['species'] = df['species'].map(lambda s: Species[s].value)

df_train, df_test = train_test_split(df, test_size=0.2, random_state=1, stratify=df['species'])

y_train = df_train['species'].values
y_test = df_test['species'].values

sc = StandardScaler()
df_train_scaled = df_train.copy()
df_test_scaled = df_test.copy()

df_train_scaled[NUMERICAL] = sc.fit_transform(df_train[NUMERICAL])
df_test_scaled[NUMERICAL] = sc.transform(df_test[NUMERICAL])

dv = DictVectorizer(sparse=False)
X_train = dv.fit_transform(df_train_scaled[CATEGORICAL + NUMERICAL].to_dict(orient='records'))
X_test = dv.transform(df_test_scaled[CATEGORICAL + NUMERICAL].to_dict(orient='records'))

models = {
    'lr': LogisticRegression(C=100.0, random_state=1, solver='lbfgs', max_iter=1000),
    'svm': SVC(kernel='rbf', C=1.0, gamma=0.2, probability=True, random_state=1),
    'dt': DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=1),
    'knn': KNeighborsClassifier(n_neighbors=5, p=2, metric='minkowski')
}

os.makedirs(MODELS_DIR, exist_ok=True)

for name, model in models.items():
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    with open(f'{MODELS_DIR}/{name}_model.pck', 'wb') as f:
        pickle.dump((sc, dv, model), f)
    print(f"[OK] {name.upper()} entrenat i guardat (Precisió test: {accuracy:.2%})")