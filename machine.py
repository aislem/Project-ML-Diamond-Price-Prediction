import pandas as pd  
import numpy as np  
import matplotlib.pyplot as plt  
import seaborn as sns  
from sklearn.model_selection import train_test_split  
from sklearn.ensemble import RandomForestRegressor 
from sklearn.metrics import mean_absolute_error, mean_squared_error  
from sklearn.preprocessing import LabelEncoder  
import joblib

df = pd.read_csv('diamonds.csv')

df = df.drop('x', axis=1)
df = df.drop('y', axis=1)
df = df.drop('z', axis=1)

df = df.sample(n=1000, random_state=42)

cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']


print("Exploration des données :")
print(f"Shape : {df.shape}") 
print(f"Colonnes : {df.columns.tolist()}")  
print("\n Aperçu :")
print(df.head())  


print("Informations du dataset :")
print(df.info()) 

def afficher_stats_graphiques(df):
    """Fonction qui crée un tableau visuel des statistiques descriptives"""
    stats = df.describe() 
    
   
    fig, ax = plt.subplots(figsize=(12, 4))  
    ax.axis('tight')  
    ax.axis('off') 
    
  
    table = ax.table(cellText=stats.round(2).values,  
                     rowLabels=stats.index,  
                     colLabels=stats.columns,  
                     cellLoc='center',  
                     loc='center',  
                     bbox=[0, 0, 1, 1])  
    
    table.auto_set_font_size(False) 
    table.set_fontsize(9) 
    table.scale(1.2, 2)  
    
   
    for i in range(len(stats.columns)):
        table[(0, i)].set_facecolor('#4CAF50')  
        table[(0, i)].set_text_props(weight='bold', color='white')  
    
    plt.title(' Statistiques Descriptives', fontsize=16, pad=30) 
    plt.tight_layout()  
    plt.show()  


afficher_stats_graphiques(df)

plt.figure(figsize=(12, 8))


plt.subplot(2, 2, 1) 
plt.hist(df['price'], bins=50, edgecolor='red')  
plt.title('Distribution des Prix')
plt.xlabel('Prix')
plt.ylabel('Fréquence (nbr d\'occurrences)')  


plt.subplot(2, 2, 2) 
plt.hist(np.log1p(df['price']), bins=50, edgecolor='red')  # log1p = log(1+x) pour éviter log(0)
plt.title('Distribution des Prix (Log)')
plt.xlabel('Prix (log)')
plt.ylabel('Fréquence (nbr d\'occurrences)')


plt.subplot(2, 2, 3) 
plt.hist(df['carat'], bins=15, edgecolor='red')
plt.title('Distribution des Poids')
plt.xlabel('Poids')
plt.ylabel('Fréquence (nbr d\'occurrences)')


plt.subplot(2, 2, 4)  
df_plot = df.copy()

df_plot['Qualite'] = pd.Categorical(df_plot['Qualite'], categories=cut_order, ordered=True)

cut_counts = df_plot['Qualite'].value_counts().reindex(cut_order)

plt.bar(range(len(cut_counts)), cut_counts.values, edgecolor='red')
plt.xticks(range(len(cut_counts)), cut_counts.index, rotation=45, ha='right')
plt.title('Distribution de Qualité')
plt.xlabel('Qualité')
plt.ylabel('Fréquence (nbr d\'occurrences)')

plt.tight_layout()  
plt.show() 

print("\n Encodage des variables catégorielles...")

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"Colonnes catégorielles détectées : {categorical_cols}")

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder() 
    
    if col == 'Qualite':
        
        le.fit(cut_order)  
        df[col] = le.transform(df[col])  
        print(f" {col} encodé avec ordre personnalisé : {list(le.classes_)}")
    else:
        
        df[col] = le.fit_transform(df[col]) 
        print(f" {col} encodé : {list(le.classes_)}")  
    
    label_encoders[col] = le  

print("\n Encodage terminé !")
print("\n Aperçu après encodage :")
print(df.head())  
X = df.drop('price', axis=1)  
print('X:', X.shape)  
y = df['price']  
print('y:', y.shape)  
print(f"Features shape : {X.shape}")
print(f"Target shape : {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTrain set : {X_train.shape}")  
print(f"Test set : {X_test.shape}") 

model = RandomForestRegressor(
    n_estimators=100,  
    random_state=42, 
    n_jobs=-1  
)

print("\n Entraînement du modèle en cours...")
model.fit(X_train, y_train)  
print(" Modèle entraîné !")

feature_importance = pd.DataFrame({
    'feature': X.columns,  
    'importance': model.feature_importances_  
}).sort_values('importance', ascending=False)  

print("\n Importance des features :")
print(feature_importance)  
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)  
mse = mean_squared_error(y_test, y_pred)  
rmse = np.sqrt(mse)  
print(f"\n Performance du modèle :")
print(f"MAE (Mean Absolute Error) : {mae:.2f}")  
print(f"RMSE (Root Mean Square Error) : {rmse:.2f}")  
print(f"\n Analyse des prix :")
print(f"Prix minimum : ${df['price'].min()}")
print(f"Prix maximum : ${df['price'].max()}")
print(f"Prix moyen : ${df['price'].mean():.2f}")
print(f"Écart-type : ${df['price'].std():.2f}")

erreur_relative = (mae / df['price'].mean()) * 100
print(f"\n  Erreur relative : {erreur_relative:.2f}%")

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5) 
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)  
plt.xlabel('Prix Réel')
plt.ylabel('Prix Prédit')
plt.title('Prix Réel vs Prix Prédit')  
plt.show()

from sklearn.model_selection import GridSearchCV  

param_grid = {
    'n_estimators': [50, 100, 200],  
    'max_depth': [None, 10, 20],  
    'min_samples_split': [2, 5, 10]  
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),  
    param_grid,  
    cv=5,  
    scoring='neg_mean_squared_error',  
    n_jobs=-1  
)

print("\n  Recherche des meilleurs hyperparamètres...")
grid_search.fit(X_train, y_train)  

print(f" Meilleurs paramètres : {grid_search.best_params_}")  

best_model = grid_search.best_estimator_  
def predict_diamond_price(model, **features):
  
    new_diamond = pd.DataFrame([features])
    
    for col, encoder in label_encoders.items():
        if col in new_diamond.columns:
            new_diamond[col] = encoder.transform(new_diamond[col])  
    
    predicted_price = model.predict(new_diamond)[0]  
    return predicted_price

try:
    example_features = {
        'carat': 1.5, 
        'depth': 61.5,  
        'table': 59.0  
    }

    if 'Qualite' in categorical_cols:
        example_features['Qualite'] = 'Premium'  
    if 'color' in categorical_cols:
        example_features['color'] = label_encoders['color'].classes_[0]
    if 'clarity' in categorical_cols:
        example_features['clarity'] = label_encoders['clarity'].classes_[0]
    
    price_pred = predict_diamond_price(best_model, **example_features)
    print(f"\n Prix prédit (exemple) : ${price_pred:.2f}")
except Exception as e:
   
    print(f"\n Erreur lors de la prédiction exemple : {e}")

joblib.dump(best_model, 'diamond_price_predictor.pkl')

joblib.dump(label_encoders, 'label_encoders.pkl')
print("\n Modèle et encodeurs sauvegardés !")

joblib.dump(best_model, 'diamond_price_predictor.joblib')
joblib.dump(label_encoders, 'label_encoders.joblib')

print("\n Script terminé avec succès !")