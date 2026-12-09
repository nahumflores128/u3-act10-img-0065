print("----------------------------------")
print("Nahum flores 0065 NL 20")
print("----------------------------------")
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

os.makedirs("datos", exist_ok=True)

datos_reciclaje_cv = {
    "Objeto_ID": [f"REC-{i:03d}" for i in range(1, 13)],
    "Transparencia_Optica": [0.85, 0.90, 0.05, 0.08, 0.88, 0.82, 0.91, 0.86, 0.04, 0.06, 0.07, 0.05],
    "Brillo_Especular": [190, 210, 40, 45, 195, 185, 205, 200, 35, 42, 38, 48],
    "Etiqueta": [1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1]  # 1=Botella PET, 0=Cartón, -1=Sin etiquetar
}

df = pd.DataFrame(datos_reciclaje_cv)
df.to_csv("datos/residuos_reciclaje.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)", 
    0: "Cartón (0)", 
    1: "Botella PET (1)"
}))

X = df[["Transparencia_Optica", "Brillo_Especular"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Material_Final"] = df["Prediccion_Final"].map({0: "Cartón", 1: "Botella PET"})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Material_Final"].value_counts())

print("\nResiduos clasificados automáticamente:")
print(df[df["Etiqueta"] == -1][["Objeto_ID", "Transparencia_Optica", "Brillo_Especular", "Material_Final"]])