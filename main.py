import os
import numpy as np
from utils import (
    load_and_preprocess_data, 
    plot_training_history, 
    plot_confusion_matrix, 
    save_metrics_report
)
from model import build_model

def main():
    print("1. Cargando y preprocesando el dataset...")
    X_train, X_test, y_train, y_test, target_names = load_and_preprocess_data()
    
    print(f"Dimensiones de entrenamiento: {X_train.shape}")
    print(f"Dimensiones de prueba: {X_test.shape}")
    
    print("\n2. Construyendo el modelo...")
    model = build_model(input_shape=X_train.shape[1])
    model.summary()
    
    print("\n3. Entrenando el modelo...")
    # Entrenar el modelo
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2, # Usar 20% del set de entrenamiento para validación interna
        verbose=1
    )
    
    print("\n4. Evaluando el modelo...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Predecir sobre el conjunto de prueba
    y_pred_proba = model.predict(X_test)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    print("\n5. Generando artefactos en la carpeta 'outputs/'...")
    # Asegurar que el directorio exista
    os.makedirs('outputs', exist_ok=True)
    
    # Generar curvas de entrenamiento
    plot_training_history(history, output_dir='outputs')
    
    # Generar matriz de confusión
    plot_confusion_matrix(y_test, y_pred, target_names, output_dir='outputs')
    
    # Generar reporte de métricas
    save_metrics_report(y_test, y_pred, target_names, output_dir='outputs')
    
    print("\nProceso completado. Revisa la carpeta 'outputs' para ver los resultados.")

if __name__ == "__main__":
    main()
