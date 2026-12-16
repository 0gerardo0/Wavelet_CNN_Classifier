
import os
import csv
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                              f1_score, confusion_matrix, classification_report)

# Configuración de matplotlib
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Etiquetas de los datasets
FMD_LABELS = ['piedra', 'agua', 'metal', 'papel', 'hojas', 
              'vidrio', 'cuero', 'plástico', 'madera', 'tela']

KHT_LABELS = ['pan_blanco', 'madera', 'hoja_de_lechuga', 'corcho', 'lana', 
              'papel_de_aluminio', 'galleta', 'pan_integral', 'algodón', 'lino', 'pana']

# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================

def get_dataset_info(dataset_type):
    """
    Define y devuelve las etiquetas y el número de clases para un tipo de dataset.
    
    Args:
        dataset_type (str): Tipo de dataset ('FMD' o 'KHT')
    
    Returns:
        tuple: (list de etiquetas, número de clases)
    """
    if dataset_type == 'FMD':
        return FMD_LABELS, len(FMD_LABELS)
    elif dataset_type == 'KHT':
        return KHT_LABELS, len(KHT_LABELS)
    else:
        print(f"Advertencia: Dataset '{dataset_type}' no reconocido. Usando 10 clases genéricas.")
        return [f"clase_{i}" for i in range(10)], 10

def create_directories(*dirs):
    """Crea directorios si no existen."""
    for directory in dirs:
        if not os.path.exists(directory):
            os.makedirs(directory)

# =============================================================================
# FUNCIONES DE CÁLCULO DE MÉTRICAS
# =============================================================================

def calculate_accuracy(y_true, y_pred):
    """Calcula la exactitud."""
    return accuracy_score(y_true, y_pred)

def calculate_precision(y_true, y_pred, average='weighted', zero_division=1):
    """Calcula la precisión."""
    return precision_score(y_true, y_pred, average=average, zero_division=zero_division)

def calculate_recall(y_true, y_pred, average='weighted'):
    """Calcula el recall."""
    return recall_score(y_true, y_pred, average=average)

def calculate_f1_score(y_true, y_pred, average='weighted'):
    """Calcula el F1-score."""
    return f1_score(y_true, y_pred, average=average)

def calculate_confusion_matrix(y_true, y_pred, num_classes):
    """Calcula la matriz de confusión."""
    return confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))

# =============================================================================
# FUNCIÓN PRINCIPAL: REPORTE COMPLETO POR WAVELET
# =============================================================================

def generate_complete_report(loss, accuracy, y_true, y_pred, history, 
                              wavelet, experiment, dataset_type='FMD',
                              show_inline=True, save_pdf=True):
    """
    Genera un reporte completo con todas las métricas necesarias.
    
    Args:
        loss (float): Pérdida del modelo en test
        accuracy (float): Exactitud del modelo en test
        y_true (array): Etiquetas verdaderas
        y_pred (array): Etiquetas predichas
        history (dict): Historial de entrenamiento
        wavelet (str): Tipo de wavelet utilizado
        experiment (int): Número del experimento
        dataset_type (str): Tipo de dataset ('FMD' o 'KHT')
        show_inline (bool): Mostrar gráficas en notebook
        save_pdf (bool): Guardar gráficas en PDF
    """
    
    current_labels, current_num_classes = get_dataset_info(dataset_type)
    
    # Crear directorios
    base_dir = 'saves/metrics'
    exp_dir = os.path.join(base_dir, f'{wavelet}-experiment')
    subdirs = ['confusion_matrix', 'training_history', 'csv_results']
    sub_paths = [os.path.join(exp_dir, sub) for sub in subdirs]
    create_directories(exp_dir, *sub_paths)
    
    # Calcular métricas
    cal_accuracy = calculate_accuracy(y_true, y_pred)
    precision = calculate_precision(y_true, y_pred)
    recall = calculate_recall(y_true, y_pred)
    f1 = calculate_f1_score(y_true, y_pred)
    conf_matrix = calculate_confusion_matrix(y_true, y_pred, current_num_classes)
    
    # ==========================================================================
    # 1. IMPRIMIR MÉTRICAS EN TERMINAL (FORMATO TABLA)
    # ==========================================================================
    
    print("\n" + "="*75)
    print(f"RESULTADOS - Wavelet: {wavelet} | Experimento: {experiment} | Dataset: {dataset_type}")
    print("="*75)
    print(f"{'Métrica':<30} {'Valor':>20}")
    print("-"*75)
    print(f"{'Loss (Test)':<30} {loss:>20.4f}")
    print(f"{'Accuracy (Test)':<30} {accuracy:>20.4f}")
    print(f"{'Precision (Weighted)':<30} {precision:>20.4f}")
    print(f"{'Recall (Weighted)':<30} {recall:>20.4f}")
    print(f"{'F1-Score (Weighted)':<30} {f1:>20.4f}")
    print("="*75 + "\n")
    
    # ==========================================================================
    # 2. GUARDAR MÉTRICAS EN CSV
    # ==========================================================================
    
    results_dict = {
        'Loss': loss,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1
    }
    
    csv_path = os.path.join(sub_paths[2], f"model_{dataset_type}-{wavelet}-{experiment}-metrics.csv")
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Metric", "Value"])
        for key, value in results_dict.items():
            writer.writerow([key, value])
    
    print(f"Métricas guardadas: {csv_path}")
    
    # ==========================================================================
    # 3. MATRIZ DE CONFUSIÓN (Inline + PDF)
    # ==========================================================================
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=current_labels, yticklabels=current_labels, 
                cbar_kws={'label': 'Número de Predicciones'}, ax=ax)
    ax.set_xlabel('Predicción', fontsize=12, fontweight='bold')
    ax.set_ylabel('Etiqueta Real', fontsize=12, fontweight='bold')
    ax.set_title(f'Matriz de Confusión - {wavelet} (Exp {experiment})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_pdf:
        conf_path = os.path.join(sub_paths[0], f"model_{dataset_type}-{wavelet}-{experiment}-confusion_matrix.pdf")
        plt.savefig(conf_path, bbox_inches='tight')
        print(f"Matriz de confusión guardada: {conf_path}")
    
    if show_inline:
        plt.show()
    else:
        plt.close()
    
    # ==========================================================================
    # 4. CURVAS DE ENTRENAMIENTO (ACCURACY Y LOSS) - Inline + PDF
    # ==========================================================================
    
    if hasattr(history, 'history'):
        history_data = history.history
    else:
        history_data = history
    
    if 'accuracy' in history_data and 'val_accuracy' in history_data:
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Subplot 1: Accuracy
        ax1.plot(history_data['accuracy'], '-', color='#2E86AB', 
                 label='Entrenamiento', linewidth=2.5)
        ax1.plot(history_data['val_accuracy'], '--', color='#A23B72', 
                 label='Validación', linewidth=2.5)
        ax1.set_xlabel('Época', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Exactitud', fontsize=12, fontweight='bold')
        ax1.set_title('Exactitud durante el Entrenamiento', fontsize=13, fontweight='bold')
        ax1.legend(loc='best', fontsize=11)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Subplot 2: Loss
        ax2.plot(history_data['loss'], '-', color='#F18F01', 
                 label='Entrenamiento', linewidth=2.5)
        ax2.plot(history_data['val_loss'], '--', color='#C73E1D', 
                 label='Validación', linewidth=2.5)
        ax2.set_xlabel('Época', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Pérdida', fontsize=12, fontweight='bold')
        ax2.set_title('Pérdida durante el Entrenamiento', fontsize=13, fontweight='bold')
        ax2.legend(loc='best', fontsize=11)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        plt.suptitle(f'Rendimiento del Modelo - {wavelet} (Exp {experiment})', 
                     fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_pdf:
            hist_path = os.path.join(sub_paths[1], f"model_{dataset_type}-{wavelet}-{experiment}-training_history.pdf")
            plt.savefig(hist_path, bbox_inches='tight')
            print(f"Historial de entrenamiento guardado: {hist_path}")
        
        if show_inline:
            plt.show()
        else:
            plt.close()
    
    # ==========================================================================
    # 5. CLASSIFICATION REPORT (CSV + Terminal)
    # ==========================================================================
    
    report = classification_report(y_true, y_pred, 
                                    labels=np.arange(current_num_classes),
                                    target_names=current_labels, 
                                    output_dict=True, 
                                    zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    report_csv_path = os.path.join(sub_paths[2], f"model_{dataset_type}-{wavelet}-{experiment}-classification_report.csv")
    report_df.to_csv(report_csv_path)
    print(f"Reporte de clasificación guardado: {report_csv_path}")
    
    # Imprimir tabla de reporte en terminal
    print("\nREPORTE DE CLASIFICACIÓN POR CLASE:")
    print(report_df.round(4).to_string())
    print("\n" + "="*75 + "\n")

# =============================================================================
# FUNCIÓN DE COMPARACIÓN DE MÚLTIPLES WAVELETS
# =============================================================================

def plot_wavelets_comparison(histories, experiment, dataset_type='FMD',
                              show_inline=True, save_pdf=True):
    """
    Compara el rendimiento de múltiples wavelets en un solo gráfico.
    
    Args:
        histories (dict): Diccionario con {wavelet: history}
        experiment (int): Número del experimento
        dataset_type (str): Tipo de dataset ('FMD' o 'KHT')
        show_inline (bool): Mostrar en notebook
        save_pdf (bool): Guardar en PDF
    """
    
    base_dir = 'saves/metrics'
    comp_dir = os.path.join(base_dir, f'experiment_{experiment}', 'comparison')
    create_directories(comp_dir)
    
    colors = {
        'haar': '#2E86AB',
        'db10': '#A23B72',
        'sym2': '#F18F01',
        'coif1': '#C73E1D',
        'bior1.1': '#06A77D'
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    for wavelet, history in histories.items():
        if hasattr(history, 'history'):
            history_data = history.history
        else:
            history_data = history
        
        if 'val_accuracy' in history_data and 'val_loss' in history_data:
            color = colors.get(wavelet, 'black')
            
            # Accuracy de validación
            ax1.plot(history_data['val_accuracy'], label=wavelet, 
                     color=color, linewidth=2.5, alpha=0.85)
            
            # Loss de validación
            ax2.plot(history_data['val_loss'], label=wavelet, 
                     color=color, linewidth=2.5, alpha=0.85)
    
    ax1.set_xlabel('Época', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Exactitud de Validación', fontsize=12, fontweight='bold')
    ax1.set_title('Comparación de Exactitud por Wavelet', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    ax2.set_xlabel('Época', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Pérdida de Validación', fontsize=12, fontweight='bold')
    ax2.set_title('Comparación de Pérdida por Wavelet', fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    plt.suptitle(f'Comparación de Wavelets - Experimento {experiment} ({dataset_type})', 
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_pdf:
        comp_path = os.path.join(comp_dir, f"experiment_{experiment}-{dataset_type}-wavelets_comparison.pdf")
        plt.savefig(comp_path, bbox_inches='tight')
        print(f"Comparación de wavelets guardada: {comp_path}")
    
    if show_inline:
        plt.show()
    else:
        plt.close()

# =============================================================================
# FUNCIÓN PARA GUARDAR PARÁMETROS
# =============================================================================

def save_parameters(params_dict, wavelet, experiment, dataset_type='FMD'):
    """Guarda los parámetros del experimento en CSV."""
    base_dir = 'saves/metrics'
    params_dir = os.path.join(base_dir, f'{wavelet}-experiment')
    create_directories(params_dir)
    
    params_path = os.path.join(params_dir, f"model_{dataset_type}-{wavelet}-{experiment}-parameters.csv")
    with open(params_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Parameter", "Value"])
        for key, value in params_dict.items():
            writer.writerow([key, value])
    
    print(f"Parámetros guardados: {params_path}")

# =============================================================================
# FUNCIÓN PARA GUARDAR RESUMEN CONSOLIDADO DE EXPERIMENTO
# =============================================================================

def save_experiment_summary(results_dict, experiment, dataset_type='FMD'):
    """
    Guarda un CSV consolidado con los resultados de todos los wavelets de un experimento.
    
    Args:
        results_dict (dict): Diccionario con {wavelet: {'loss': X, 'accuracy': Y, ...}}
        experiment (int): Número del experimento
        dataset_type (str): Tipo de dataset ('FMD' o 'KHT')
    """
    base_dir = 'saves/metrics'
    summary_dir = os.path.join(base_dir, f'experiment_{experiment}', 'summary')
    create_directories(summary_dir)
    
    # Crear DataFrame con todos los resultados
    summary_data = []
    for wavelet, metrics in results_dict.items():
        row = {'Wavelet': wavelet}
        row.update(metrics)
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(summary_dir, f"experiment_{experiment}-{dataset_type}-summary.csv")
    summary_df.to_csv(summary_path, index=False)
    
    print(f"\n Resumen consolidado guardado: {summary_path}")
    print("\n RESUMEN DEL EXPERIMENTO:")
    print(summary_df.round(4).to_string(index=False))
    print("\n" + "="*75 + "\n")

