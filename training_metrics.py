import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt

# Crear DataFrame de métricas de entrenamiento
df_metrics_hand_scales = pd.read_csv("results_digital_hand_scales_rotated.csv")

def mostrar_metricas(csvfile):
    # Mostrar algunas métricas
    print(csvfile.head(5))

    print(csvfile.index.to_list())
    print(csvfile.columns.to_list())

    csvfile.describe()

    print(csvfile.columns.to_list())
    # Graficar las métricas
    plt.figure(figsize=(12, 6))
    plt.plot(csvfile[['epoch']], csvfile[['train/cls_loss']], label='Train Loss')
    plt.plot(csvfile[['epoch']], csvfile[['metrics/mAP50(B)']], label='Val mAP@0.5')
    plt.plot(csvfile[['epoch']], csvfile[['metrics/mAP50-95(B)']], label='Val mAP@0.5:0.95')
    plt.plot(csvfile[['epoch']], csvfile[['metrics/precision(B)']], label='Validation Presicion')
    plt.xlabel('Época')
    plt.ylabel('Valor')
    plt.title('Métricas de Entrenamiento')
    plt.legend()

    plt.show()
    plt.savefig('metricas.png', format='png')


mostrar_metricas(df_metrics_hand_scales)
# mostrar_metricas(df_metrics_60_epochs)


