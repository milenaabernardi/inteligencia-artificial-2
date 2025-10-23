# 1. Importação das bibliotecas necessárias
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- ETAPA 1: Carregar e Preparar os Dados ---
print("--- Carregando e preparando os dados ---")

# Carregue o dataset. Certifique-se que o arquivo 'StressLess.csv' está na mesma pasta.
try:
    df = pd.read_csv('StressLevelDataset.csv')
except FileNotFoundError:
    print("Erro: Arquivo 'StressLess.csv' não encontrado.")
    print("Por favor, faça o download do dataset do Kaggle e coloque na mesma pasta do script.")
    exit()

# Visualização inicial dos dados
print("Primeiras linhas do dataset:")
print(df.head())
print("\nInformações do dataset:")
df.info()

# --- ETAPA 2: Pré-processamento ---
print("\n--- Pré-processando os dados ---")

# a) Separar as features (X) e o alvo (y)
# Define qual é a nossa coluna alvo (o que queremos prever)
target = 'stress_level'

# Pega TODAS as colunas do DataFrame e remove a coluna 'target' para criar a lista de features
# Isso torna o código mais flexível e adaptado ao seu arquivo!
features = df.columns.drop(target) 

print(f"\nFeatures utilizadas para o modelo: {list(features)}")
print(f"Alvo do modelo: {target}")

X = df[features]
y = df[target]

# b) Codificar a variável alvo (y)
# A rede neural precisa que a saída seja numérica.
# O LabelEncoder transforma 'Low/Normal', 'Medium', 'High' em 0, 1, 2.
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"\nClasses originais: {le.classes_}")
print(f"Classes codificadas: {le.transform(le.classes_)}")

# --- ETAPA 3: Divisão em Dados de Treino e Teste ---
# Dividimos os dados para treinar o modelo e depois testá-lo em dados que ele nunca viu.
# 80% para treino, 20% para teste.
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

print(f"\nTamanho do conjunto de treino: {X_train.shape[0]} amostras")
print(f"Tamanho do conjunto de teste: {X_test.shape[0]} amostras")

# d) Normalização/Escalonamento dos dados
# Isso é MUITO importante para o bom funcionamento da MLP.
# Garante que todas as features tenham a mesma escala.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# --- ETAPA 4: Implementação e Treinamento da MLP ---
# Esta é a parte central, onde criamos a rede neural.
# Vamos criar uma função para facilitar a execução dos experimentos.

def treinar_e_avaliar_mlp(hidden_layer_sizes, learning_rate, X_train, y_train, X_test, y_test):
    """
    Função para criar, treinar e avaliar um modelo MLP com parâmetros específicos.
    """
    print(f"\n--- Treinando com Configuração: Camadas={hidden_layer_sizes}, Taxa Aprendizado={learning_rate} ---")

    # Criação do modelo MLPClassifier
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes, # N° de neurônios e camadas. Ex: (10,) para 1 camada com 10 neurônios.
        learning_rate_init=learning_rate,       # Taxa de aprendizado.
        max_iter=1000,                          # Número máximo de épocas de treinamento.
        activation='relu',                      # Função de ativação para as camadas ocultas.
        solver='adam',                          # Otimizador que usa o backpropagation.
        random_state=42                         # Para reprodutibilidade dos resultados.
    )

    # Treinamento do modelo
    mlp.fit(X_train, y_train)

    # Previsões nos dados de treino e teste
    y_pred_train = mlp.predict(X_train)
    y_pred_test = mlp.predict(X_test)

    # Cálculo da acurácia
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    print(f"Acurácia no Treino: {acc_train:.4f}")
    print(f"Acurácia no Teste: {acc_test:.4f}")

    return acc_train, acc_test, mlp

# --- ETAPA 5: Execução dos Experimentos ---
print("\n\n--- INICIANDO EXPERIMENTOS ---")

# Experimento 1: Variando o número de neurônios em uma camada
print("\n\n===== EXPERIMENTO 1: Variando N° de Neurônios (1 camada) =====")
neuronios_configs = [8, 16, 32, 64, 128]
resultados_exp1 = []
for n_neuronios in neuronios_configs:
    acc_train, acc_test, _ = treinar_e_avaliar_mlp(
        hidden_layer_sizes=(n_neuronios,), # A vírgula é importante para indicar uma tupla de 1 elemento
        learning_rate=0.001,
        X_train=X_train_scaled,
        y_train=y_train,
        X_test=X_test_scaled,
        y_test=y_test
    )
    resultados_exp1.append({'config': f'({n_neuronios},)', 'acuracia_treino': acc_train, 'acuracia_teste': acc_test})

# Experimento 2: Variando o número de camadas intermediárias
print("\n\n===== EXPERIMENTO 2: Variando N° de Camadas (32 neurônios/camada) =====")
camadas_configs = [(32,), (32, 32), (32, 32, 32)] # 1, 2 e 3 camadas
resultados_exp2 = []
for config_camada in camadas_configs:
    acc_train, acc_test, _ = treinar_e_avaliar_mlp(
        hidden_layer_sizes=config_camada,
        learning_rate=0.001,
        X_train=X_train_scaled,
        y_train=y_train,
        X_test=X_test_scaled,
        y_test=y_test
    )
    resultados_exp2.append({'config': str(config_camada), 'acuracia_treino': acc_train, 'acuracia_teste': acc_test})

# Experimento 3: Variando a taxa de aprendizado
print("\n\n===== EXPERIMENTO 3: Variando Taxa de Aprendizado (melhor arquitetura) =====")
# Vamos assumir que a melhor arquitetura foi (32, 32) do experimento anterior.
taxas_aprendizado = [0.1, 0.01, 0.001, 0.0001]
resultados_exp3 = []
melhor_arquitetura = (32, 32)
for taxa in taxas_aprendizado:
    acc_train, acc_test, _ = treinar_e_avaliar_mlp(
        hidden_layer_sizes=melhor_arquitetura,
        learning_rate=taxa,
        X_train=X_train_scaled,
        y_train=y_train,
        X_test=X_test_scaled,
        y_test=y_test
    )
    resultados_exp3.append({'config': taxa, 'acuracia_treino': acc_train, 'acuracia_teste': acc_test})


# --- ETAPA 6: Apresentar Resultados Finais e Análise do Melhor Modelo ---
print("\n\n--- RESULTADOS FINAIS ---")

# Imprimir as tabelas de resultados para o artigo
print("\nResultados Experimento 1 (Neurônios):")
df_exp1 = pd.DataFrame(resultados_exp1)
print(df_exp1)

print("\nResultados Experimento 2 (Camadas):")
df_exp2 = pd.DataFrame(resultados_exp2)
print(df_exp2)

print("\nResultados Experimento 3 (Taxa de Aprendizado):")
df_exp3 = pd.DataFrame(resultados_exp3)
print(df_exp3)

# Treinar o melhor modelo final para análise
print("\n\n--- Análise do Melhor Modelo (Ex: 2 camadas com 32 neurônios e taxa 0.001) ---")
_, _, melhor_modelo = treinar_e_avaliar_mlp(
    hidden_layer_sizes=(32, 32),
    learning_rate=0.001,
    X_train=X_train_scaled,
    y_train=y_train,
    X_test=X_test_scaled,
    y_test=y_test
)

# Matriz de Confusão: ajuda a ver onde o modelo está errando
y_pred_final = melhor_modelo.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Previsão')
plt.ylabel('Verdadeiro')
plt.title('Matriz de Confusão do Melhor Modelo')
plt.show() # Mostra o gráfico