# Previsão de focos de calor no Marajó com LSTM

[![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.22.0](https://img.shields.io/badge/TensorFlow-2.22.0-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![pandas 3.0.5](https://img.shields.io/badge/pandas-3.0.5-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy 2.4.6](https://img.shields.io/badge/NumPy-2.4.6-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib 3.11.1](https://img.shields.io/badge/Matplotlib-3.11.1-11557C)](https://matplotlib.org/)
[![ipykernel 7.3.0](https://img.shields.io/badge/ipykernel-7.3.0-F37626?logo=jupyter&logoColor=white)](https://ipykernel.readthedocs.io/)

Trabalho de Inteligência Computacional/Machine Learning que busca prever quantos focos de calor o satélite NOAA-20 detectará no dia seguinte na Região de Integração do Marajó, no Pará.

A pergunta é: uma LSTM com histórico de 30 dias erra menos do que uma com histórico de 7 dias?

**Integrante:** Liane Heidemann

## Andamento

As 10 etapas estão implementadas, da apresentação à conclusão. Os itens que ainda precisam ser conferidos antes da entrega estão no [checklist do roteiro](docs/step-by-step.md#checklist-final).

| Etapa | Situação |
|---|---|
| 1. Apresentação e declaração de uso de IA | ✅ Implementada |
| 2. Configuração do ambiente e carregamento dos dados | ✅ Implementada |
| 3. Inspeção e filtragem dos dados | ✅ Implementada |
| 4. Construção da série diária | ✅ Implementada |
| 5. Descrição e visualização da série | ✅ Implementada |
| 6. Divisão em treino, validação e teste | ✅ Implementada |
| 7. Escalonamento e criação das janelas | ✅ Implementada |
| 8. Treinamento e escolha entre as duas LSTMs | ✅ Implementada |
| 9. Comparação com a persistência | ✅ Implementada |
| 10. Resultados e conclusão | ✅ Implementada |

O notebook foi executado do início ao fim, sem erros, no Python 3.11.9. O envio do ZIP no Google Colab ainda não foi testado.

O [roteiro de implementação](docs/step-by-step.md) detalha cada etapa.

## O que o notebook faz hoje

O arquivo [`lstm_focos_marajo.ipynb`](lstm_focos_marajo.ipynb):

- apresenta o problema, a fonte, o recorte geográfico e a variável-alvo;
- declara o uso de IA generativa;
- importa as bibliotecas e define a semente aleatória (`42`);
- localiza o ZIP dos dados ou, no Colab, pede o envio do arquivo;
- lê o CSV diretamente do ZIP e confere se as colunas esperadas existem;
- mostra os tipos, os valores ausentes e o período dos dados;
- filtra os focos do NOAA-20 nos 16 municípios do Marajó e mostra a quantidade por município;
- constrói e verifica a série diária de focos, com zero nos dias sem registros;
- descreve a série, com resumo, gráficos por dia e por mês, interpretação e limitações;
- divide as datas-alvo em treino (225 dias), validação (37) e teste (73), em ordem cronológica;
- aplica `log1p` e escalonamento ajustado só no treino e cria as janelas de 7 e 30 dias;
- treina uma LSTM para cada janela e escolhe a de menor MAE na validação;
- compara a LSTM escolhida com a persistência no teste;
- apresenta as tabelas finais, o gráfico do teste, a conclusão e as limitações.

## Resultados

Na validação, a janela de 30 dias teve MAE de 70,3 focos por dia, contra 88,0 da janela de 7 dias, e foi a escolhida. A vantagem não é firme: em cinco repetições com sementes diferentes, a janela de 7 dias foi melhor em três.

No teste, a persistência teve MAE de 163,4 focos por dia, contra 356,7 da LSTM de 30 dias. A LSTM previu valores muito abaixo dos reais, provavelmente porque o treino só tem dias com poucos focos.

## Dados

Os registros vêm do [BDQueimadas, do Programa Queimadas do INPE](https://data.inpe.br/queimadas/bdqueimadas/).

- **Arquivo:** `dataset/focos_INPE_NOAA20_2025-12-14_a_2026-12-14.zip`
- **Conteúdo:** focos detectados pelo NOAA-20 na América do Sul
- **Período:** 14/12/2025 a 14/12/2026
- **Tamanho:** 1.562.831 registros e 12 colunas

Após o filtro para os 16 municípios do Marajó, restam 34.669 registros. Portel concentra cerca de 54% deles.

A série diária tem 365 dias, de 14/12/2025 a 13/12/2026, e soma 34.521 focos. O dia 14/12/2026 foi retirado por estar incompleto. Em 152 dias, nenhum foco foi registrado no recorte. Cerca de 96% dos focos ocorreram entre setembro e 13 de dezembro de 2026.

Um foco de calor é uma detecção do satélite. A contagem não equivale ao número exato de incêndios nem à área queimada.

## Como executar

### No computador

O projeto usa Python 3.11.9. Na raiz do repositório, instale as bibliotecas:

```powershell
py -3.11 -m pip install pandas==3.0.5 numpy==2.4.6 matplotlib==3.11.1 scikit-learn==1.9.1 tensorflow==2.22.0 ipykernel==7.3.0
```

Abra `lstm_focos_marajo.ipynb` em um editor com suporte a Jupyter, selecione o Python 3.11.9 e execute as células em ordem. Mantenha o ZIP na pasta `dataset/`; não é preciso extraí-lo.

### No Google Colab

1. Envie `lstm_focos_marajo.ipynb` ao Colab.
2. Execute as células em ordem.
3. Selecione o ZIP dos dados quando o botão de envio aparecer.

## Estrutura

```text
├── .gitignore
├── dataset/
│   ├── LICENSE.md
│   └── focos_INPE_NOAA20_2025-12-14_a_2026-12-14.zip
├── docs/
│   └── step-by-step.md
├── lstm_focos_marajo.ipynb
└── README.md
```

## Licença dos dados

Os dados do INPE estão sob a licença [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). A atribuição e as condições de uso estão em [`dataset/LICENSE.md`](dataset/LICENSE.md).
