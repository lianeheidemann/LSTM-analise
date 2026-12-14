# Roteiro de implementação — previsão de focos de calor no Marajó

Este roteiro transforma as instruções da **Lauda LSTM 2026_2** em etapas para montar o notebook no Google Colab. O guia **Janelas de entrada para LSTM** ilustra como o histórico recente é deslocado a cada previsão; para este trabalho, serão comparadas janelas deslizantes de tamanho fixo.

O notebook do trabalho é o [`lstm_focos_marajo.ipynb`](../lstm_focos_marajo.ipynb).

## Andamento

**Legenda:** ✅ implementada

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

## Definição do problema

- **Fonte:** [BDQueimadas — INPE](https://data.inpe.br/queimadas/bdqueimadas/).
- **Arquivo:** `dataset/focos_INPE_NOAA20_2025-12-14_a_2026-12-14.zip`.
- **Recorte geográfico proposto:** Região de Integração do Marajó, com os 16 municípios listados pela [Sudam](https://www.gov.br/sudam/pt-br/assuntos/planos-de-desenvolvimento/plano-de-desenvolvimento-territorial-sustentavel-do-arquipelago-do-marajo): Afuá, Anajás, Bagre, Breves, Cachoeira do Arari, Chaves, Curralinho, Gurupá, Melgaço, Muaná, Ponta de Pedras, Portel, Salvaterra, Santa Cruz do Arari, São Sebastião da Boa Vista e Soure. Essa será a definição operacional de “Marajó e arredores” no estudo.
- **Série:** contagem diária de registros do satélite NOAA-20 nesses municípios.
- **Alvo:** quantidade de focos de calor detectados no dia seguinte, prevista a partir dos dias anteriores.
- **Janelas a comparar:** 7 dias e 30 dias. A única diferença entre os dois modelos deve ser o tamanho da janela.

Os registros são detecções de focos pelo satélite; não correspondem a uma contagem exata de incêndios nem à área queimada. A série cobre aproximadamente um ano, então os resultados não permitem avaliar bem padrões que se repetem entre anos.

## Etapas do notebook

### 1. Apresentação e declaração de uso de IA

**Situação:** ✅ Implementada.

Comece com título, integrantes, pergunta do trabalho, fonte dos dados, variável-alvo e frequência. A lauda pede uma declaração explícita de uso de IA generativa: informe a ferramenta, a finalidade, a extensão aproximada da contribuição e como as informações foram conferidas. Registre apenas o que de fato ocorreu; por exemplo, ajuste o texto se a IA também ajudar a escrever ou revisar código.

### 2. Configurar o ambiente e carregar o arquivo

**Situação:** ✅ Implementada e testada no Python 3.11.9. O envio do ZIP no Colab ainda não foi testado.

Importe as bibliotecas que serão usadas: `pandas`, `numpy`, `matplotlib`, `scikit-learn` e `tensorflow.keras`. Defina uma semente aleatória para tornar o treinamento mais reproduzível.

No Colab, envie o ZIP do repositório ou use a cópia local. Leia o CSV diretamente do ZIP com `pandas`; ele contém as colunas `DataHora`, `Satelite`, `Pais`, `Estado`, `Municipio`, `Bioma`, `DiaSemChuva`, `Precipitacao`, `RiscoFogo`, `FRP`, `Latitude` e `Longitude`.

**O que foi feito:**

- as bibliotecas são importadas e a semente aleatória é fixada em `42` para Python, NumPy e TensorFlow;
- o notebook procura o ZIP em `dataset/` e na pasta atual; se não encontrar, pede o envio no Colab ou mostra um erro claro no computador;
- o CSV é lido diretamente do ZIP para `df_bruto`, e o notebook confere se as 12 colunas esperadas existem;
- foram carregados 1.562.831 registros.

**Versões testadas:** Python 3.11.9, TensorFlow 2.22.0, pandas 3.0.5, NumPy 2.4.6, scikit-learn 1.9.1 e Matplotlib 3.11.1.

### 3. Inspecionar e filtrar os dados

**Situação:** ✅ Implementada e testada no Python 3.11.9.

Mostre as primeiras linhas, os nomes das colunas, os tipos, o período e a quantidade de registros. Converta `DataHora` para data e hora e mantenha somente:

1. `Pais` igual a Brasil;
2. `Estado` igual ao Pará;
3. `Satelite` igual a NOAA-20;
4. `Municipio` dentro da lista dos 16 municípios acima.

Normalize espaços, maiúsculas/minúsculas e acentos dos nomes antes da comparação, para evitar que diferenças de grafia excluam municípios sem querer. Informe no notebook que o filtro representa a Região de Integração do Marajó, conforme a lista da Sudam.

**O que foi feito:**

- o notebook mostra as primeiras linhas, os tipos, os valores ausentes, o período e a quantidade de registros;
- `DataHora` foi convertida sem datas inválidas, e não há registros duplicados;
- os nomes são padronizados pela função `normalizar_texto` antes dos filtros de país, estado, satélite e município;
- o resultado fica em `df_marajo`, com 34.669 registros e os 16 municípios encontrados;
- Portel concentra cerca de 54% dos focos, o que deve ser lembrado na interpretação.

### 4. Construir a série diária

**Situação:** ✅ Implementada e testada no Python 3.11.9.

Extraia a data de `DataHora` e conte quantos registros filtrados há em cada dia. Crie um calendário diário contínuo entre a primeira e a última data do arquivo e preencha com zero os dias sem registros correspondentes. Esses zeros significam **nenhum foco NOAA-20 registrado para o recorte naquele dia**, e não provam ausência de fogo.

O resultado desta etapa deve ser uma tabela simples, ordenada por data, com duas colunas: `data` e `focos`. Confira se as datas estão em ordem, não há duplicatas e os valores de `focos` são numéricos e não negativos.

**Atenção:** o último registro do arquivo é de 14/12/2026 às 06:29, então esse dia está incompleto. Trate-o antes da contagem, por exemplo retirando a data da série, e explique a decisão. Caso contrário, o último valor pode parecer uma queda real de focos.

**O que foi feito:**

- 14/12/2026 foi retirado por estar incompleto, junto com seus 148 focos;
- o resultado fica em `serie`, com as colunas `data` e `focos`: 365 dias, de 14/12/2025 a 13/12/2026, e 34.521 focos;
- 152 dias sem registros no Marajó receberam zero; o arquivo tem registros da América do Sul em todos os dias da série;
- `DataHora` está em GMT/UTC, mas as passagens do satélite ficam na mesma data no horário do Pará, então não houve conversão;
- o notebook verifica a ordem, as duplicatas, os dias faltantes, os valores e o total de focos;
- 07/09/2026 parece ter uma falha parcial de cobertura à tarde; o valor foi mantido, com um aviso no texto.

### 5. Descrever e visualizar a série

**Situação:** ✅ Implementada e testada no Python 3.11.9.

No texto, registre a fonte, período efetivamente encontrado, recorte geográfico, frequência diária, alvo e motivo da escolha. Apresente um gráfico inicial da série completa e um resumo básico (mínimo, máximo, média e quantidade de dias com zero focos). A FAQ do INPE alerta que as contagens são indicadores de fogo e que oscilações diárias podem dificultar comparações pontuais; explique essa limitação na interpretação.

**O que foi feito:**

- o notebook descreve a fonte, o período, o recorte, a frequência, o alvo e o motivo da escolha;
- a tabela de resumo mostra mínimo 0, máximo 1.364 (em 24/11/2026), média 94,6, mediana 3 e 152 dias com zero focos;
- há um gráfico da série diária completa e outro com os totais por mês;
- cerca de 96% dos focos ocorreram entre setembro e 13 de dezembro de 2026;
- a interpretação explica as limitações das contagens, conforme a [FAQ do INPE](https://data.inpe.br/queimadas/faq/).

**Atenção para as próximas etapas:** com a divisão 70/10/20, os valores do treino são muito menores que os do teste, como mostra a tabela da etapa 6. Essa diferença deve ser considerada na escala, no treinamento e na análise.

### 6. Dividir treino, validação e teste em ordem temporal

**Situação:** ✅ Implementada e testada no Python 3.11.9.

Ordene a série por data e use, como ponto de partida, **70% para treino, 10% para validação e os 20% finais para teste**. As proporções são aproximadas e devem ser calculadas pelas datas-alvo. Não embaralhe as observações. A partição de teste precisa conter pelo menos 20% do final da série.

**O que foi feito:**

| Parte | Período das datas-alvo | Datas-alvo | Média de focos por dia | Máximo |
|---|---|---|---|---|
| Treino | 13/01/2026 a 25/08/2026 | 225 | 3,2 | 44 |
| Validação | 26/08/2026 a 01/10/2026 | 37 | 113,2 | 484 |
| Teste | 02/10/2026 a 13/12/2026 | 73 | 399,6 | 1.364 |

- os 30 primeiros dias servem apenas como histórico, para que as duas janelas usem as mesmas datas-alvo;
- o teste tem exatamente 20% da série completa;
- `JANELAS` guarda os tamanhos 7 e 30, e `indices_alvo` guarda as posições das datas-alvo de cada parte; ambos devem ser reutilizados na etapa 7;
- na etapa 7, o transformador deve ser ajustado somente com os dias anteriores a `inicio_validacao`.

### 7. Escalar e criar as janelas

**Situação:** ✅ Implementada e testada no Python 3.11.9.

Se usar normalização ou padronização, ajuste o transformador apenas com os valores do treino; depois aplique a mesma transformação à validação e ao teste. Guarde a transformação para converter as previsões de volta à escala original.

Crie exemplos de um passo à frente: os 7 ou 30 valores anteriores entram como `X`, e o valor do dia seguinte é `y`. Desloque a janela uma observação por vez. Use as mesmas datas-alvo para as duas janelas e para as referências. Como ambas precisam de até 30 dias de histórico, inicie a comparação a partir da primeira data para a qual as duas janelas estejam disponíveis.

**O que foi feito:**

- os focos passam por `log1p` e depois por `MinMaxScaler`, ajustado somente com os dias anteriores à validação;
- com o `log1p`, o maior valor da série fica em 1,65 na escala da rede; sem ele, ficaria em 17,27;
- `conjuntos[tamanho][parte]` guarda `X` e `y` das janelas de 7 e 30 dias, com `X` no formato `(exemplos, dias, 1)`;
- as duas janelas têm as mesmas datas-alvo e saídas: 225 no treino, 37 na validação e 73 no teste;
- `desfazer_transformacao` converte as previsões para focos por dia e deve ser usada antes do cálculo do MAE, nas etapas 8 e 9.

### 8. Treinar e escolher entre as duas LSTMs

**Situação:** ✅ Implementada e testada no Python 3.11.9.

Treine um modelo para cada janela. Mantenha iguais a arquitetura (por exemplo, uma camada LSTM com 32 unidades e uma saída `Dense(1)`), o otimizador, o número de épocas, o tamanho do lote e as demais configurações. Assim, a comparação avalia o efeito do histórico de 7 contra 30 dias.

Calcule o **MAE da validação na escala original da contagem**. Monte uma tabela com os dois valores e escolha a janela de menor MAE na validação, conforme pede a lauda. Não escolha a janela olhando o resultado do teste.

**O que foi feito:**

| Janela | MAE na validação (semente 42) | MAE médio com cinco sementes | Menor e maior MAE |
|---|---|---|---|
| 7 dias | 88,0 | 88,0 | 78,5 a 98,9 |
| 30 dias | **70,3** | 108,9 | 62,4 a 220,1 |

- os dois modelos têm uma camada LSTM com 32 unidades, `Dense(1)`, otimizador Adam, perda MSE, 100 épocas e lote de 16;
- a janela de 30 dias foi escolhida pelo menor MAE na validação, com a semente 42 definida na etapa 2;
- a checagem com outras sementes mostra que a vantagem não é firme, o que deve aparecer na conclusão;
- o teste não foi usado;
- `modelos`, `janela_escolhida` e `prever_focos` devem ser reutilizados na etapa 9.

### 9. Comparar com a persistência no teste

**Situação:** ✅ Implementada e testada no Python 3.11.9.

Para cada data de teste, a persistência prevê que o próximo dia terá a mesma contagem observada no dia anterior. Compare o MAE da LSTM escolhida com o MAE dessa referência, usando as mesmas datas e a escala original.

A referência sazonal é opcional na lauda. Com apenas cerca de um ano de dados, não há histórico de outro ano para comparar o mesmo período anual no teste; para manter o trabalho simples, use a persistência e explique por que não incluiu uma referência anual sazonal.

**O que foi feito:**

| Método | MAE no teste (focos por dia) | Média prevista |
|---|---|---|
| LSTM (30 dias) | 356,7 | 43,0 |
| Persistência | **163,4** | 401,3 |

- os dois métodos foram avaliados nas mesmas 73 datas, em que a média real foi de 399,6 focos por dia;
- a persistência foi melhor, e a LSTM previu menos que o valor real em 72 dos 73 dias;
- o modelo não foi alterado depois de ver o teste;
- a referência sazonal anual não foi usada, com a justificativa no notebook;
- `previsoes_teste` e `tabela_teste` devem ser reutilizadas na etapa 10.

### 10. Mostrar resultados e concluir

**Situação:** ✅ Implementada e testada no Python 3.11.9.

Inclua no final do notebook:

- tabela com o MAE de validação das janelas de 7 e 30 dias e a janela escolhida;
- tabela com o MAE de teste da LSTM escolhida e da persistência;
- gráfico do teste com valores reais, previsões da LSTM e previsões da persistência;
- conclusão dizendo se a janela maior ajudou na validação e como a LSTM se comparou à persistência.

Explique os resultados em número de focos por dia e ressalte as limitações: período curto, uso de um único satélite e diferença entre foco detectado e incêndio real.

**O que foi feito:**

- as tabelas de MAE da validação e do teste aparecem juntas no final;
- o gráfico do teste mostra os valores reais, a LSTM e a persistência, com o MAE de cada método na legenda;
- a conclusão responde às duas perguntas da lauda: a janela de 30 dias foi melhor na comparação principal, mas sem vantagem firme, e a LSTM ficou atrás da persistência no teste;
- as limitações e um próximo passo, usar dados de vários anos, estão no texto.

## Checklist final

- [x] Dataset, fonte, recorte, frequência e alvo descritos.
- [x] Período efetivamente encontrado descrito no texto do notebook.
- [x] Ambiente configurado, semente definida e dados carregados do ZIP.
- [x] Dados filtrados para os 16 municípios do Marajó.
- [x] Série diária ordenada e lacunas tratadas e explicadas.
- [x] Treino, validação e teste separados cronologicamente; teste com pelo menos 20% final.
- [x] Dois tamanhos de janela com as mesmas datas-alvo.
- [x] Mesmo desenho de modelo para as duas janelas.
- [x] Escalonamento ajustado somente no treino.
- [x] MAE da validação calculado na escala original.
- [x] LSTM escolhida pela validação.
- [x] LSTM escolhida comparada com a persistência no teste, com MAE na escala original.
- [x] Gráfico inicial, resumo e limitações dos dados incluídos.
- [x] Gráficos, tabelas e interpretação dos resultados dos modelos incluídos.
- [x] Ferramentas de IA e finalidades de uso declaradas.
- [ ] Extensão aproximada do uso de IA e medidas de validação declaradas.
- [ ] Notebook executado do início ao fim no Colab.
- [ ] Participação em pelo menos um encontro de acompanhamento registrada.

## Materiais do projeto

- Notebook: [`lstm_focos_marajo.ipynb`](../lstm_focos_marajo.ipynb)
- Visão geral e instruções de execução: [`README.md`](../README.md)
- Dados: [`dataset/focos_INPE_NOAA20_2025-12-14_a_2026-12-14.zip`](../dataset/focos_INPE_NOAA20_2025-12-14_a_2026-12-14.zip)
- Licença e atribuição: [`dataset/LICENSE.md`](../dataset/LICENSE.md)
- Lauda: `Lauda LSTM 2026_2.pdf` (não incluída no repositório)
- Guia visual: `Janelas de entrada para LSTM.pdf` (não incluído no repositório)
- Equipes e temas selecionados: PDF da disciplina (não incluído no repositório)

