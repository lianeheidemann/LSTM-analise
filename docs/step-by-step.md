# Roteiro de implementação — previsão de focos de calor no Marajó

Este roteiro transforma as instruções da **Lauda LSTM 2026_2** em etapas para montar o notebook no Google Colab. O guia **Janelas de entrada para LSTM** ilustra como o histórico recente é deslocado a cada previsão; para este trabalho, serão comparadas janelas deslizantes de tamanho fixo.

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

Comece com título, integrantes, pergunta do trabalho, fonte dos dados, variável-alvo e frequência. A lauda pede uma declaração explícita de uso de IA generativa: informe a ferramenta, a finalidade, a extensão aproximada da contribuição e como as informações foram conferidas. Registre apenas o que de fato ocorreu; por exemplo, ajuste o texto se a IA também ajudar a escrever ou revisar código.

### 2. Configurar o ambiente e carregar o arquivo

Importe as bibliotecas que serão usadas: `pandas`, `numpy`, `matplotlib`, `scikit-learn` e `tensorflow.keras`. Defina uma semente aleatória para tornar o treinamento mais reproduzível.

No Colab, envie o ZIP do repositório ou use a cópia local. Leia o CSV diretamente do ZIP com `pandas`; ele contém as colunas `DataHora`, `Satelite`, `Pais`, `Estado`, `Municipio`, `Bioma`, `DiaSemChuva`, `Precipitacao`, `RiscoFogo`, `FRP`, `Latitude` e `Longitude`.

### 3. Inspecionar e filtrar os dados

Mostre as primeiras linhas, os nomes das colunas, os tipos, o período e a quantidade de registros. Converta `DataHora` para data e hora e mantenha somente:

1. `Pais` igual a Brasil;
2. `Estado` igual ao Pará;
3. `Satelite` igual a NOAA-20;
4. `Municipio` dentro da lista dos 16 municípios acima.

Normalize espaços, maiúsculas/minúsculas e acentos dos nomes antes da comparação, para evitar que diferenças de grafia excluam municípios sem querer. Informe no notebook que o filtro representa a Região de Integração do Marajó, conforme a lista da Sudam.

### 4. Construir a série diária

Extraia a data de `DataHora` e conte quantos registros filtrados há em cada dia. Crie um calendário diário contínuo entre a primeira e a última data do arquivo e preencha com zero os dias sem registros correspondentes. Esses zeros significam **nenhum foco NOAA-20 registrado para o recorte naquele dia**, e não provam ausência de fogo.

O resultado desta etapa deve ser uma tabela simples, ordenada por data, com duas colunas: `data` e `focos`. Confira se as datas estão em ordem, não há duplicatas e os valores de `focos` são numéricos e não negativos.

### 5. Descrever e visualizar a série

No texto, registre a fonte, período efetivamente encontrado, recorte geográfico, frequência diária, alvo e motivo da escolha. Apresente um gráfico inicial da série completa e um resumo básico (mínimo, máximo, média e quantidade de dias com zero focos). A FAQ do INPE alerta que as contagens são indicadores de fogo e que oscilações diárias podem dificultar comparações pontuais; explique essa limitação na interpretação.

### 6. Dividir treino, validação e teste em ordem temporal

Ordene a série por data e use, como ponto de partida, **70% para treino, 10% para validação e os 20% finais para teste**. As proporções são aproximadas e devem ser calculadas pelas datas-alvo. Não embaralhe as observações. A partição de teste precisa conter pelo menos 20% do final da série.

### 7. Escalar e criar as janelas

Se usar normalização ou padronização, ajuste o transformador apenas com os valores do treino; depois aplique a mesma transformação à validação e ao teste. Guarde a transformação para converter as previsões de volta à escala original.

Crie exemplos de um passo à frente: os 7 ou 30 valores anteriores entram como `X`, e o valor do dia seguinte é `y`. Desloque a janela uma observação por vez. Use as mesmas datas-alvo para as duas janelas e para as referências. Como ambas precisam de até 30 dias de histórico, inicie a comparação a partir da primeira data para a qual as duas janelas estejam disponíveis.

### 8. Treinar e escolher entre as duas LSTMs

Treine um modelo para cada janela. Mantenha iguais a arquitetura (por exemplo, uma camada LSTM com 32 unidades e uma saída `Dense(1)`), o otimizador, o número de épocas, o tamanho do lote e as demais configurações. Assim, a comparação avalia o efeito do histórico de 7 contra 30 dias.

Calcule o **MAE da validação na escala original da contagem**. Monte uma tabela com os dois valores e escolha a janela de menor MAE na validação, conforme pede a lauda. Não escolha a janela olhando o resultado do teste.

### 9. Comparar com a persistência no teste

Para cada data de teste, a persistência prevê que o próximo dia terá a mesma contagem observada no dia anterior. Compare o MAE da LSTM escolhida com o MAE dessa referência, usando as mesmas datas e a escala original.

A referência sazonal é opcional na lauda. Com apenas cerca de um ano de dados, não há histórico de outro ano para comparar o mesmo período anual no teste; para manter o trabalho simples, use a persistência e explique por que não incluiu uma referência anual sazonal.

### 10. Mostrar resultados e concluir

Inclua no final do notebook:

- tabela com o MAE de validação das janelas de 7 e 30 dias e a janela escolhida;
- tabela com o MAE de teste da LSTM escolhida e da persistência;
- gráfico do teste com valores reais, previsões da LSTM e previsões da persistência;
- conclusão dizendo se a janela maior ajudou na validação e como a LSTM se comparou à persistência.

Explique os resultados em número de focos por dia e ressalte as limitações: período curto, uso de um único satélite e diferença entre foco detectado e incêndio real.

## Checklist final

- [ ] Dataset, fonte, período, recorte, frequência e alvo descritos.
- [ ] Série diária ordenada e lacunas tratadas e explicadas.
- [ ] Treino, validação e teste separados cronologicamente; teste com pelo menos 20% final.
- [ ] Dois tamanhos de janela, mesmo desenho de modelo e mesmas datas-alvo.
- [ ] Escalonamento ajustado somente no treino; MAE calculado na escala original.
- [ ] LSTM escolhida pela validação e comparada com persistência no teste.
- [ ] Gráficos, tabelas, interpretação, declaração de IA e limitações incluídos.
- [ ] Notebook executado do início ao fim no Colab e participação em pelo menos um encontro de acompanhamento registrada.

## Materiais do projeto

- Dados: [`dataset/focos_INPE_NOAA20_2025-12-14_a_2026-12-14.zip`](../dataset/focos_INPE_NOAA20_2025-12-14_a_2026-12-14.zip)
- Licença e atribuição: [`dataset/LICENSE.md`](../dataset/LICENSE.md)
- Lauda: `Lauda LSTM 2026_2.pdf`
- Guia visual: `Janelas de entrada para LSTM.pdf`
- Equipes e temas selecionados: `Equipes LSTM CC6NA.pdf`

