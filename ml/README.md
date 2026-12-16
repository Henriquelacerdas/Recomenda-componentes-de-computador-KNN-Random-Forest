# ML — Pipeline de Recomendação de Produtos

Módulo Python independente que implementa um pipeline de recomendação **híbrido** em
duas etapas:

**KNN** (busca por similaridade no espaço de Z-Scores) → **Random Forest** (scoring
final de probabilidade de recomendação).

## Estrutura

```
ml/
  src/
    preprocessing.py       # carrega o CSV, mapeia categorias PT/ES, cria features de Z-Score
    distances.py            # 5 métricas de distância (euclidean, manhattan, chebyshev, cosine, mahalanobis)
    knn_model.py            # perfil do usuário, matriz de covariância, busca de candidatos (KNN)
    random_forest_model.py  # RandomForestClassifier com target sintético didático
    pipeline.py              # orquestra KNN → Random Forest → ranking (por categoria e "flat")
    cart_builder.py          # monta carrinhos de exemplo variados e reprodutíveis
    evaluation.py            # baselines (majoritária, regressão logística) e teto teórico de acurácia
    report.py                # relatório em terminal: tabelas por carrinho + comparativo final + Wilcoxon
    api.py                   # FastAPI com endpoint POST /recommendations/ml
  tests/                     # pytest: pré-processamento, distâncias, alvo/modelo, KNN e API
  train.py                   # treina o modelo, salva em models/ e roda a demonstração comparativa
  requirements.txt
  requirements-dev.txt       # pytest + httpx (para rodar os testes)
  pytest.ini
  models/                    # criado pelo train.py; ignorado pelo git (ml/models/ no .gitignore)
```

O CSV de dados (`ComponentesPC_Scraper_DataSet.csv`) fica na raiz do projeto (`PoC-ML/`).

**Origem dos dados:** dataset público baixado do Kaggle (7.673 linhas de produtos de PcComponentes e PcBox,
coletadas em nov/2020). O CSV não declara a moeda; como as lojas são espanholas, os preços são tratados
como **euros** (`CURRENCY_SYMBOL` em `preprocessing.py`).

## Instalação

```bash
cd ml
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Treinamento e demonstração

```bash
# Dentro de ml/ com o venv ativo
python train.py
```

Isso executa, em sequência:

1. Carrega o dataset e calcula as features de Z-Score por categoria.
2. Treina o Random Forest e imprime accuracy + classification report.
3. Salva o modelo em `models/random_forest.joblib`.
4. Roda a **demonstração comparativa**: monta 100 carrinhos de usuário variados,
   gera recomendações para cada um usando 5 métricas de distância diferentes, e
   imprime uma tabela por carrinho seguida de um comparativo final entre as
   métricas (ver seção abaixo).

## Rodar a API

```bash
# Dentro de ml/ com o venv ativo
uvicorn src.api:app --port 8000
```

## Exemplo de uso com curl

```bash
# Recomendações para um carrinho com produtos 12 e 16
curl -X POST http://localhost:8000/recommendations/ml \
  -H "Content-Type: application/json" \
  -d '{"cartProductIds": ["12", "16"], "topN": 5}'

# Escolhendo a métrica de distância (euclidean | manhattan | chebyshev | cosine | mahalanobis)
curl -X POST http://localhost:8000/recommendations/ml \
  -H "Content-Type: application/json" \
  -d '{"cartProductIds": ["12", "16"], "topN": 5, "distanceMetric": "cosine"}'
```

O modelo salvo é validado ao carregar: se `models/random_forest.joblib` foi treinado com colunas diferentes
das esperadas (ex.: versão antiga em que `score`/`reviews` vazavam para o RF), a API falha com a mensagem
"rode `python train.py` para retreinar" em vez de servir um modelo desatualizado.

Resposta (recomendações agrupadas por categoria; `distanceMetric` padrão = Mahalanobis):
```json
{
  "distanceMetric": "mahalanobis",
  "userProfile": { "price_zscore": 0.42, "popularity_zscore": -0.11, "efficiency_index": 0.85 },
  "recommendationsByCategory": {
    "Placa de vídeo (GPU)": [
      { "id_produto": "92", "name": "RXPower 7600 v7", "categoria": "Placa de vídeo (GPU)", "price": 995.89, "score": 10.0, "knn_distance": 1.23, "recommendation_score": 0.97 },
      ...
    ],
    ...
  }
}
```

Erros retornados:
- `400` se `cartProductIds` estiver vazio
- `400` se algum ID não existir no dataset
- `400` se `topN < 1` ou se `distanceMetric` não for uma das 5 métricas

## Como funciona o pipeline

### 1. Feature engineering (`preprocessing.py`)

Cada produto é descrito por 3 Z-Scores, calculados **dentro da própria categoria**
(um SSD é comparado só com outros SSDs, uma GPU só com outras GPUs):

- `price_zscore` — quão caro o produto é em relação à sua categoria.
- `popularity_zscore` — quão avaliado (`reviews`) o produto é em relação à categoria.
- `efficiency_index` — Z-Score de `score / price` (custo-benefício).

### 2. Perfil do usuário (`knn_model.extract_user_profile`)

O perfil do usuário é a **média dos 3 Z-Scores dos produtos no carrinho** — um vetor
3D que representa o segmento de consumo (ex.: alto `price_zscore` → perfil Premium).

### 3. Busca de candidatos — KNN com métrica de distância configurável (`knn_model.find_candidates`)

Para cada categoria, os produtos são ordenados pela distância entre seu vetor de
Z-Score e o perfil do usuário. Cinco métricas estão implementadas em
`distances.py`:

| Métrica | Ideia |
|---|---|
| **Euclidiana** | distância em linha reta no espaço 3D; trata as 3 features como independentes e na mesma escala. |
| **Manhattan** | soma das diferenças absolutas por eixo; menos sensível a um único eixo muito discrepante que a Euclidiana. |
| **Chebyshev** | apenas a maior diferença entre eixos; penaliza o "pior" atributo isoladamente. |
| **Cosseno** | compara a *direção* dos vetores, ignorando magnitude — bom para perfis "na mesma proporção" mas com intensidades diferentes. |
| **Mahalanobis** | como a Euclidiana, mas corrigida pela matriz de covariância do dataset: se `price_zscore` e `efficiency_index` são correlacionados, a distância não penaliza essa correlação duas vezes. |

### 4. Scoring final (`random_forest_model.py` + `pipeline.py`)

O Random Forest recebe **apenas os 3 z-scores** dos candidatos (`RF_FEATURE_COLS`
em `preprocessing.py`) e retorna a probabilidade de recomendação. Os candidatos
de cada categoria são ordenados por essa probabilidade, e os `top_n` são
retornados.

O alvo de treino é sintético e didático — este PoC não tem dado real de
cliques/compras, então o "rótulo" é simulado a partir de `score` e `reviews`:
um produto tem `score >= 8.0` e `reviews` acima da mediana da categoria vira uma
**probabilidade** de ser uma boa recomendação (não uma regra 100% determinística
— há ruído embutido, como preferência real tem), e o rótulo final é sorteado a
partir dela (`make_synthetic_target`, em `random_forest_model.py`).

> **Vazamento de dado (data leakage) e por que `score`/`reviews` NÃO são
> features do modelo.** Numa versão anterior deste projeto, `score` e `reviews`
> brutos eram passados como features ao Random Forest *e* usados, sem ruído,
> para montar o próprio alvo de treino. O modelo não aprendia nenhum padrão —
> ele apenas reconstruía o `if` do alvo, o que gerava ~99,9% de acurácia (um
> número bom demais para ser verdade). A correção teve duas partes: (1) tirar
> `score`/`reviews` das features de entrada, deixando só os z-scores derivados;
> (2) tornar o alvo probabilístico em vez de determinístico. Depois disso a
> acurácia caiu para ~87% — pior no papel, mas **honesta**: agora ela reflete
> a incerteza real embutida no problema, e não a memorização de uma fórmula.

`pipeline.py` expõe duas variações:
- `recommend(...)`: usada pela API — agrupa o resultado por categoria (sempre com
  distância de Mahalanobis, para manter o contrato da API estável).
- `recommend_flat(...)`: usada pelo relatório comparativo — roda todas as
  categorias, junta tudo num único pool de candidatos e retorna o `top_n` global,
  permitindo trocar a métrica de distância livremente.

## Demonstração comparativa (`src/report.py`)

Ao rodar `python train.py`, além do treino, o script monta **100 carrinhos de
usuário variados** (`src/cart_builder.py`). Existem 10 arquétipos de segmento —
Home Office, Gamer Iniciante/Intermediário/Avançado, Workstation, Streaming,
Silencioso/Compacto, Entusiasta Overclock, Mineração/Compute e Premium Extremo —
cada um expandido em 10 variações determinísticas (`Gamer Avançado #01`, `#02`,
...), com o alvo de preço levemente perturbado e o conjunto de categorias
parcialmente alterado a cada variação (uma seed fixa garante que a mesma
execução sempre gere os mesmos 100 carrinhos). Para montar cada carrinho,
escolhe-se, para as categorias do perfil, o produto real do dataset cujo
`price_zscore` está mais próximo do alvo daquele segmento — assim os carrinhos
são coerentes (todas as peças do mesmo patamar de preço) sem depender de nomes
de produtos específicos.

Para cada carrinho, é impressa uma tabela em que:

- **cada linha** é uma métrica de distância (Euclidiana, Manhattan, Chebyshev,
  Cosseno, Mahalanobis);
- as duas primeiras colunas são **métricas de avaliação da recomendação**:
  - `Erro Médio` — distância média (na escala própria daquela métrica) entre o
    perfil do usuário e os itens recomendados. Quanto menor, mais "próximos" do
    perfil os produtos escolhidos estão. **Não é comparável entre métricas
    diferentes**, pois cada uma tem sua própria unidade.
  - `Confiança RF` — probabilidade média (0–1) que o Random Forest atribuiu aos
    itens recomendados. **É comparável entre métricas** (mesmo classificador,
    treinado uma única vez).
  - `Score Prod.` — nota média (0–10) dos produtos recomendados, também
    comparável entre métricas.
- as **colunas seguintes** são as peças mais recomendadas (nome + preço) para
  aquela métrica, rankeadas pela probabilidade do Random Forest.

Ao final dos 100 carrinhos, um **comparativo final** agrega as médias de
`Confiança RF` e `Score Produto` de cada métrica ao longo de todos os carrinhos e
produz um ranking indicando qual métrica de distância gerou, em média, as
recomendações mais bem avaliadas para este dataset.

## Testes

```bash
# Dentro de ml/ com o venv ativo
pip install -r requirements-dev.txt
pytest
```

18 testes cobrem: ausência de `score`/`reviews` nas features do RF (guarda contra o vazamento), z-scores
centrados por categoria, valores conhecidos das 5 distâncias, reprodutibilidade e limites do alvo sintético,
recusa de modelo salvo com colunas erradas, KNN (exclui itens do carrinho, ordenado por distância) e a API
(todas as métricas e os erros 400). Os testes treinam um RF pequeno em memória e não tocam em `models/`.

No lado Node (`back/`): `npm test` (testes com `node:test`, sem dependências extras).

## Como ler as métricas (leia antes de citar números)

`python train.py` imprime, além da acurácia do RF, três referências sobre o mesmo split 80/20:

| Referência | Acurácia |
|---|---|
| Classe majoritária (não aprende nada) | 0,5557 |
| Regressão logística nos 3 z-scores | 0,8195 |
| **Random Forest** | **0,8681** |
| Teto teórico do alvo ruidoso (`mean(max(p, 1-p))`) | 0,8656 |

O RF fica **no teto**: ele recupera praticamente tudo o que um modelo que conhecesse a regra do alvo
conseguiria. Isso mostra que o RF aprende o alvo sintético, mas também sugere **vazamento residual**:
`efficiency_index` (usa `score`) e `popularity_zscore` (usa `reviews`) ainda carregam a informação que gera o alvo.
Portanto, os ~87% medem a reconstrução de um rótulo sintético, **não** a qualidade real de recomendação.

O comparativo das 5 métricas inclui desvio-padrão e teste de Wilcoxon pareado (por carrinho) da melhor métrica
contra as demais. Com 100 carrinhos, o cosseno supera Euclidiana (p = 0,026) e Manhattan (p = 0,002), mas **não** é
estatisticamente distinguível de Chebyshev (p = 0,18) nem de Mahalanobis (p = 0,29); sem correção para
comparações múltiplas, só a diferença para Manhattan resistiria a uma correção de Bonferroni (limiar 0,0125).
"Confiança RF" continua sendo circular (mede o gosto do RF pelo alvo sintético).

**Qualidade dos dados (limitação conhecida):** o dataset tem 1.365 produtos sem avaliação (`score = 0`,
`reviews = 0`) e itens de categorias misturadas ou com preço próximo de 1 (ex.: cabos listados como GPU).
Os carrinhos de perfil "econômico" do relatório acabam usando essas peças. Filtrar esses itens é uma decisão
de modelagem ainda em aberto (mudaria o tamanho da base e todos os números acima).

## Próximos passos

- **Integração com o backend do HAITI (Node/Prisma)**: o `MLRecommendationRepository` do PoC (`back/`) já consome este FastAPI; falta ligar ao carrinho real (mapear produtos do catálogo HAITI para os IDs do dataset) e ao módulo `Recommendation` do app iOS.
- **Filtrar dados ruins**: remover itens sem avaliação, com preço irreal ou categoria trocada, e reavaliar tudo.
- **Target real**: substituir a regra heurística por dados reais de compra (cliques, conversões, histórico).
- **Avaliação com dado real**: precision@k / NDCG sobre cliques ou compras, e um alvo que não seja função de `score`/`reviews`.
