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
    report.py                # relatório em terminal: tabelas por carrinho + comparativo final
    api.py                   # FastAPI com endpoint POST /recommendations/ml
  train.py                   # treina o modelo, salva em models/ e roda a demonstração comparativa
  requirements.txt
  models/                    # criado automaticamente pelo train.py
```

O CSV de dados (`ComponentesPC_Scraper_DataSet.csv`) fica na raiz do projeto (`PoC-ML/`).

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
```

Resposta (recomendações agrupadas por categoria, usando distância de Mahalanobis):
```json
{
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

O Random Forest (treinado com um target sintético didático: `score >= 8.0 AND
reviews >= mediana da categoria`) recebe as features dos candidatos e retorna a
probabilidade de recomendação. Os candidatos de cada categoria são ordenados por
essa probabilidade, e os `top_n` são retornados.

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

## Próximos passos

- **Integração com o backend Node**: o `MockRecommendationRepository` em `back/src/infra/repositories/` pode ser substituído por um `MLRecommendationRepository` que chama `POST http://localhost:8000/recommendations/ml` passando o `cartId` mapeado para IDs de produtos.
- **Target real**: substituir a regra heurística por dados reais de compra (cliques, conversões, histórico).
- **Métrica de distância configurável na API**: hoje o endpoint só usa Mahalanobis; poderia aceitar um parâmetro `distanceMetric` reaproveitando `pipeline.recommend_flat`.
