# PoC — API de Recomendação de Produtos (Clean Architecture)

API REST em Node.js + Express. Por padrão serve um catálogo mockado em memória; opcionalmente consome o
serviço de ML (FastAPI de `../ml`).

## Instalação

```bash
npm install
```

## Execução (modo desenvolvimento)

```bash
npm run dev
```

O servidor sobe em `http://localhost:3333` com hot-reload via `node --watch`.

## Teste com curl

```bash
curl "http://localhost:3333/recommendations?cartId=abc123"
```

### Com o modelo de ML (precisa do FastAPI rodando: `uvicorn src.api:app --port 8000` em `ml/`)

```bash
curl "http://localhost:3333/recommendations?productIds=12,16&topN=5&metric=cosine"
```

`metric`: euclidean | manhattan | chebyshev | cosine | mahalanobis (padrão). A URL do FastAPI vem de
`ML_API_URL` (padrão `http://localhost:8000`). Respostas: `502` se o ML estiver fora do ar, `400` se o ML
rejeitar os IDs/parâmetros. Os preços vêm na moeda do dataset (EUR) nos campos `price` e `currency`.

### Sem cartId nem productIds (deve retornar 400)

```bash
curl "http://localhost:3333/recommendations"
```

## Estrutura

```
src/
  domain/            # Entidades e interfaces — zero dependências de infra
  application/       # Use Cases — dependem só do domínio
  infra/             # Express, repositórios mock (futuramente Prisma)
```

## Testes

```bash
npm test
```
