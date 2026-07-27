# PoC — API de Recomendação de Produtos (Clean Architecture)

API REST em Node.js + Express com dados mockados em memória.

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

### Sem cartId (deve retornar 400)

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
