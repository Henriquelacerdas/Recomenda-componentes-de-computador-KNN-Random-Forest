const test = require('node:test');
const assert = require('node:assert/strict');

const MLRecommendationRepository = require('../src/infra/repositories/MLRecommendationRepository');
const GetRecommendationsUseCase = require('../src/application/usecases/GetRecommendationsUseCase');
const RecommendationController = require('../src/infra/http/controllers/RecommendationController');

const FAKE_ML_RESPONSE = {
  distanceMetric: 'cosine',
  recommendationsByCategory: {
    'Memória RAM': [
      { id_produto: '1', name: 'RAM A', categoria: 'Memória RAM', price: 50, score: 8, knn_distance: 0.1, recommendation_score: 0.7, image_url: null },
    ],
    'Gabinete': [
      { id_produto: '2', name: 'Gabinete B', categoria: 'Gabinete', price: 80, score: 9, knn_distance: 0.2, recommendation_score: 0.9, image_url: 'http://img/b.jpg' },
    ],
  },
};

const okFetch = (calls) => async (url, init) => {
  calls.push({ url, body: JSON.parse(init.body) });
  return { ok: true, status: 200, json: async () => FAKE_ML_RESPONSE };
};

test('repository chama o FastAPI e devolve Products ordenados por confiança', async () => {
  const calls = [];
  const repo = new MLRecommendationRepository({ baseUrl: 'http://ml:8000/', fetchImpl: okFetch(calls) });
  const out = await repo.findByProductIds(['12', '16'], { topN: 3, metric: 'cosine' });

  assert.equal(calls[0].url, 'http://ml:8000/recommendations/ml');
  assert.deepEqual(calls[0].body, { cartProductIds: ['12', '16'], topN: 3, distanceMetric: 'cosine' });
  assert.deepEqual(out.map((p) => p.id), ['2', '1']);
  assert.equal(out[0].rating, 4.5);
  assert.equal(out[0].currency, 'EUR');
  assert.equal(out[0].imageUrl, 'http://img/b.jpg');
});

test('repository mapeia 400 -> ML_BAD_REQUEST e falha de rede -> ML_UNAVAILABLE', async () => {
  const bad = new MLRecommendationRepository({
    fetchImpl: async () => ({ ok: false, status: 400, json: async () => ({ detail: 'IDs não encontrados' }) }),
  });
  await assert.rejects(bad.findByProductIds(['x']), { code: 'ML_BAD_REQUEST' });

  const down = new MLRecommendationRepository({ fetchImpl: async () => { throw new Error('ECONNREFUSED'); } });
  await assert.rejects(down.findByProductIds(['1']), { code: 'ML_UNAVAILABLE' });
});

function run(controller, query) {
  return new Promise((resolve) => {
    const res = {
      status(code) { this.code = code; return this; },
      json(body) { resolve({ code: this.code, body }); },
    };
    controller.getRecommendations({ query }, res);
  });
}

test('controller: productIds usa ML; cartId usa mock; sem nada -> 400; ML fora -> 502', async () => {
  const mock = { findByCartId: async () => ['mock'] };
  const ml = new MLRecommendationRepository({ fetchImpl: okFetch([]) });
  const controller = new RecommendationController(new GetRecommendationsUseCase(mock, ml));

  const viaMl = await run(controller, { productIds: '12,16', topN: '2', metric: 'cosine' });
  assert.equal(viaMl.code, 200);
  assert.equal(viaMl.body.source, 'ml');

  const viaMock = await run(controller, { cartId: 'abc' });
  assert.equal(viaMock.body.source, 'mock');

  assert.equal((await run(controller, {})).code, 400);
  assert.equal((await run(controller, { productIds: '1', topN: '0' })).code, 400);

  const down = new MLRecommendationRepository({ fetchImpl: async () => { throw new Error('boom'); } });
  const c2 = new RecommendationController(new GetRecommendationsUseCase(mock, down));
  assert.equal((await run(c2, { productIds: '1' })).code, 502);
});
