const IRecommendationRepository = require('../../domain/repositories/IRecommendationRepository');
const Product = require('../../domain/entities/Product');

/** Erro com código, para o controller mapear em status HTTP. */
class MLError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code; // 'ML_BAD_REQUEST' | 'ML_UNAVAILABLE'
  }
}

/**
 * Recomendações reais, vindas do serviço FastAPI do módulo ml/
 * (POST /recommendations/ml). Os preços seguem a moeda do dataset (EUR).
 */
class MLRecommendationRepository extends IRecommendationRepository {
  /**
   * @param {object} [params]
   * @param {string} [params.baseUrl]   - URL do FastAPI (padrão: ML_API_URL ou http://localhost:8000)
   * @param {Function} [params.fetchImpl] - injetável para testes
   * @param {number} [params.timeoutMs]
   */
  constructor({ baseUrl, fetchImpl, timeoutMs = 5000 } = {}) {
    super();
    this.baseUrl = (baseUrl || process.env.ML_API_URL || 'http://localhost:8000').replace(/\/$/, '');
    this.fetch = fetchImpl || globalThis.fetch;
    this.timeoutMs = timeoutMs;
  }

  async findByCartId() {
    throw new Error('MLRecommendationRepository não resolve cartId: use findByProductIds.');
  }

  async findByProductIds(productIds, { topN = 5, metric = 'mahalanobis' } = {}) {
    let response;
    try {
      response = await this.fetch(`${this.baseUrl}/recommendations/ml`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cartProductIds: productIds, topN, distanceMetric: metric }),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      throw new MLError('ML_UNAVAILABLE', `Serviço de ML indisponível: ${err.message}`);
    }

    if (response.status === 400) {
      const body = await response.json().catch(() => ({}));
      throw new MLError('ML_BAD_REQUEST', body.detail ? JSON.stringify(body.detail) : 'Requisição inválida');
    }
    if (!response.ok) {
      throw new MLError('ML_UNAVAILABLE', `Serviço de ML respondeu ${response.status}`);
    }

    const data = await response.json();
    return Object.values(data.recommendationsByCategory || {})
      .flat()
      .sort((a, b) => b.recommendation_score - a.recommendation_score)
      .map(
        (item) =>
          new Product({
            id: item.id_produto,
            name: item.name,
            category: item.categoria,
            price: item.price,
            currency: 'EUR',
            rating: Math.round((item.score / 2) * 100) / 100, // score 0-10 -> 0-5
            imageUrl: item.image_url ?? null,
            reason: `Similar ao perfil do carrinho (distância ${item.knn_distance}, confiança do modelo ${item.recommendation_score}).`,
          })
      );
  }
}

module.exports = MLRecommendationRepository;
module.exports.MLError = MLError;
