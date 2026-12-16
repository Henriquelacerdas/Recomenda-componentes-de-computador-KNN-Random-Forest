const IRecommendationRepository = require('../../domain/repositories/IRecommendationRepository');

class GetRecommendationsUseCase {
  /**
   * @param {IRecommendationRepository} recommendationRepository - resolve por cartId (mock)
   * @param {IRecommendationRepository} [mlRepository] - resolve por IDs de produto (modelo de ML)
   */
  constructor(recommendationRepository, mlRepository = null) {
    this.recommendationRepository = recommendationRepository;
    this.mlRepository = mlRepository;
  }

  /**
   * @param {string} cartId
   * @returns {Promise<import('../../domain/entities/Product')[]>}
   */
  async execute(cartId) {
    if (!cartId) {
      throw new Error('cartId é obrigatório');
    }
    return this.recommendationRepository.findByCartId(cartId);
  }

  /**
   * Recomendações do modelo de ML a partir dos produtos do carrinho.
   *
   * @param {string[]} productIds
   * @param {{ topN?: number, metric?: string }} [options]
   */
  async executeByProducts(productIds, options = {}) {
    if (!Array.isArray(productIds) || productIds.length === 0) {
      throw new Error('productIds é obrigatório');
    }
    if (!this.mlRepository) {
      throw new Error('Repositório de ML não configurado');
    }
    return this.mlRepository.findByProductIds(productIds, options);
  }
}

module.exports = GetRecommendationsUseCase;
