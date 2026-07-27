const IRecommendationRepository = require('../../domain/repositories/IRecommendationRepository');

class GetRecommendationsUseCase {
  /**
   * @param {IRecommendationRepository} recommendationRepository
   */
  constructor(recommendationRepository) {
    this.recommendationRepository = recommendationRepository;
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
}

module.exports = GetRecommendationsUseCase;
