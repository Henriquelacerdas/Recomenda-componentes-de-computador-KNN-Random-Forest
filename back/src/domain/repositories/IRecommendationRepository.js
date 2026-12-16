/**
 * Interface: IRecommendationRepository
 *
 * Contrato que toda implementação de repositório de recomendações deve seguir.
 * Nenhuma lib de infra (Express, Prisma, etc.) deve aparecer aqui.
 */

/**
 * @interface IRecommendationRepository
 */
class IRecommendationRepository {
  /**
   * Retorna uma lista de produtos recomendados dado um cartId.
   *
   * @param {string} cartId - Identificador do carrinho do usuário
   * @returns {Promise<import('../entities/Product').default[]>}
   */
  // eslint-disable-next-line no-unused-vars
  async findByCartId(cartId) {
    throw new Error('IRecommendationRepository.findByCartId não implementado');
  }

  /**
   * Recomenda produtos a partir dos IDs dos produtos no carrinho (usado pelo modelo de ML).
   *
   * @param {string[]} productIds
   * @param {{ topN?: number, metric?: string }} [options]
   * @returns {Promise<import('../entities/Product')[]>}
   */
  // eslint-disable-next-line no-unused-vars
  async findByProductIds(productIds, options) {
    throw new Error('IRecommendationRepository.findByProductIds não implementado');
  }
}

module.exports = IRecommendationRepository;
