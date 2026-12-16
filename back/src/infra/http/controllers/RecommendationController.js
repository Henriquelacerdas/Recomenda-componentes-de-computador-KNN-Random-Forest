class RecommendationController {
  /**
   * @param {import('../../../application/usecases/GetRecommendationsUseCase')} getRecommendationsUseCase
   */
  constructor(getRecommendationsUseCase) {
    this.getRecommendationsUseCase = getRecommendationsUseCase;
    this.getRecommendations = this.getRecommendations.bind(this);
  }

  // GET /recommendations?cartId=abc                                  -> catálogo mock
  // GET /recommendations?productIds=12,16&topN=5&metric=cosine       -> modelo de ML (FastAPI)
  async getRecommendations(req, res) {
    try {
      const { cartId, productIds, topN, metric } = req.query;

      if (productIds) {
        const ids = String(productIds).split(',').map((id) => id.trim()).filter(Boolean);
        const n = topN === undefined ? 5 : Number.parseInt(topN, 10);
        if (!ids.length || !Number.isInteger(n) || n < 1) {
          return res.status(400).json({ error: 'productIds e topN (>= 1) devem ser válidos.' });
        }
        const recommendations = await this.getRecommendationsUseCase.executeByProducts(ids, {
          topN: n,
          metric: metric || 'mahalanobis',
        });
        return res.status(200).json({ source: 'ml', recommendations });
      }

      if (!cartId) {
        return res.status(400).json({ error: 'Informe cartId ou productIds.' });
      }

      const recommendations = await this.getRecommendationsUseCase.execute(cartId);
      return res.status(200).json({ source: 'mock', recommendations });
    } catch (err) {
      if (err.code === 'ML_BAD_REQUEST') {
        return res.status(400).json({ error: 'Requisição rejeitada pelo modelo de ML.', detail: err.message });
      }
      if (err.code === 'ML_UNAVAILABLE') {
        return res.status(502).json({ error: 'Serviço de ML indisponível.', detail: err.message });
      }
      return res.status(500).json({ error: 'Erro interno no servidor.', detail: err.message });
    }
  }
}

module.exports = RecommendationController;
