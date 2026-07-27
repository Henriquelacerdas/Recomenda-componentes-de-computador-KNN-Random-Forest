class RecommendationController {
  /**
   * @param {import('../../../application/usecases/GetRecommendationsUseCase')} getRecommendationsUseCase
   */
  constructor(getRecommendationsUseCase) {
    this.getRecommendationsUseCase = getRecommendationsUseCase;
    this.getRecommendations = this.getRecommendations.bind(this);
  }

  async getRecommendations(req, res) {
    try {
      const { cartId } = req.query;

      if (!cartId) {
        return res.status(400).json({ error: 'O parâmetro cartId é obrigatório.' });
      }

      const recommendations = await this.getRecommendationsUseCase.execute(cartId);
      return res.status(200).json({ recommendations });
    } catch (err) {
      return res.status(500).json({ error: 'Erro interno no servidor.', detail: err.message });
    }
  }
}

module.exports = RecommendationController;
