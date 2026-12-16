const { Router } = require('express');

// --- Composition Root ---
// Troque MockRecommendationRepository por PrismaRecommendationRepository quando
// o banco de dados estiver configurado.
const MockRecommendationRepository = require('../repositories/MockRecommendationRepository');
const MLRecommendationRepository = require('../repositories/MLRecommendationRepository');
const GetRecommendationsUseCase = require('../../application/usecases/GetRecommendationsUseCase');
const RecommendationController = require('./controllers/RecommendationController');

const router = Router();

const recommendationRepository = new MockRecommendationRepository();
// ML_API_URL aponta para o FastAPI de ml/ (padrão http://localhost:8000).
const mlRecommendationRepository = new MLRecommendationRepository();
const getRecommendationsUseCase = new GetRecommendationsUseCase(
  recommendationRepository,
  mlRecommendationRepository
);
const recommendationController = new RecommendationController(getRecommendationsUseCase);

router.get('/recommendations', recommendationController.getRecommendations);

module.exports = router;
