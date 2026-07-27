const { Router } = require('express');

// --- Composition Root ---
// Troque MockRecommendationRepository por PrismaRecommendationRepository quando
// o banco de dados estiver configurado.
const MockRecommendationRepository = require('../repositories/MockRecommendationRepository');
const GetRecommendationsUseCase = require('../../application/usecases/GetRecommendationsUseCase');
const RecommendationController = require('./controllers/RecommendationController');

const router = Router();

const recommendationRepository = new MockRecommendationRepository();
const getRecommendationsUseCase = new GetRecommendationsUseCase(recommendationRepository);
const recommendationController = new RecommendationController(getRecommendationsUseCase);

router.get('/recommendations', recommendationController.getRecommendations);

module.exports = router;
