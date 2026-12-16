const IRecommendationRepository = require('../../domain/repositories/IRecommendationRepository');
const Product = require('../../domain/entities/Product');

const MOCK_PRODUCTS = [
  new Product({
    id: 'spectra-001',
    name: 'Spectra RTX 4060 Ti 8GB GDDR6',
    category: 'Placa de vídeo',
    priceBRL: 2499.90,
    rating: 4.8,
    imageUrl: 'https://cdn.spectra.fake/gpu/rtx-4060ti.jpg',
    reason: 'Alta performance em 1080p, ótimo custo-benefício para jogos modernos.',
  }),
  new Product({
    id: 'spectra-002',
    name: 'Spectra DDR5 32GB 6000MHz (2x16GB)',
    category: 'Memória RAM',
    priceBRL: 699.90,
    rating: 4.7,
    imageUrl: 'https://cdn.spectra.fake/ram/ddr5-32gb.jpg',
    reason: 'Compatível com plataformas Intel e AMD de última geração.',
  }),
  new Product({
    id: 'spectra-003',
    name: 'Spectra PowerCore 750W 80+ Gold',
    category: 'Fonte',
    priceBRL: 449.90,
    rating: 4.6,
    imageUrl: 'https://cdn.spectra.fake/psu/powercore-750w.jpg',
    reason: 'Margem de segurança ideal para o conjunto GPU + CPU escolhido.',
  }),
  new Product({
    id: 'spectra-004',
    name: 'Spectra NVMe SSD 1TB Gen4',
    category: 'SSD',
    priceBRL: 389.90,
    rating: 4.9,
    imageUrl: 'https://cdn.spectra.fake/ssd/nvme-1tb-gen4.jpg',
    reason: 'Velocidade de leitura até 7000 MB/s, reduz tempos de carregamento.',
  }),
  new Product({
    id: 'spectra-005',
    name: 'Spectra AirFlow 240 AIO Cooler',
    category: 'Cooler',
    priceBRL: 329.90,
    rating: 4.5,
    imageUrl: 'https://cdn.spectra.fake/cooler/airflow-240.jpg',
    reason: 'Refrigeração líquida all-in-one, mantém CPU abaixo de 70°C sob carga.',
  }),
  new Product({
    id: 'spectra-006',
    name: 'Spectra DDR5 16GB 5600MHz',
    category: 'Memória RAM',
    priceBRL: 379.90,
    rating: 4.4,
    imageUrl: 'https://cdn.spectra.fake/ram/ddr5-16gb.jpg',
    reason: 'Opção econômica para quem quer velocidade DDR5 com orçamento menor.',
  }),
  new Product({
    id: 'spectra-007',
    name: 'Spectra NVMe SSD 512GB Gen3',
    category: 'SSD',
    priceBRL: 219.90,
    rating: 4.3,
    imageUrl: 'https://cdn.spectra.fake/ssd/nvme-512gb-gen3.jpg',
    reason: 'SSD de entrada rápida para sistema operacional e apps essenciais.',
  }),
  new Product({
    id: 'spectra-008',
    name: 'Spectra TowerMax 120 Air Cooler',
    category: 'Cooler',
    priceBRL: 159.90,
    rating: 4.2,
    imageUrl: 'https://cdn.spectra.fake/cooler/towermax-120.jpg',
    reason: 'Solução compacta de resfriamento a ar, silenciosa e fácil de instalar.',
  }),
];

class MockRecommendationRepository extends IRecommendationRepository {
  async findByCartId(cartId) {
    // cartId pode ser usado futuramente para filtrar por perfil de compra.
    // Por ora retorna o catálogo completo mockado.
    void cartId;
    return MOCK_PRODUCTS;
  }

  async findByProductIds() {
    return MOCK_PRODUCTS;
  }
}

module.exports = MockRecommendationRepository;
