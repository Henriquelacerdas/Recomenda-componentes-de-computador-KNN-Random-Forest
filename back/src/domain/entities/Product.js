class Product {
  /**
   * @param {object} params
   * @param {string} params.id
   * @param {string} params.name
   * @param {string} params.category
   * @param {number} [params.priceBRL] - preço em reais (catálogo mock)
   * @param {number} [params.price]    - preço na moeda do dataset (recomendação via ML)
   * @param {string} [params.currency] - ex.: 'EUR' (vindo do ML) ou 'BRL'
   * @param {number} params.rating  - 0 a 5
   * @param {string} params.imageUrl
   * @param {string} params.reason  - motivo da recomendação
   */
  constructor({ id, name, category, priceBRL, price, currency, rating, imageUrl, reason }) {
    this.id = id;
    this.name = name;
    this.category = category;
    this.priceBRL = priceBRL;
    this.price = price ?? priceBRL;
    this.currency = currency ?? (priceBRL !== undefined ? 'BRL' : undefined);
    this.rating = rating;
    this.imageUrl = imageUrl;
    this.reason = reason;
  }
}

module.exports = Product;
