class Product {
  /**
   * @param {object} params
   * @param {string} params.id
   * @param {string} params.name
   * @param {string} params.category
   * @param {number} params.priceBRL
   * @param {number} params.rating  - 0 a 5
   * @param {string} params.imageUrl
   * @param {string} params.reason  - motivo da recomendação
   */
  constructor({ id, name, category, priceBRL, rating, imageUrl, reason }) {
    this.id = id;
    this.name = name;
    this.category = category;
    this.priceBRL = priceBRL;
    this.rating = rating;
    this.imageUrl = imageUrl;
    this.reason = reason;
  }
}

module.exports = Product;
