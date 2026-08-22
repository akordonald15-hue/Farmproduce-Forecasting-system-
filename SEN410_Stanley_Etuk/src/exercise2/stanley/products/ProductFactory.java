package exercise2.stanley.products;

public class ProductFactory {
    public Product buildProduct(String type, String sku, String name, double price) {
        if ("electronics".equalsIgnoreCase(type)) {
            return new ElectronicsProduct(sku, name, price, "rechargeable battery");
        }

        if ("furniture".equalsIgnoreCase(type)) {
            return new FurnitureProduct(sku, name, price, "general home use");
        }

        throw new IllegalArgumentException("Unknown product type: " + type);
    }
}
