package exercise2.stanley.products;

public class Laptop extends ElectronicsProduct {
    private final String processor;

    public Laptop(String sku, String name, double unitPrice, String powerSource, String processor) {
        super(sku, name, unitPrice, powerSource);
        this.processor = processor;
    }

    @Override
    public String describe() {
        return super.describe() + ", processor: " + processor;
    }
}
