package exercise2.stanley.products;

public class ElectronicsFactory implements AbstractProductFactory {
    @Override
    public Product createPremiumProduct() {
        return new Laptop("EL-PRO-001", "Creator Laptop", 1450.00, "AC adapter and battery", "Intel Core i7");
    }

    @Override
    public Product createStandardProduct() {
        return new Smartphone("EL-STD-011", "Everyday Smartphone", 540.00, "USB-C battery", 64);
    }
}
