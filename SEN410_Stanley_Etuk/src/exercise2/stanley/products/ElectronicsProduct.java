package exercise2.stanley.products;

public class ElectronicsProduct implements Product {
    private final String sku;
    private final String name;
    private final double unitPrice;
    private final String powerSource;

    public ElectronicsProduct(String sku, String name, double unitPrice, String powerSource) {
        this.sku = sku;
        this.name = name;
        this.unitPrice = unitPrice;
        this.powerSource = powerSource;
    }

    @Override
    public String getSku() {
        return sku;
    }

    @Override
    public String getName() {
        return name;
    }

    @Override
    public String getCategory() {
        return "Electronics";
    }

    @Override
    public double getUnitPrice() {
        return unitPrice;
    }

    public String getPowerSource() {
        return powerSource;
    }

    @Override
    public String describe() {
        return name + " powered by " + powerSource;
    }
}
