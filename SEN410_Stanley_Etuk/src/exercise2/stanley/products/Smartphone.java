package exercise2.stanley.products;

public class Smartphone extends ElectronicsProduct {
    private final int cameraMegapixels;

    public Smartphone(String sku, String name, double unitPrice, String powerSource, int cameraMegapixels) {
        super(sku, name, unitPrice, powerSource);
        this.cameraMegapixels = cameraMegapixels;
    }

    @Override
    public String describe() {
        return super.describe() + ", camera: " + cameraMegapixels + "MP";
    }
}
