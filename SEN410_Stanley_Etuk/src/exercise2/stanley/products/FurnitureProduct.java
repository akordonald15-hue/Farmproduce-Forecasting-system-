package exercise2.stanley.products;

public class FurnitureProduct implements Product {
    private final String sku;
    private final String name;
    private final double unitPrice;
    private final String roomType;

    public FurnitureProduct(String sku, String name, double unitPrice, String roomType) {
        this.sku = sku;
        this.name = name;
        this.unitPrice = unitPrice;
        this.roomType = roomType;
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
        return "Furniture";
    }

    @Override
    public double getUnitPrice() {
        return unitPrice;
    }

    public String getRoomType() {
        return roomType;
    }

    @Override
    public String describe() {
        return name + " suitable for " + roomType;
    }
}
