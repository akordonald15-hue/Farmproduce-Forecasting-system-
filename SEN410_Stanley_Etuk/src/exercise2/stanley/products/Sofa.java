package exercise2.stanley.products;

public class Sofa extends FurnitureProduct {
    private final int seats;

    public Sofa(String sku, String name, double unitPrice, String roomType, int seats) {
        super(sku, name, unitPrice, roomType);
        this.seats = seats;
    }

    @Override
    public String describe() {
        return super.describe() + ", seats: " + seats;
    }
}
