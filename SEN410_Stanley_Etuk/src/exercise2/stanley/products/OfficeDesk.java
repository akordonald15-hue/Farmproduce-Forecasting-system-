package exercise2.stanley.products;

public class OfficeDesk extends FurnitureProduct {
    private final boolean hasCableTray;

    public OfficeDesk(String sku, String name, double unitPrice, String roomType, boolean hasCableTray) {
        super(sku, name, unitPrice, roomType);
        this.hasCableTray = hasCableTray;
    }

    @Override
    public String describe() {
        return super.describe() + (hasCableTray ? ", includes cable tray" : ", no cable tray");
    }
}
