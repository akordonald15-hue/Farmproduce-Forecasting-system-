package exercise2.stanley.products;

public class FurnitureFactory implements AbstractProductFactory {
    @Override
    public Product createPremiumProduct() {
        return new Sofa("FU-PRO-210", "Executive Sofa", 820.00, "living room", 4);
    }

    @Override
    public Product createStandardProduct() {
        return new OfficeDesk("FU-STD-044", "Student Office Desk", 260.00, "study room", true);
    }
}
