package exercise2.stanley.products;

public class Main {
    public static void main(String[] args) {
        InventoryManager inventory = InventoryManager.getInstance();

        ProductFactory simpleFactory = new ProductFactory();
        inventory.registerProduct(simpleFactory.buildProduct("electronics", "EL-GEN-100", "Portable Radio", 39.50));
        inventory.registerProduct(simpleFactory.buildProduct("furniture", "FU-GEN-320", "Storage Cabinet", 185.00));

        AbstractProductFactory electronicsFactory = new ElectronicsFactory();
        AbstractProductFactory furnitureFactory = new FurnitureFactory();

        inventory.registerProduct(electronicsFactory.createPremiumProduct());
        inventory.registerProduct(electronicsFactory.createStandardProduct());
        inventory.registerProduct(furnitureFactory.createPremiumProduct());
        inventory.registerProduct(furnitureFactory.createStandardProduct());

        InventoryManager secondReference = InventoryManager.getInstance();
        System.out.println("\nSingleton instance reused: " + (inventory == secondReference));

        secondReference.printInventoryReport();
    }
}
