package exercise2.stanley.products;

import java.util.LinkedHashMap;
import java.util.Map;

public final class InventoryManager {
    private final Map<String, Product> inventory = new LinkedHashMap<>();

    private InventoryManager() {
    }

    private static class Holder {
        private static final InventoryManager INSTANCE = new InventoryManager();
    }

    public static InventoryManager getInstance() {
        return Holder.INSTANCE;
    }

    public void registerProduct(Product product) {
        inventory.put(product.getSku(), product);
        System.out.println("Registered product: " + product.getSku() + " - " + product.getName());
    }

    public Product findBySku(String sku) {
        return inventory.get(sku);
    }

    public void removeProduct(String sku) {
        inventory.remove(sku);
    }

    public void printInventoryReport() {
        System.out.println("\nInventory Report");
        System.out.println("================");

        if (inventory.isEmpty()) {
            System.out.println("Inventory is empty.");
            return;
        }

        for (Product product : inventory.values()) {
            System.out.printf(
                    "%s | %s | %s | $%.2f | %s%n",
                    product.getSku(),
                    product.getCategory(),
                    product.getName(),
                    product.getUnitPrice(),
                    product.describe()
            );
        }
    }
}
