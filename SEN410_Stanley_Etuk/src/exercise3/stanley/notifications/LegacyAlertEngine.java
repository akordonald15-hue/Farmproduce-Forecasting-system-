package exercise3.stanley.notifications;

public class LegacyAlertEngine {
    public void sendOldNotification(String destination, String text) {
        System.out.println("[Legacy Alert Engine] " + destination + " <- " + text);
    }
}
