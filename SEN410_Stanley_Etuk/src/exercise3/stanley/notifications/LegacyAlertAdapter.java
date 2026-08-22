package exercise3.stanley.notifications;

public class LegacyAlertAdapter implements NotificationClient {
    private final LegacyAlertEngine legacyAlertEngine;

    public LegacyAlertAdapter(LegacyAlertEngine legacyAlertEngine) {
        this.legacyAlertEngine = legacyAlertEngine;
    }

    @Override
    public void sendNotification(String receiver, String subject, String message) {
        legacyAlertEngine.sendOldNotification(receiver, subject + " - " + message);
    }
}
