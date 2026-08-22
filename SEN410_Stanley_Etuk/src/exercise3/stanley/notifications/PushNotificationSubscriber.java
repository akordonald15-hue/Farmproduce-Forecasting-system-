package exercise3.stanley.notifications;

public class PushNotificationSubscriber implements NotificationSubscriber {
    private final String deviceToken;

    public PushNotificationSubscriber(String deviceToken) {
        this.deviceToken = deviceToken;
    }

    @Override
    public String getContact() {
        return deviceToken;
    }

    @Override
    public void receive(String topic, String message) {
        System.out.println("[Push Subscriber] " + deviceToken + " | " + topic + ": " + message);
    }
}
