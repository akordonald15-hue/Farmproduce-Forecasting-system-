package exercise3.stanley.notifications;

public class SmsNotificationSubscriber implements NotificationSubscriber {
    private final String phoneNumber;

    public SmsNotificationSubscriber(String phoneNumber) {
        this.phoneNumber = phoneNumber;
    }

    @Override
    public String getContact() {
        return phoneNumber;
    }

    @Override
    public void receive(String topic, String message) {
        System.out.println("[SMS Subscriber] " + phoneNumber + " | " + topic + ": " + message);
    }
}
