package exercise3.stanley.notifications;

public class EmailNotificationSubscriber implements NotificationSubscriber {
    private final String email;

    public EmailNotificationSubscriber(String email) {
        this.email = email;
    }

    @Override
    public String getContact() {
        return email;
    }

    @Override
    public void receive(String topic, String message) {
        System.out.println("[Email Subscriber] " + email + " | " + topic + ": " + message);
    }
}
