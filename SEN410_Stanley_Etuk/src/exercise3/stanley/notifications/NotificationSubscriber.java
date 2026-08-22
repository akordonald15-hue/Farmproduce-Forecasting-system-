package exercise3.stanley.notifications;

public interface NotificationSubscriber {
    String getContact();

    void receive(String topic, String message);
}
