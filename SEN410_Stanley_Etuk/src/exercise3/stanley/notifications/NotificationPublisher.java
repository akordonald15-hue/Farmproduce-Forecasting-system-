package exercise3.stanley.notifications;

public interface NotificationPublisher {
    void attach(NotificationSubscriber subscriber);

    void detach(NotificationSubscriber subscriber);

    void publish(String topic, String message);
}
