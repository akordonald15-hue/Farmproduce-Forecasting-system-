package exercise3.stanley.notifications;

import java.util.LinkedHashSet;
import java.util.Set;

public class DynamicNotificationCenter implements NotificationPublisher {
    private final Set<NotificationSubscriber> subscribers = new LinkedHashSet<>();
    private final NotificationClient notificationClient;

    public DynamicNotificationCenter(NotificationClient notificationClient) {
        this.notificationClient = notificationClient;
    }

    @Override
    public void attach(NotificationSubscriber subscriber) {
        subscribers.add(subscriber);
        System.out.println("Attached subscriber: " + subscriber.getContact());
    }

    @Override
    public void detach(NotificationSubscriber subscriber) {
        subscribers.remove(subscriber);
        System.out.println("Detached subscriber: " + subscriber.getContact());
    }

    @Override
    public void publish(String topic, String message) {
        System.out.println("\nPublishing topic: " + topic);
        for (NotificationSubscriber subscriber : subscribers) {
            subscriber.receive(topic, message);
        }
    }

    public void sendUsingLegacyAdapter(String receiver, String subject, String message) {
        notificationClient.sendNotification(receiver, subject, message);
    }
}
