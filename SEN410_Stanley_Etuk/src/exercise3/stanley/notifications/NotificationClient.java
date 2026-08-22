package exercise3.stanley.notifications;

public interface NotificationClient {
    void sendNotification(String receiver, String subject, String message);
}
