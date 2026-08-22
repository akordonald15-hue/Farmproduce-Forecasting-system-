package exercise3.stanley.notifications;

public class Main {
    public static void main(String[] args) {
        LegacyAlertEngine oldEngine = new LegacyAlertEngine();
        NotificationClient adapter = new LegacyAlertAdapter(oldEngine);
        DynamicNotificationCenter center = new DynamicNotificationCenter(adapter);

        NotificationSubscriber email = new EmailNotificationSubscriber("stanley.student@example.com");
        NotificationSubscriber sms = new SmsNotificationSubscriber("+2348098765432");
        NotificationSubscriber push = new PushNotificationSubscriber("DEVICE-TOKEN-7788");

        center.attach(email);
        center.attach(sms);
        center.attach(push);

        center.sendUsingLegacyAdapter(
                "system-admin",
                "Adapter Test",
                "The old alert engine is now accessed through the new interface."
        );

        center.publish("Course Update", "A new lab material has been uploaded.");
        center.detach(push);
        center.publish("Deadline Reminder", "Submit the design pattern exercise before the due date.");
    }
}
