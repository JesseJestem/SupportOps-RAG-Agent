# Diagnose a failed webhook delivery

Open **Settings > Integrations > Webhooks > Delivery history**. Select an event to inspect its destination, response status and attempt times. The status shown here comes from the receiving server.

## Receiver returns HTTP 401 or 403

Check the receiver's access rules and the signing secret configured for this webhook. Rotating a SupportOps REST API key does not update the webhook signing secret. HTTP 401 and 403 stop automatic delivery attempts for that event.

## Receiver returns HTTP 404

Check the destination path and verify that the route still exists. A 404 ends automatic delivery attempts. Correct the URL and select **Replay** in delivery history.

## Manual replay

Owners and administrators can replay a failed delivery for up to 72 hours after the original attempt. A replay preserves the event ID. Check whether the receiver already processed it before replaying.
