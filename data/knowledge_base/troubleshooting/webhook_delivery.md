# Configure outbound webhooks

Team and Business workspaces can send ticket events to an HTTPS endpoint. Starter does not include outbound webhooks. An owner or administrator can open **Settings > Integrations > Webhooks**, select events and send a test delivery.

## Acknowledge a delivery

The receiving endpoint must return an HTTP 2xx response within five seconds. A 202 response is sufficient. Save the event for processing before acknowledging it, then handle longer work asynchronously.

## Retry schedule

After a timeout, HTTP 429 or HTTP 5xx response, SupportOps Cloud retries after 1 minute, then 5 minutes, then 30 minutes. Each delay starts at the previous failed attempt. There are at most four automatic attempts including the original delivery.

Retries carry the same event ID. Use it to prevent duplicate processing if an earlier attempt succeeded but the acknowledgment arrived late.
