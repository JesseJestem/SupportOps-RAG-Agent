# Failed monthly renewal

If a monthly renewal payment fails, SupportOps Cloud emails the workspace owner. The workspace keeps paid features for a grace period of seven calendar days from the first failed renewal attempt.

## Retry schedule

Automatic retries occur two and five days after the original failure while the invoice remains unpaid. A failed retry does not restart the grace period. The owner can update the payment method in **Settings > Billing** and select **Pay outstanding invoice** to retry immediately.

## After the grace period

If the invoice remains unpaid, the workspace becomes read-only. Members can view existing tickets but cannot create or edit them. A successful payment restores write access and stops scheduled retries for that invoice.

A declined initial purchase does not start a renewal grace period. Complete the first payment to activate the subscription.
