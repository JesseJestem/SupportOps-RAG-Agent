# Daily API quota and HTTP 429

SupportOps Cloud pools API usage across all keys issued by the same workspace. Creating another key does not provide a fresh allowance. A second workspace has a separate daily quota.

## Check remaining capacity

In **Settings > API Access > Usage**, compare the workspace total with its daily allowance. The counter resets at midnight UTC, regardless of the workspace time zone. Unused requests do not roll over to the next day.

## Resume a paused integration

When the daily quota is exhausted, the API returns HTTP 429. Honor the Retry-After header when present. If it is missing, pause requests until the next daily reset. Spread queued work over time when processing resumes.

An outbound webhook delivery does not consume the workspace API allowance. An API request made by your webhook handler does count toward it.
