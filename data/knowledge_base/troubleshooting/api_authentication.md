# Troubleshoot API key access

Send the SupportOps Cloud API key in the Authorization header using the Bearer scheme. Check which workspace issued the key before investigating a failed request.

## HTTP 401 with a previously working integration

Check whether the key expired or was revoked. When rotating a key, generate a replacement in **Settings > API Access**, update the integration and verify it with a read request before revoking the old key. A revoked key cannot be reactivated.

## HTTP 403 when reads succeed

If reading tickets works but creating them returns HTTP 403, check that the key has the tickets.write permission. A key with tickets.read alone cannot create tickets. Also check whether the workspace plan includes the feature.

When reporting a problem, share the request identifier and timestamp. Remove the Authorization header from any diagnostic output.
