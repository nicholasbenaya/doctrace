# OIDC Workload Identity Federation Without Static Keys

Long-lived API keys stored in environment variables create broad blast radius whenever container logs or crash dumps leak. Workload identity federation exchanges short-lived signed OIDC JWTs issued by the orchestrator for scoped cloud credentials valid for 15 minutes.

Token verification checks four claims strictly: `iss` against the trusted issuer discovery URI, `aud` against the target service URI, `exp` within a 60-second clock-skew allowance, and `sub` matching the expected namespace and service account pattern. Reject tokens using `alg: none` or symmetric `HS256` when asymmetric `RS256` or `ES256` JWKS keys are configured.

Cache the issuer JWKS response respecting `Cache-Control: max-age` and refresh asynchronously on an unknown `kid` header with rate limiting so attacker-crafted key IDs cannot trigger an outbound JWKS flood.
