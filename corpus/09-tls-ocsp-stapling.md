# TLS Handshake Latency, OCSP Stapling, and Certificate Expiry

Remote OCSP revocation checks during a TLS handshake block client connections on third-party responder latency and fail open when responders time out. Enabling OCSP stapling lets the edge proxy cache a signed responder assertion valid for 24 to 72 hours and attach it directly inside the TLS ServerHello handshake.

Monitor leaf certificate `notAfter` timestamps continuously and alert at `30` days warning and `7` days critical before expiry. Expired intermediate chains trigger immediate browser and webhook failures even when the leaf certificate itself remains valid.

Pin TLS 1.3 cipher suites where clients support them to cut round trips from two RTTs to one RTT, and reuse session tickets carefully with 12-hour rotation of ticket encryption keys.
