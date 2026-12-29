# KMS Envelope Encryption and Key Rotation

Encrypting multi-megabyte database backups or blob payloads directly against a remote KMS endpoint adds network latency and hits per-second cryptographic quota limits. Envelope encryption generates a unique 256-bit Data Encryption Key (DEK) locally, encrypts the payload with AES-256-GCM, and asks the KMS Key Encryption Key (KEK) to wrap only the 32-byte DEK.

Store the wrapped DEK, 96-bit random nonce, and `key_version` metadata alongside the ciphertext header. Never reuse a nonce under the same AES-GCM key because nonce collision leaks the authentication key and XOR of plaintexts.

When rotating the root KEK annually, rewrap only the stored DEK headers in a background batch job without re-encrypting gigabytes of underlying object bytes. Decryption selects the historical KEK version from the header during the transition window.
