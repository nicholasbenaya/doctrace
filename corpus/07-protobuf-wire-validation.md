# Protobuf Wire Validation and Varint Guardrails

Binary RPC handlers must enforce strict frame bounds before decoding nested Protobuf messages. A malformed payload carrying an unvalidated length-delimited field or an oversized 64-bit varint triggers unbounded heap allocation before business authorization runs.

Set `max_receive_message_length` to `4194304` bytes (4 MiB) at the transport frame layer and cap recursion depth at `32` nested submessages. Reject unknown critical wire types early with status `INVALID_ARGUMENT` rather than buffering trailing bytes.

For schema evolution across deployments, never reuse retired field numbers and reserve removed tags in `.proto` definitions. Clients running older schemas safely skip unrecognized non-critical tags when wire length prefixes match declared types.
