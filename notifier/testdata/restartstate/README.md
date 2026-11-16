# dwellfsm v0.11.0 nested snapshot fixtures

These four files are immutable `MachineSnapshot` values generated with the
published `github.com/mihai-chiorean/dwellfsm v0.11.0` module
(`h1:QNlkZ4D1reWoqLoP+guhS53UFcjX5Zb+LuAc41GbZIc=`), not a local dwellfsm
checkout.

Each machine uses the production config and stream identity. The v1
fixture records one known-absent `Update(0)` at `2026-09-01T20:00:00Z`. The v2
fixture starts from that exact state, accepts one `ObservationUnknown` at
`20:00:01Z`, and snapshots at `20:00:02Z`. Tests combine the frozen bike and
person values in all four v1/v2 permutations inside the unchanged
checkpoint-v1 envelope.

Do not regenerate these fixtures during normal tests. A dwellfsm upgrade must
add new fixtures rather than silently replacing the compatibility evidence.
