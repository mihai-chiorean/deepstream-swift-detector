package binstate

import "fmt"

// checkpointFileName and walFileName build the fixed ASCII data-file
// basenames for a generation (ADR 0011 A.1). Authoritative names are always
// library-generated; nothing is inferred from directory contents.
func checkpointFileName(gen uint64) string { return fmt.Sprintf("checkpoint-%020d.dwfsc", gen) }

func walFileName(gen uint64) string { return fmt.Sprintf("wal-%020d.dwfsw", gen) }
