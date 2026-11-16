package format

import "hash/crc32"

// castagnoli is the CRC-32C table (ADR 0011: "CRC-32C means the Castagnoli
// polynomial as implemented by Go's hash/crc32.MakeTable(crc32.Castagnoli)").
var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// Checksum returns the CRC-32C of b. CRC fields detect accidental damage;
// they are not MACs.
func Checksum(b []byte) uint32 {
	return crc32.Checksum(b, castagnoli)
}
