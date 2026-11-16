package protocol

// validJSONUnicodeEscapes reports whether every UTF-16 surrogate escape inside
// a JSON string is paired. encoding/json deliberately replaces unpaired
// surrogates with U+FFFD, which would let distinct wire identities collapse to
// the same StreamRef. Other JSON syntax is still validated by
// scanTopLevelObject.
func validJSONUnicodeEscapes(data []byte) bool {
	inString := false
	for i := 0; i < len(data); i++ {
		switch data[i] {
		case '"':
			inString = !inString
		case '\\':
			if !inString {
				continue
			}
			if i+1 >= len(data) {
				return false
			}
			i++
			if data[i] != 'u' {
				continue
			}
			if i+4 >= len(data) {
				return false
			}
			unit, ok := jsonHex4(data[i+1 : i+5])
			if !ok {
				return false
			}
			i += 4

			switch {
			case unit >= 0xd800 && unit <= 0xdbff:
				// A high surrogate must be followed immediately by a
				// \u-escaped low surrogate in the same JSON string.
				if i+6 >= len(data) || data[i+1] != '\\' || data[i+2] != 'u' {
					return false
				}
				low, valid := jsonHex4(data[i+3 : i+7])
				if !valid || low < 0xdc00 || low > 0xdfff {
					return false
				}
				i += 6
			case unit >= 0xdc00 && unit <= 0xdfff:
				return false
			}
		}
	}
	return !inString
}

func jsonHex4(data []byte) (uint16, bool) {
	if len(data) != 4 {
		return 0, false
	}
	var value uint16
	for _, c := range data {
		value <<= 4
		switch {
		case c >= '0' && c <= '9':
			value |= uint16(c - '0')
		case c >= 'a' && c <= 'f':
			value |= uint16(c-'a') + 10
		case c >= 'A' && c <= 'F':
			value |= uint16(c-'A') + 10
		default:
			return 0, false
		}
	}
	return value, true
}
